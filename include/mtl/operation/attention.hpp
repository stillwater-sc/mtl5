#pragma once
// MTL5 -- kv_append and causal_attention: a decoder's self-attention over a
// binary16 KV cache (#1137).
//
// kv_append(K, V, Kc, Vc, pos0) stores row i of K and of V, rounded to IEEE
// binary16 (nearest, ties to even), as row pos0 + i of the caches Kc and Vc.
// The caches are dense2D<std::uint16_t>: one row per position, the raw bits,
// as llama.cpp's default F16 KV cache holds them. K and V have the caches'
// column count, n_kv_heads * head_dim.
//
// causal_attention(Q, Kc, Vc, head_dim, pos0, scale, O): row i of Q is the
// token at position pos0 + i, with n_heads = Q.num_cols() / head_dim query
// heads. Query head h attends to KV head h / (n_heads / n_kv_heads) over the
// cache rows 0 .. pos0 + i, the rows at or before its own position:
//   O(i, head h) = sum_t p_t V_t,  p = softmax_t(scale * q . K_t).
// It reads rows the caller has appended: a decode step appends its token's
// K and V and attends; a prefill appends them all and attends with each row
// masked to its own position. The numbers follow ggml's CPU path, as
// branes-ai/synapse ports it: q is rounded to binary16 before the dot
// products, the softmax runs in O's value type with the sum in double for
// float, and the probabilities are rounded to binary16 before they weight V.
//
// On the host the arithmetic is in O's value type, which converts to and from
// float for the binary16 roundings. On a GPU backend, when every operand is in
// its memory (Q, K, V and O dense2D<float>, the caches row-major), one kernel
// per backend; head_dim at most 256 there. Its dot products and sums run in
// another order, and the sum is in float, so a probability can round to the
// neighbouring binary16: the outputs differ from the host's by up to about
// 2^-11 of sum_t |p_t V_t|.
//
// Checked in every build (std::invalid_argument): K and V have the same
// shape, the caches the same shape as each other and K's column count,
// pos0 + rows fits in the caches' rows, and the caches do not overlap;
// head_dim is not 0 and divides the column counts of Q and the caches,
// n_kv_heads is at least 1 and divides n_heads, and O has Q's shape. An O
// over Q's or a cache's storage, and caches over K's or V's, are computed
// through a temporary; so are an O and caches after an input that is an
// expression, which may read their storage lazily.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <mtl/concepts/matrix.hpp>
#include <mtl/detail/exceptions.hpp>
#include <mtl/detail/index.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/interface/device_dispatch.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/mat/ggml_schemes.hpp>
#include <mtl/math/identity.hpp>

#ifdef MTL5_HAS_DEVICE_BACKEND
#define MTL5_KV_APPEND_DEVICE(...) || interface::device::kv_append_dispatches_v<__VA_ARGS__>
#define MTL5_ATTENTION_DEVICE(...) || interface::device::attention_dispatches_v<__VA_ARGS__>
#else
#define MTL5_KV_APPEND_DEVICE(...)
#define MTL5_ATTENTION_DEVICE(...)
#endif

namespace mtl {

namespace detail {

/// A KV cache: a matrix of binary16 bits.
template <typename M>
concept HalfCacheMatrix = Matrix<M> && std::is_same_v<typename M::value_type, std::uint16_t>;

/// K, V or Q: a matrix whose values convert to float, for the rounding.
template <typename M>
concept HalfConvertibleMatrix = Matrix<M> && requires(const typename M::value_type& v) { static_cast<float>(v); };

/// O: a field ordered for the softmax's maximum, made from a float.
template <typename M>
concept AttentionOutputMatrix = FieldMatrix<M> && std::totally_ordered<typename M::value_type>
                                && std::is_constructible_v<typename M::value_type, float>
                                && requires(const typename M::value_type& v) { static_cast<float>(v); };

inline std::string shape_of(std::size_t r, std::size_t c) { return std::to_string(r) + " x " + std::to_string(c); }

template <typename MK, typename MV, typename MKc, typename MVc>
void check_kv_append(const MK& K, const MV& V, const MKc& Kc, const MVc& Vc, std::size_t pos0) {
    const auto m = static_cast<std::size_t>(K.num_rows()), c = static_cast<std::size_t>(K.num_cols());
    const auto rows = static_cast<std::size_t>(Kc.num_rows()), cols = static_cast<std::size_t>(Kc.num_cols());
    if (static_cast<std::size_t>(V.num_rows()) != m || static_cast<std::size_t>(V.num_cols()) != c)
        throw_or_abort(std::invalid_argument("mtl::kv_append: K is " + shape_of(m, c) + ", V " +
                                             shape_of(V.num_rows(), V.num_cols())));
    if (static_cast<std::size_t>(Vc.num_rows()) != rows || static_cast<std::size_t>(Vc.num_cols()) != cols)
        throw_or_abort(std::invalid_argument("mtl::kv_append: the K cache is " + shape_of(rows, cols) +
                                             ", the V cache " + shape_of(Vc.num_rows(), Vc.num_cols())));
    if (cols != c)
        throw_or_abort(std::invalid_argument("mtl::kv_append: rows of " + std::to_string(c) +
                                             " into caches of " + std::to_string(cols) + " columns"));
    if (m > rows || pos0 > rows - m)
        throw_or_abort(std::invalid_argument("mtl::kv_append: rows " + std::to_string(pos0) + " + " +
                                             std::to_string(m) + " of caches of " + std::to_string(rows)));
    // Caches over one buffer would write K's and V's rows over each other:
    // the same object, or overlapping host storage (a GPU backend checks its
    // own memory).
    if (storage_overlaps(Kc, Vc) && m > 0 && c > 0)
        throw_or_abort(std::invalid_argument("mtl::kv_append: the K and V caches overlap"));
}

template <typename MQ, typename MKc, typename MVc, typename MO>
void check_attention(const MQ& Q, const MKc& Kc, const MVc& Vc, std::size_t head_dim, std::size_t pos0, const MO& O) {
    const auto m = static_cast<std::size_t>(Q.num_rows()), qc = static_cast<std::size_t>(Q.num_cols());
    const auto rows = static_cast<std::size_t>(Kc.num_rows()), cols = static_cast<std::size_t>(Kc.num_cols());
    if (static_cast<std::size_t>(Vc.num_rows()) != rows || static_cast<std::size_t>(Vc.num_cols()) != cols)
        throw_or_abort(std::invalid_argument("mtl::causal_attention: the K cache is " + shape_of(rows, cols) +
                                             ", the V cache " + shape_of(Vc.num_rows(), Vc.num_cols())));
    if (static_cast<std::size_t>(O.num_rows()) != m || static_cast<std::size_t>(O.num_cols()) != qc)
        throw_or_abort(std::invalid_argument("mtl::causal_attention: Q is " + shape_of(m, qc) + ", O " +
                                             shape_of(O.num_rows(), O.num_cols())));
    if (head_dim == 0 || qc % head_dim != 0 || cols % head_dim != 0 || cols == 0)
        throw_or_abort(std::invalid_argument("mtl::causal_attention: head_dim " + std::to_string(head_dim) +
                                             " for " + std::to_string(qc) + " query and " + std::to_string(cols) +
                                             " cache columns"));
    if ((qc / head_dim) % (cols / head_dim) != 0)
        throw_or_abort(std::invalid_argument("mtl::causal_attention: " + std::to_string(qc / head_dim) +
                                             " query heads over " + std::to_string(cols / head_dim) +
                                             " KV heads"));
    if (m > rows || pos0 > rows - m)
        throw_or_abort(std::invalid_argument("mtl::causal_attention: positions " + std::to_string(pos0) + " + " +
                                             std::to_string(m) + " in caches of " + std::to_string(rows)));
}

/// A zero-based row-major copy of A's values.
template <typename M>
mat::dense2D<typename M::value_type> values_of(const M& A) {
    constexpr std::size_t b = index_base_of<M>();
    using S = typename M::size_type;
    const auto r = static_cast<std::size_t>(A.num_rows()), c = static_cast<std::size_t>(A.num_cols());
    mat::dense2D<typename M::value_type> t(r, c);
    for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < c; ++j) t(i, j) = A(static_cast<S>(i + b), static_cast<S>(j + b));
    return t;
}

/// x rounded to binary16 and back, as a T.
template <typename T>
T round_half(const T& x) {
    return T(ggml::fp16_to_float(ggml::float_to_fp16(static_cast<float>(x))));
}

/// The host path of kv_append; the sizes are checked.
template <typename MK, typename MV, typename MKc, typename MVc>
void kv_append_host(const MK& K, const MV& V, MKc& Kc, MVc& Vc, std::size_t pos0) {
    constexpr std::size_t bk = index_base_of<MK>(), bv = index_base_of<MV>();
    constexpr std::size_t bkc = index_base_of<MKc>(), bvc = index_base_of<MVc>();
    using SK = typename MK::size_type;
    using SV = typename MV::size_type;
    using SKc = typename MKc::size_type;
    using SVc = typename MVc::size_type;
    const auto m = static_cast<std::size_t>(K.num_rows()), c = static_cast<std::size_t>(K.num_cols());
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < c; ++j) {
            Kc(static_cast<SKc>(pos0 + i + bkc), static_cast<SKc>(j + bkc)) =
                ggml::float_to_fp16(static_cast<float>(K(static_cast<SK>(i + bk), static_cast<SK>(j + bk))));
            Vc(static_cast<SVc>(pos0 + i + bvc), static_cast<SVc>(j + bvc)) =
                ggml::float_to_fp16(static_cast<float>(V(static_cast<SV>(i + bv), static_cast<SV>(j + bv))));
        }
}

/// The host path of causal_attention (see the header); the sizes are checked.
template <typename MQ, typename MKc, typename MVc, typename MO>
void attention_host(const MQ& Q, const MKc& Kc, const MVc& Vc, std::size_t hd, std::size_t pos0, double scale,
                    MO& O) {
    using std::exp;
    using T   = typename MO::value_type;
    using Acc = std::conditional_t<std::is_same_v<T, float>, double, T>;   // ggml's softmax sums float in double
    constexpr std::size_t bq = index_base_of<MQ>(), bk = index_base_of<MKc>(), bv = index_base_of<MVc>();
    constexpr std::size_t bo = index_base_of<MO>();
    using SQ = typename MQ::size_type;
    using SK = typename MKc::size_type;
    using SV = typename MVc::size_type;
    using SO = typename MO::size_type;
    const auto m = static_cast<std::size_t>(Q.num_rows());
    const std::size_t n_heads = static_cast<std::size_t>(Q.num_cols()) / hd;
    const std::size_t group   = n_heads / (static_cast<std::size_t>(Kc.num_cols()) / hd);
    const T sc = T(scale);
    std::vector<T> q(hd), s;
    for (std::size_t i = 0; i < m; ++i) {
        const std::size_t n_pos = pos0 + i + 1;
        s.resize(n_pos);
        for (std::size_t h = 0; h < n_heads; ++h) {
            const std::size_t qo = h * hd, ko = h / group * hd;
            for (std::size_t d = 0; d < hd; ++d) q[d] = round_half(T(static_cast<float>(Q(static_cast<SQ>(i + bq), static_cast<SQ>(qo + d + bq)))));
            for (std::size_t t = 0; t < n_pos; ++t) {
                T dot = math::zero<T>();
                for (std::size_t d = 0; d < hd; ++d)
                    dot = dot + q[d] * T(ggml::fp16_to_float(Kc(static_cast<SK>(t + bk), static_cast<SK>(ko + d + bk))));
                s[t] = dot * sc;
            }
            T mx = s[0];
            for (std::size_t t = 1; t < n_pos; ++t) mx = std::max(mx, s[t]);
            Acc sum = Acc(0);
            for (std::size_t t = 0; t < n_pos; ++t) {
                s[t] = exp(s[t] - mx);
                sum  = sum + static_cast<Acc>(s[t]);
            }
            const T inv = static_cast<T>(Acc(1) / sum);
            for (std::size_t t = 0; t < n_pos; ++t) s[t] = round_half(T(s[t] * inv));
            for (std::size_t d = 0; d < hd; ++d) {
                T acc = math::zero<T>();
                for (std::size_t t = 0; t < n_pos; ++t)
                    acc = acc + s[t] * T(ggml::fp16_to_float(Vc(static_cast<SV>(t + bv), static_cast<SV>(ko + d + bv))));
                O(static_cast<SO>(i + bo), static_cast<SO>(qo + d + bo)) = acc;
            }
        }
    }
}

} // namespace detail

/// Rows pos0 .. pos0 + K.num_rows() - 1 of the caches = K and V, rounded to
/// binary16 (see the header).
template <typename MK, typename MV, typename MKc, typename MVc>
    requires ((detail::HalfConvertibleMatrix<MK> && detail::HalfConvertibleMatrix<MV> && detail::HalfCacheMatrix<MKc>
               && detail::HalfCacheMatrix<MVc>) MTL5_KV_APPEND_DEVICE(MK, MV, MKc, MVc))
void kv_append(const MK& K, const MV& V, MKc& Kc, MVc& Vc, std::size_t pos0) {
    detail::check_kv_append(K, V, Kc, Vc, pos0);
    if (K.num_rows() == 0 || K.num_cols() == 0) return;
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::kv_append_dispatches_v<MK, MV, MKc, MVc>)
        interface::device::kv_append(K, V, Kc, Vc, pos0);
    else
#endif
    {
        // A cache over K or V would overwrite values not yet read. An input
        // with no storage of its own (an expression) may read a cache lazily,
        // which storage_overlaps cannot see: it is copied as well.
        if (!detail::contiguous_storage<MK> || !detail::contiguous_storage<MV> || detail::storage_overlaps(Kc, K)
            || detail::storage_overlaps(Kc, V) || detail::storage_overlaps(Vc, K) || detail::storage_overlaps(Vc, V)) {
            const auto k = detail::values_of(K);
            const auto v = detail::values_of(V);
            detail::kv_append_host(k, v, Kc, Vc, pos0);
            return;
        }
        detail::kv_append_host(K, V, Kc, Vc, pos0);
    }
}

/// Causal grouped-query attention of Q's rows over the caches, row i at
/// position pos0 + i (see the header).
template <typename MQ, typename MKc, typename MVc, typename MO>
    requires ((detail::HalfConvertibleMatrix<MQ> && detail::HalfCacheMatrix<MKc> && detail::HalfCacheMatrix<MVc>
               && detail::AttentionOutputMatrix<MO>) MTL5_ATTENTION_DEVICE(MQ, MKc, MVc, MO))
void causal_attention(const MQ& Q, const MKc& Kc, const MVc& Vc, std::size_t head_dim, std::size_t pos0,
                      double scale, MO& O) {
    detail::check_attention(Q, Kc, Vc, head_dim, pos0, O);
    if (Q.num_rows() == 0 || Q.num_cols() == 0) return;
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::attention_dispatches_v<MQ, MKc, MVc, MO>)
        interface::device::attention(Q, Kc, Vc, head_dim, pos0, scale, O);
    else
#endif
    {
        // An O over an operand would overwrite values not yet read. An input
        // with no storage of its own (an expression such as 2 * trans(A)) may
        // read O's storage lazily, which storage_overlaps cannot see: O is
        // computed through the temporary then too.
        if (!detail::contiguous_storage<MQ> || !detail::contiguous_storage<MKc> || !detail::contiguous_storage<MVc>
            || detail::storage_overlaps(O, Q) || detail::storage_overlaps(O, Kc) || detail::storage_overlaps(O, Vc)) {
            mat::dense2D<typename MO::value_type> t(Q.num_rows(), Q.num_cols());
            detail::attention_host(Q, Kc, Vc, head_dim, pos0, scale, t);
            constexpr std::size_t bo = detail::index_base_of<MO>();
            using SO = typename MO::size_type;
            for (std::size_t i = 0; i < static_cast<std::size_t>(Q.num_rows()); ++i)
                for (std::size_t j = 0; j < static_cast<std::size_t>(Q.num_cols()); ++j)
                    O(static_cast<SO>(i + bo), static_cast<SO>(j + bo)) = t(i, j);
            return;
        }
        detail::attention_host(Q, Kc, Vc, head_dim, pos0, scale, O);
    }
}

} // namespace mtl

#undef MTL5_KV_APPEND_DEVICE
#undef MTL5_ATTENTION_DEVICE
