#pragma once
// MTL5 -- self_attention: the bidirectional multi-head attention of vision
// encoders (#1148).
//
// self_attention(Q, K, V, head_dim, scale, O): row i of Q is a query, and
// rows 0 .. n - 1 of K and V the keys and values it attends to, all of them:
// no causal mask, no cache. Q has n_heads = Q.num_cols() / head_dim heads,
// K and V n_kv = K.num_cols() / head_dim, and query head h attends to KV
// head h / (n_heads / n_kv):
//   O(i, head h) = sum_j p_j V_j,  p = softmax_j(scale * q_i . K_j).
// For a vision encoder (CLIP, SigLIP), Q, K and V are the projections of
// one sequence, n_kv = n_heads, and scale is 1 / sqrt(head_dim). Q may have
// other rows than K and V: each row's result depends on its own query only.
//
// The numbers follow llama.cpp's vision encoders without flash attention,
// as branes-ai/synapse computes them: float products, the probabilities
// weighting V unrounded. On the host the dot products, the softmax's sum and
// the weighted sums of V accumulate in double for float, as ggml's scalar
// paths do. causal_attention (#1137) rounds q and
// the probabilities to binary16 and reads a binary16 cache; this does
// neither.
//
// On the host the arithmetic is in O's value type. On a GPU backend, when
// Q, K, V and O are dense2D<float> in its memory, one kernel per backend,
// the same as causal_attention's built for float K and V and every
// position; head_dim at most 256 there. Its dot products and sums run in
// another order and in float, the softmax's sum and each weighted sum with
// Kahan's compensation (the weighted sums over partial sums of 128
// positions), so its outputs differ from the host's by a few float roundings
// of sum_j |p_j V_j|. That bound takes each score to within a few float
// roundings of scale * sum_d |q_d K_jd|: a score whose products cancel, its
// dot product far below that sum, is a float dot product's on the device and
// can differ from the host's by more than its own size, and the outputs then
// by more than the bound.
//
// Checked in every build (std::invalid_argument): K and V have the same
// shape, with at least one row; head_dim is not 0 and divides the column
// counts of Q and K; n_kv divides n_heads; and O has Q's shape. An O over
// Q's, K's or V's storage, an O that shows no storage (a writable adapter,
// which may be over an operand's elements), and an O after an operand that
// shows none (an expression, which reads its operands each time an entry is
// asked for), are computed through a temporary.

#include <algorithm>
#include <cmath>
#include <cstddef>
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

#ifdef MTL5_HAS_DEVICE_BACKEND
#define MTL5_SELF_ATTENTION_DEVICE(...) || interface::device::self_attention_dispatches_v<__VA_ARGS__>
#else
#define MTL5_SELF_ATTENTION_DEVICE(...)
#endif

namespace mtl {

namespace detail {

/// O: a field ordered for the softmax's maximum.
template <typename M>
concept SelfAttentionOutputMatrix = FieldMatrix<M> && std::totally_ordered<typename M::value_type>;

/// Q, K or V for an O of value type T: a matrix whose values convert to T.
template <typename M, typename T>
concept SelfAttentionInputMatrix = Matrix<M> && std::is_constructible_v<T, typename M::value_type>;

template <typename MQ, typename MK, typename MV, typename MO>
void check_self_attention(const MQ& Q, const MK& K, const MV& V, std::size_t head_dim, const MO& O) {
    const auto shape = [](std::size_t r, std::size_t c) { return std::to_string(r) + " x " + std::to_string(c); };
    const auto m = static_cast<std::size_t>(Q.num_rows()), qc = static_cast<std::size_t>(Q.num_cols());
    const auto n = static_cast<std::size_t>(K.num_rows()), kc = static_cast<std::size_t>(K.num_cols());
    if (static_cast<std::size_t>(V.num_rows()) != n || static_cast<std::size_t>(V.num_cols()) != kc)
        throw_or_abort(std::invalid_argument("mtl::self_attention: K is " + shape(n, kc) + ", V " +
                                             shape(V.num_rows(), V.num_cols())));
    if (static_cast<std::size_t>(O.num_rows()) != m || static_cast<std::size_t>(O.num_cols()) != qc)
        throw_or_abort(std::invalid_argument("mtl::self_attention: Q is " + shape(m, qc) + ", O " +
                                             shape(O.num_rows(), O.num_cols())));
    if (head_dim == 0 || qc % head_dim != 0 || kc % head_dim != 0 || kc == 0)
        throw_or_abort(std::invalid_argument("mtl::self_attention: head_dim " + std::to_string(head_dim) + " for " +
                                             std::to_string(qc) + " query and " + std::to_string(kc) +
                                             " key columns"));
    if ((qc / head_dim) % (kc / head_dim) != 0)
        throw_or_abort(std::invalid_argument("mtl::self_attention: " + std::to_string(qc / head_dim) +
                                             " query heads over " + std::to_string(kc / head_dim) + " KV heads"));
    if (n == 0 && m > 0)   // a softmax over no keys
        throw_or_abort(std::invalid_argument("mtl::self_attention: " + std::to_string(m) +
                                             " queries over no keys"));
}

/// The host path (see the header); the sizes are checked.
template <typename MQ, typename MK, typename MV, typename MO>
void self_attention_host(const MQ& Q, const MK& K, const MV& V, std::size_t hd, double scale, MO& O) {
    using std::exp;
    using T   = typename MO::value_type;
    // Float sums run in double, as ggml's scalar dot products and softmax
    // do: a sum over many positions near 1 would lose terms below half its
    // ulp, 2^-25, one at a time in float.
    using Acc = std::conditional_t<std::is_same_v<T, float>, double, T>;
    constexpr std::size_t bq = index_base_of<MQ>(), bk = index_base_of<MK>(), bv = index_base_of<MV>();
    constexpr std::size_t bo = index_base_of<MO>();
    using SQ = typename MQ::size_type;
    using SK = typename MK::size_type;
    using SV = typename MV::size_type;
    using SO = typename MO::size_type;
    const auto m = static_cast<std::size_t>(Q.num_rows()), n = static_cast<std::size_t>(K.num_rows());
    const std::size_t n_heads = static_cast<std::size_t>(Q.num_cols()) / hd;
    const std::size_t group   = n_heads / (static_cast<std::size_t>(K.num_cols()) / hd);
    const T sc = T(scale);
    std::vector<T> q(hd), s(n);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t h = 0; h < n_heads; ++h) {
            const std::size_t qo = h * hd, ko = h / group * hd;
            for (std::size_t d = 0; d < hd; ++d) q[d] = T(Q(static_cast<SQ>(i + bq), static_cast<SQ>(qo + d + bq)));
            for (std::size_t j = 0; j < n; ++j) {
                Acc dot = Acc(0);
                for (std::size_t d = 0; d < hd; ++d)
                    dot = dot + static_cast<Acc>(q[d] * T(K(static_cast<SK>(j + bk), static_cast<SK>(ko + d + bk))));
                s[j] = static_cast<T>(dot) * sc;
            }
            T mx = s[0];
            for (std::size_t j = 1; j < n; ++j) mx = std::max(mx, s[j]);
            Acc sum = Acc(0);
            for (std::size_t j = 0; j < n; ++j) {
                s[j] = exp(s[j] - mx);
                sum  = sum + static_cast<Acc>(s[j]);
            }
            const T inv = static_cast<T>(Acc(1) / sum);
            for (std::size_t j = 0; j < n; ++j) s[j] = s[j] * inv;
            for (std::size_t d = 0; d < hd; ++d) {
                Acc acc = Acc(0);
                for (std::size_t j = 0; j < n; ++j)
                    acc = acc + static_cast<Acc>(s[j] * T(V(static_cast<SV>(j + bv), static_cast<SV>(ko + d + bv))));
                O(static_cast<SO>(i + bo), static_cast<SO>(qo + d + bo)) = static_cast<T>(acc);
            }
        }
}

/// Whether c shows any storage (an expression, or a view of one, shows none).
template <typename C>
bool self_attention_shows_storage(const C& c) {
    bool visible = false;
    for_each_storage_range(c, [&](const unsigned char*, const unsigned char*) { visible = true; });
    return visible;
}

} // namespace detail

/// Bidirectional multi-head attention of Q's rows over every row of K and V
/// (see the header).
template <typename MQ, typename MK, typename MV, typename MO>
    requires ((detail::SelfAttentionOutputMatrix<MO> && detail::SelfAttentionInputMatrix<MQ, typename MO::value_type>
               && detail::SelfAttentionInputMatrix<MK, typename MO::value_type>
               && detail::SelfAttentionInputMatrix<MV, typename MO::value_type>)
              MTL5_SELF_ATTENTION_DEVICE(MQ, MK, MV, MO))
void self_attention(const MQ& Q, const MK& K, const MV& V, std::size_t head_dim, double scale, MO& O) {
    detail::check_self_attention(Q, K, V, head_dim, O);
    if (Q.num_rows() == 0 || Q.num_cols() == 0) return;
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::self_attention_dispatches_v<MQ, MK, MV, MO>)
        interface::device::self_attention(Q, K, V, head_dim, scale, O);
    else
#endif
    {
        // O is written a row at a time, after its row's scores have read every
        // row of K and V: an O over an operand would change values not yet
        // read. So may an O that shows no storage, or an operand that shows
        // none.
        using detail::self_attention_shows_storage;
        if (!self_attention_shows_storage(Q) || !self_attention_shows_storage(K) ||
            !self_attention_shows_storage(V) || !self_attention_shows_storage(O) ||
            detail::storage_overlaps(O, Q) || detail::storage_overlaps(O, K) || detail::storage_overlaps(O, V)) {
            mat::dense2D<typename MO::value_type> t(Q.num_rows(), Q.num_cols());
            detail::self_attention_host(Q, K, V, head_dim, scale, t);
            constexpr std::size_t bo = detail::index_base_of<MO>();
            using SO = typename MO::size_type;
            for (std::size_t i = 0; i < static_cast<std::size_t>(Q.num_rows()); ++i)
                for (std::size_t j = 0; j < static_cast<std::size_t>(Q.num_cols()); ++j)
                    O(static_cast<SO>(i + bo), static_cast<SO>(j + bo)) = t(i, j);
            return;
        }
        detail::self_attention_host(Q, K, V, head_dim, scale, O);
    }
}

} // namespace mtl

#undef MTL5_SELF_ATTENTION_DEVICE
