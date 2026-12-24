#pragma once
// MTL5 -- element-wise operations on a gemm's result: bias add, GELU, SiLU
// and residual add, one at a time or fused into one pass (#1122)
//
//   bias_add(C, b):            C(i, j) += b[j], b broadcast over the rows;
//   gelu(C):                   C = x Phi(x), Phi the normal CDF (the erf form);
//   gelu(C, gelu_approximation::tanh):
//                              the tanh approximation,
//                              x / 2 (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)));
//   silu(C):                   C = x / (1 + e^-x);
//   residual_add(C, R):        C += R;
//   residual_mul(C, R):        C(i, j) *= R(i, j), element by element (#1137);
//   epilogue(C, b, act[, R[, residual_op::mul]]):
//                              C = act(C + b) + R, in one pass: the bias,
//                              then the activation, then the residual, as a
//                              transformer's layers apply them after a gemm;
//                              with residual_op::mul, C = act(C + b) * R;
//   glu(C, act, R):            C = act(C) * R, a gated linear unit: with
//                              activation::silu, SwiGLU's silu(gate) * up
//                              (#1137);
//   attention_temperature(X, pos0, scale, floor_len):
//                              row i, at position pos0 + i, scaled by
//                              1 + scale ln(floor((pos0 + i) / floor_len) + 1),
//                              as Llama 4's and Mistral 3's attention scale
//                              their queries (#1137).
//
// Every activation here is x s(x), with s in [0, 1]: the normal CDF, or a
// logistic sigmoid (the tanh form, since 1 + tanh(u) = 2 / (1 + e^-2u)). s is
// computed so that it does not cancel for negative x: erfc, not 1 + erf, and
// the sigmoid as e^z / (1 + e^z) below 0. Where s is 0 the result is 0, so
// that -inf maps to the limit 0, not to -inf * 0; +inf stays +inf, and a NaN
// stays NaN.
//
// Operands that are all in one device backend's memory run on its GPU (#1017),
// through interface/device_dispatch.hpp, as row_norm does: dense2D<float> C
// and R and a dense_vector<float> b in CUDA, HIP, Metal or Vulkan memory, and
// on CUDA and HIP also double. Every other operand computes here, on the host,
// in C's value type, which is an ordered Field.
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <mtl/concepts/matrix.hpp>
#include <mtl/concepts/vector.hpp>
#include <mtl/detail/activation.hpp>
#include <mtl/detail/exceptions.hpp>
#include <mtl/detail/same_object.hpp>
#include <mtl/math/identity.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/vec/dense_vector.hpp>
#include <mtl/operation/fuse.hpp>
#include <mtl/operation/row_reduce.hpp>
#include <mtl/interface/device_dispatch.hpp>

namespace mtl {

namespace detail {

/// The logistic sigmoid 1 / (1 + e^-z), without overflow: e^z / (1 + e^z) for
/// z < 0.
template <typename T>
T stable_sigmoid(T z) {
    using std::exp;
    if (z < math::zero<T>()) {
        const T e = exp(z);
        return e / (math::one<T>() + e);
    }
    return math::one<T>() / (math::one<T>() + exp(-z));
}

/// act(x) for one element (see the header comment).
template <typename T>
T activate(T x, activation act) {
    if (act == activation::identity) return x;
    T s;
    if (act == activation::silu) {
        s = stable_sigmoid(x);
    } else if (act == activation::gelu) {
        using std::erfc;
        using std::sqrt;
        s = erfc(-x / sqrt(T(2))) / T(2);
    } else {
        using std::sqrt;
        const T c = sqrt(T(2) / static_cast<T>(std::numbers::pi));
        s = stable_sigmoid(T(2) * c * (x + T(0.044715) * x * x * x));
    }
    return s == math::zero<T>() ? math::zero<T>() : x * s;
}

template <typename MC, typename VB, typename MR>
void check_epilogue(const MC& C, const VB* b, const MR* R, const char* who) {
    // Checked in every build: a device kernel takes its sizes from these.
    if constexpr (!std::is_void_v<VB>)
        if (b != nullptr && static_cast<std::size_t>(b->size()) != static_cast<std::size_t>(C.num_cols()))
            throw_or_abort(std::invalid_argument(std::string(who) + ": the bias's size is not the matrix's column count"));
    if constexpr (!std::is_void_v<MR>)
        if (R != nullptr && (static_cast<std::size_t>(R->num_rows()) != static_cast<std::size_t>(C.num_rows()) ||
                             static_cast<std::size_t>(R->num_cols()) != static_cast<std::size_t>(C.num_cols())))
            throw_or_abort(std::invalid_argument(std::string(who) + ": the residual's shape is not the matrix's"));
}

// C = act(C + b) + R (or * R, with residual_op::mul), element by element; b
// and R may be absent (null). Each
// element of C is read and then written once, so C in place is safe; b or R
// over C's storage goes through a copy first (see epilogue). Without
// Activates, act is identity and the activations are not instantiated, so
// bias_add and residual_add take a type with no exp or erfc. Only with Tempers
// is temp read and the logarithm instantiated, so an activation takes a type
// with no log, and attention_temperature one with no exp or erfc.
template <bool Activates, bool Tempers, typename MC, typename VB, typename MR>
void epilogue_host(MC& C, const VB* b, activation act, const MR* R, residual_op rop, const row_temperature* temp) {
    using T  = typename MC::value_type;
    using SR = decltype(C.num_rows());
    using SC = decltype(C.num_cols());
    constexpr std::size_t bc = index_base_of<MC>();
    for (SR i = 0; i < C.num_rows(); ++i) {
        // Row i's attention temperature, applied last: the integer quotient
        // floor((pos0 + i) / floor_len), then the logarithm in T.
        T t = math::one<T>();
        if constexpr (Tempers)
            if (temp != nullptr) {
                using std::log;
                const std::size_t q = (temp->pos0 + static_cast<std::size_t>(i)) / temp->floor_len;
                // q reaches T through double, as the scale does: a T need
                // not be constructible from std::size_t.
                const T tq = static_cast<T>(static_cast<double>(q));
                t = math::one<T>() + static_cast<T>(temp->scale) * log(tq + math::one<T>());
            }
        for (SC j = 0; j < C.num_cols(); ++j) {
            T v = static_cast<T>(C(i + SR(bc), j + SC(bc)));
            if constexpr (!std::is_void_v<VB>)
                if (b != nullptr) v = v + static_cast<T>((*b)(j));   // Scalar has +, not +=
            if constexpr (Activates) v = activate(v, act);
            if constexpr (!std::is_void_v<MR>)
                if (R != nullptr) {
                    constexpr std::size_t br = index_base_of<MR>();
                    const T r = static_cast<T>((*R)(i + SR(br), j + SC(br)));
                    // Two assignments: + and * may return different types,
                    // each converting to T, with no common type for ?:.
                    if (rop == residual_op::mul)
                        v = v * r;
                    else
                        v = v + r;
                }
            if constexpr (Tempers)
                if (temp != nullptr) v = v * t;
            C(i + SR(bc), j + SC(bc)) = v;
        }
    }
}

template <bool Activates, bool Tempers = false, typename MC, typename VB, typename MR>
void epilogue(MC& C, const VB* b, activation act, const MR* R, const char* who,
              residual_op rop = residual_op::add, const row_temperature* temp = nullptr) {
    check_epilogue(C, b, R, who);
    if (C.num_rows() == 0 || C.num_cols() == 0) return;
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::epilogue_dispatches_v<MC, VB, MR>) {
        interface::device::epilogue(C, b, act, R, rop, temp);
        return;
    } else
#endif
    {
        if constexpr (FieldMatrix<MC>) {
            // b or R over C's storage is read after C's element is written,
            // unless R is C itself (or an element-wise expression of it):
            // copy it first, as mult's results are (#840). R is walked as
            // dense2D's operator= walks an expression (#824), so a residual
            // such as trans(C) + Z is copied too. A bias that is not a
            // contiguous leaf, such as a vector expression, is copied
            // regardless, and so is any bias when C's storage cannot be seen
            // (as R is): its n elements cost little. Each is copied at most
            // once and the host loop runs on the copies, with no second
            // check: a C whose storage cannot be seen answers "copy" every
            // time, and a recheck of the copy would never end.
            auto with_bias = [&](const auto* r) {
                if constexpr (!std::is_void_v<VB>)
                    if (b != nullptr &&
                        (!contiguous_storage<VB> || !contiguous_storage<MC> || storage_overlaps(C, *b))) {
                        using SB = decltype(b->size());
                        vec::dense_vector<typename VB::value_type> v(b->size());
                        for (SB j = 0; j < b->size(); ++j) v(std::size_t(j)) = (*b)(j);
                        epilogue_host<Activates, Tempers>(C, static_cast<const decltype(v)*>(&v), act, r, rop, temp);
                        return;
                    }
                epilogue_host<Activates, Tempers>(C, b, act, r, rop, temp);
            };
            if constexpr (!std::is_void_v<MR>)
                if (R != nullptr && fused_reads_dest_elsewhere(C, *R)) {
                    using SR = decltype(R->num_rows());
                    using SC = decltype(R->num_cols());
                    constexpr std::size_t br = index_base_of<MR>();
                    mat::dense2D<typename MR::value_type> r(R->num_rows(), R->num_cols());
                    for (SR i = 0; i < R->num_rows(); ++i)
                        for (SC j = 0; j < R->num_cols(); ++j) r(i, j) = (*R)(i + SR(br), j + SC(br));
                    with_bias(static_cast<const decltype(r)*>(&r));
                    return;
                }
            with_bias(R);
        }
    }
}

template <typename M>
concept OrderedFieldMatrix = FieldMatrix<M> && std::totally_ordered<typename M::value_type>;

} // namespace detail

#ifdef MTL5_HAS_DEVICE_BACKEND
#define MTL5_EPILOGUE_DEVICE(MC, VB, MR) || interface::device::epilogue_dispatches_v<MC, VB, MR>
#else
#define MTL5_EPILOGUE_DEVICE(MC, VB, MR)
#endif

/// C = act(C + b) + R, in one pass; with residual_op::mul, C = act(C + b) * R,
/// element by element (#1137).
template <typename MC, typename VB, typename MR>
    requires ((detail::OrderedFieldMatrix<MC> && Vector<VB> && Matrix<MR>) MTL5_EPILOGUE_DEVICE(MC, VB, MR))
void epilogue(MC& C, const VB& b, activation act, const MR& R, residual_op rop = residual_op::add) {
    detail::epilogue<true>(C, &b, act, &R, "mtl::epilogue", rop);
}

/// C = act(C) * R, element by element: a gated linear unit (#1137). With
/// activation::silu it is SwiGLU's silu(gate) * up, with activation::gelu
/// GeGLU's, in one pass over C (the gate) and R (the up projection).
template <typename MC, typename MR>
    requires ((detail::OrderedFieldMatrix<MC> && Matrix<MR>) MTL5_EPILOGUE_DEVICE(MC, void, MR))
void glu(MC& C, activation act, const MR& R) {
    detail::epilogue<true>(C, static_cast<const void*>(nullptr), act, &R, "mtl::glu", residual_op::mul);
}

/// C = act(C + b), in one pass.
template <typename MC, typename VB>
    requires ((detail::OrderedFieldMatrix<MC> && Vector<VB>) MTL5_EPILOGUE_DEVICE(MC, VB, void))
void epilogue(MC& C, const VB& b, activation act) {
    detail::epilogue<true>(C, &b, act, static_cast<const void*>(nullptr), "mtl::epilogue");
}

/// C(i, j) += b[j].
template <typename MC, typename VB>
    requires ((detail::OrderedFieldMatrix<MC> && Vector<VB>) MTL5_EPILOGUE_DEVICE(MC, VB, void))
void bias_add(MC& C, const VB& b) {
    detail::epilogue<false>(C, &b, activation::identity, static_cast<const void*>(nullptr), "mtl::bias_add");
}

/// C += R.
template <typename MC, typename MR>
    requires ((detail::OrderedFieldMatrix<MC> && Matrix<MR>) MTL5_EPILOGUE_DEVICE(MC, void, MR))
void residual_add(MC& C, const MR& R) {
    detail::epilogue<false>(C, static_cast<const void*>(nullptr), activation::identity, &R, "mtl::residual_add");
}

/// C(i, j) *= R(i, j), element by element (#1137): a gated unit's product
/// with its activation applied apart (synapse's mul node).
template <typename MC, typename MR>
    requires ((detail::OrderedFieldMatrix<MC> && Matrix<MR>) MTL5_EPILOGUE_DEVICE(MC, void, MR))
void residual_mul(MC& C, const MR& R) {
    detail::epilogue<false>(C, static_cast<const void*>(nullptr), activation::identity, &R, "mtl::residual_mul",
                            residual_op::mul);
}

/// C = GELU(C), the erf form, or with gelu_approximation::tanh its tanh
/// approximation.
template <typename MC>
    requires (detail::OrderedFieldMatrix<MC> MTL5_EPILOGUE_DEVICE(MC, void, void))
void gelu(MC& C, gelu_approximation form = gelu_approximation::none) {
    detail::epilogue<true>(C, static_cast<const void*>(nullptr),
                     form == gelu_approximation::tanh ? activation::gelu_tanh : activation::gelu,
                     static_cast<const void*>(nullptr), "mtl::gelu");
}

/// Row i of X, at position pos0 + i, scaled by its attention temperature
/// 1 + scale ln(floor((pos0 + i) / floor_len) + 1) (#1137), as llama.cpp
/// scales Llama 4's and Mistral 3's queries. floor_len must be at least 1.
/// On a device the logarithm is the GPU's, in the last bits.
template <typename MX>
    requires (detail::OrderedFieldMatrix<MX> MTL5_EPILOGUE_DEVICE(MX, void, void))
void attention_temperature(MX& X, std::size_t pos0, double scale, std::size_t floor_len) {
    if (floor_len == 0)
        detail::throw_or_abort(std::invalid_argument("mtl::attention_temperature: floor_len must be at least 1"));
    // The last row's position, pos0 + rows - 1, must not wrap. A matrix with
    // no elements (either dimension 0) has no position to scale.
    const auto rows = static_cast<std::size_t>(X.num_rows());
    if (rows > 0 && X.num_cols() > 0 && pos0 > std::numeric_limits<std::size_t>::max() - (rows - 1))
        detail::throw_or_abort(std::invalid_argument("mtl::attention_temperature: pos0 + " + std::to_string(rows - 1) +
                                                     " exceeds std::size_t"));
    const row_temperature t{pos0, floor_len, scale};
    detail::epilogue<false, true>(X, static_cast<const void*>(nullptr), activation::identity,
                           static_cast<const void*>(nullptr), "mtl::attention_temperature", residual_op::add, &t);
}

/// C = SiLU(C) = C / (1 + e^-C).
template <typename MC>
    requires (detail::OrderedFieldMatrix<MC> MTL5_EPILOGUE_DEVICE(MC, void, void))
void silu(MC& C) {
    detail::epilogue<true>(C, static_cast<const void*>(nullptr), activation::silu, static_cast<const void*>(nullptr),
                     "mtl::silu");
}

#undef MTL5_EPILOGUE_DEVICE

} // namespace mtl
