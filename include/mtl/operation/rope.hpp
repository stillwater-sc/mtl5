#pragma once
// MTL5 -- rope(X, head_dim, pos0, theta_scale[, freq_factors][, mode][, scaling]):
// rotary position embedding over the rows of X (#1137).
//
// Row i of X is the token at position pos = pos0 + i, and holds
// X.num_cols() / head_dim heads of head_dim elements. Pair k of every head
// (k < head_dim / 2) is turned by the angle
//   theta_k = pos * theta_scale^k / freq_factors[k],
// the power built by repeated multiplication, theta_{k+1} = theta_k *
// theta_scale, as ggml's rope cache builds it:
//   (x0, x1) -> (x0 cos t - x1 sin t, x0 sin t + x1 cos t), each times mscale.
// mode picks the pairs: rope_mode::normal (x[2k], x[2k + 1]), as GGUF stores
// Llama's Q and K, or rope_mode::neox (x[k], x[k + head_dim / 2]), Qwen2's.
// Without freq_factors every factor is 1.
//
// With the default rope_scaling, t = theta_k and mscale = 1: plain RoPE.
// YaRN (scaling.ext_factor != 0) follows ggml's rope_yarn operation for
// operation:
//   theta_interp = freq_scale * theta_extrap, theta_extrap = theta_k / ff_k,
//   ramp = (1 - clamp((k - corr_low) / max(0.001, corr_high - corr_low), 0, 1)) * ext_factor,
//   t = theta_interp (1 - ramp) + theta_extrap ramp,
//   mscale = attn_factor (1 + 0.1 ln(1 / freq_scale)).
// rope_theta_scale(base, head_dim) and rope_yarn_corr_dims give theta_scale
// and the correction dimensions as ggml computes them, in float.
//
// On the host the arithmetic is in X's value type: for float it is ggml's
// CPU path. X is rotated in place. On a GPU backend, when X (and the factors)
// are in its memory: float everywhere, double on CUDA and HIP, through one
// kernel per backend. The device's cos, sin and division may differ from the
// host's in the last bits, and an angle's last bit is worth pos * 2^-24
// radians in float.
//
// Checked in every build (std::invalid_argument): head_dim is even and not
// 0, it divides X's column count, freq_factors has head_dim / 2 elements,
// and pos0 + rows - 1 fits in std::size_t when X has elements.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <mtl/concepts/matrix.hpp>
#include <mtl/concepts/vector.hpp>
#include <mtl/detail/activation.hpp>
#include <mtl/detail/exceptions.hpp>
#include <mtl/detail/index.hpp>
#include <mtl/interface/device_dispatch.hpp>
#include <mtl/math/identity.hpp>

#ifdef MTL5_HAS_DEVICE_BACKEND
#define MTL5_ROPE_DEVICE(MX, VF) || interface::device::rope_dispatches_v<MX, VF>
#else
#define MTL5_ROPE_DEVICE(MX, VF)
#endif

namespace mtl {

/// theta_scale = base^(-2 / head_dim), computed in float as ggml does.
inline float rope_theta_scale(float base, std::size_t head_dim) {
    if (head_dim == 0) detail::throw_or_abort(std::invalid_argument("mtl::rope_theta_scale: head_dim must not be 0"));
    return std::pow(base, -2.0f / static_cast<float>(head_dim));
}

/// ggml_rope_yarn_corr_dims: the pair range [low, high] over which YaRN ramps
/// from extrapolation to interpolation, for a model trained on n_ctx_orig
/// positions, with n_dims rotated dimensions. Computed in float, as ggml does.
inline std::array<float, 2> rope_yarn_corr_dims(std::size_t n_dims, std::size_t n_ctx_orig, float base,
                                                float beta_fast, float beta_slow) {
    const float two_pi = 2.0f * std::numbers::pi_v<float>;
    const auto  corr_dim = [&](float n_rot) {
        return static_cast<float>(n_dims) * std::log(static_cast<float>(n_ctx_orig) / (n_rot * two_pi)) /
               (2 * std::log(base));
    };
    const float start = std::floor(corr_dim(beta_fast));
    const float end   = std::ceil(corr_dim(beta_slow));
    return {std::max(0.0f, start), std::min(static_cast<float>(n_dims) - 1, end)};
}

namespace detail {

template <typename M>
concept OrderedFieldRopeMatrix = FieldMatrix<M> && std::totally_ordered<typename M::value_type>;

template <typename MX, typename VF>
void check_rope(const MX& X, const VF* f, const rope_params& p) {
    const auto rows = static_cast<std::size_t>(X.num_rows());
    const auto cols = static_cast<std::size_t>(X.num_cols());
    if (p.head_dim == 0 || p.head_dim % 2 != 0)
        throw_or_abort(std::invalid_argument("mtl::rope: head_dim must be even and not 0, not " +
                                             std::to_string(p.head_dim)));
    if (cols % p.head_dim != 0)
        throw_or_abort(std::invalid_argument("mtl::rope: head_dim " + std::to_string(p.head_dim) +
                                             " does not divide the " + std::to_string(cols) + " columns"));
    if constexpr (!std::is_void_v<VF>)
        if (f != nullptr && static_cast<std::size_t>(f->size()) != p.head_dim / 2)
            throw_or_abort(std::invalid_argument("mtl::rope: " + std::to_string(f->size()) +
                                                 " frequency factors for a head of " + std::to_string(p.head_dim)));
    if (rows > 0 && cols > 0 && p.pos0 > std::numeric_limits<std::size_t>::max() - (rows - 1))
        throw_or_abort(std::invalid_argument("mtl::rope: pos0 + " + std::to_string(rows - 1) +
                                             " exceeds std::size_t"));
}

/// The host path (see the header): for each row, the cos and sin of every
/// pair, then every head turned by them.
template <typename MX, typename VF>
void rope_host(MX& X, const VF* f, const rope_params& p) {
    using T  = typename MX::value_type;
    using SR = decltype(X.num_rows());
    using SC = decltype(X.num_cols());
    using std::cos;
    using std::log;
    using std::sin;
    constexpr std::size_t b = index_base_of<MX>();
    const std::size_t     half  = p.head_dim / 2;
    const std::size_t     cols  = static_cast<std::size_t>(X.num_cols());
    const std::size_t     step  = p.mode == rope_mode::normal ? 2 : 1;       // pair k is (x[step k], ...
    const std::size_t     other = p.mode == rope_mode::normal ? 1 : half;    // ... x[step k + other])
    // The factors, copied: a vector over X's storage reads them before X is
    // written, and so does any other.
    std::vector<T> ff(half, math::one<T>());
    if constexpr (!std::is_void_v<VF>)
        if (f != nullptr) {
            using SF = decltype(f->size());
            for (std::size_t k = 0; k < half; ++k) ff[k] = static_cast<T>((*f)(static_cast<SF>(k)));
        }
    const rope_scaling& s = p.scaling;
    const T ts          = static_cast<T>(p.theta_scale);
    const T freq_scale  = static_cast<T>(s.freq_scale);
    const T ext_factor  = static_cast<T>(s.ext_factor);
    const T corr_low    = static_cast<T>(s.corr_low);
    const T corr_span   = std::max(static_cast<T>(0.001), static_cast<T>(s.corr_high) - corr_low);
    const bool yarn     = s.ext_factor != 0;
    // mscale is the same for every pair: attn_factor, times 1 + 0.1 ln(1 /
    // freq_scale) under YaRN.
    T mscale = static_cast<T>(s.attn_factor);
    if (yarn) mscale = mscale * (math::one<T>() + static_cast<T>(0.1) * log(math::one<T>() / freq_scale));
    std::vector<T> c(half), sn(half);
    for (SR i = 0; i < X.num_rows(); ++i) {
        // The position reaches T through double: a T need not be
        // constructible from std::size_t, and for float this rounds once.
        T theta = static_cast<T>(static_cast<double>(p.pos0 + static_cast<std::size_t>(i)));
        for (std::size_t k = 0; k < half; ++k) {
            const T theta_extrap = theta / ff[k];
            const T theta_interp = freq_scale * theta_extrap;
            T       t            = theta_interp;
            if (yarn) {
                const T y    = (static_cast<T>(static_cast<double>(k)) - corr_low) / corr_span;
                const T ramp = (math::one<T>() - std::min(math::one<T>(), std::max(math::zero<T>(), y))) * ext_factor;
                t            = theta_interp * (math::one<T>() - ramp) + theta_extrap * ramp;
            }
            c[k]  = cos(t) * mscale;
            sn[k] = sin(t) * mscale;
            theta = theta * ts;
        }
        for (std::size_t h = 0; h < cols; h += p.head_dim)
            for (std::size_t k = 0; k < half; ++k) {
                const SR      r  = i + SR(b);
                const SC      j0 = static_cast<SC>(h + step * k + b);
                const SC      j1 = static_cast<SC>(h + step * k + other + b);
                const T       x0 = X(r, j0);
                const T       x1 = X(r, j1);
                X(r, j0)         = x0 * c[k] - x1 * sn[k];
                X(r, j1)         = x0 * sn[k] + x1 * c[k];
            }
    }
}

template <typename MX, typename VF>
void rope(MX& X, const VF* f, const rope_params& p) {
    check_rope(X, f, p);
    if (X.num_rows() == 0 || X.num_cols() == 0) return;
#ifdef MTL5_HAS_DEVICE_BACKEND
    if constexpr (interface::device::rope_dispatches_v<MX, VF>)
        interface::device::rope(X, f, p);
    else
#endif
        rope_host(X, f, p);
}

} // namespace detail

/// Rotary position embedding over the rows of X, row i at position pos0 + i,
/// with every frequency factor 1 (see the header).
template <typename MX>
    requires (detail::OrderedFieldRopeMatrix<MX> MTL5_ROPE_DEVICE(MX, void))
void rope(MX& X, std::size_t head_dim, std::size_t pos0, double theta_scale, rope_mode mode = rope_mode::normal,
          const rope_scaling& scaling = {}) {
    detail::rope(X, static_cast<const void*>(nullptr), rope_params{head_dim, pos0, theta_scale, mode, scaling});
}

/// Rotary position embedding over the rows of X, row i at position pos0 + i,
/// pair k's angle divided by freq_factors(k) (see the header).
template <typename MX, typename VF>
    requires ((detail::OrderedFieldRopeMatrix<MX> && Vector<VF>) MTL5_ROPE_DEVICE(MX, VF))
void rope(MX& X, std::size_t head_dim, std::size_t pos0, double theta_scale, const VF& freq_factors,
          rope_mode mode = rope_mode::normal, const rope_scaling& scaling = {}) {
    detail::rope(X, &freq_factors, rope_params{head_dim, pos0, theta_scale, mode, scaling});
}

} // namespace mtl

#undef MTL5_ROPE_DEVICE
