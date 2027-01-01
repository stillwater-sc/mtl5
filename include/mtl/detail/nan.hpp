#pragma once
// MTL5 -- is this value a NaN, in any number type?
//
// `a != a` finds an IEEE NaN, but not a posit's NaR: a posit compares as the
// signed integer of its bits, so NaR is equal to itself and less than every
// number. `r <= tol` is then true for it, and a Krylov solver whose residual had
// become NaR reported that it had converged.
#include <concepts>
#include <limits>
#include <type_traits>

namespace mtl::detail {

/// True for a NaN, unordered or not. A type without `!=` has none to find.
template <typename T>
constexpr bool is_nan_value(const T& a) {
    if constexpr (std::is_arithmetic_v<T>) {
        return a != a;
    } else if constexpr (requires { { a != a } -> std::convertible_to<bool>; }) {
        if (a != a) return true;
        // A number type's numeric_limits may be partial: one that names no NaN has none here.
        if constexpr (requires { { a == std::numeric_limits<T>::quiet_NaN() } -> std::convertible_to<bool>;
                                 requires bool(std::numeric_limits<T>::has_quiet_NaN); })
            return a == std::numeric_limits<T>::quiet_NaN();
        else
            return false;
    } else {
        return false;
    }
}

/// True when a magnitude, or any value that is not negative, is neither a NaN nor infinite.
template <typename T>
constexpr bool is_finite_magnitude(const T& a) {
    return !is_nan_value(a) && a <= std::numeric_limits<T>::max();
}

} // namespace mtl::detail
