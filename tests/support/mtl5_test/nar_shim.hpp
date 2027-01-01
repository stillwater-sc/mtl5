#pragma once
// MTL5 test support -- nar_shim: a double whose NaN compares as a posit's NaR.
//
// A posit is ordered as the signed integer of its bits. NaR, its one value that
// is not a real, is then equal to itself and less than every number. So `r <= tol`
// holds for it, and `r != r` does not: the two usual guards against a NaN pass it.
// The arithmetic is double's, so a solver run on nar_shim and on double_shim
// should take the same path, also when it meets a NaN.
//
// Test-only, like native_shim: not under include/mtl, and not installed.
#include <cmath>
#include <compare>
#include <limits>
#include <ostream>
#include <type_traits>

#include <mtl5_test/limits_of.hpp>

namespace mtl5_test {

class nar_shim {
    double v;

public:
    nar_shim() = default;
    template <typename A>
        requires std::is_arithmetic_v<A>
    constexpr explicit nar_shim(A a) noexcept : v(static_cast<double>(a)) {}
    constexpr explicit operator double() const noexcept { return v; }

    friend constexpr nar_shim operator+(nar_shim a, nar_shim b) noexcept { return nar_shim(a.v + b.v); }
    friend constexpr nar_shim operator-(nar_shim a, nar_shim b) noexcept { return nar_shim(a.v - b.v); }
    friend constexpr nar_shim operator*(nar_shim a, nar_shim b) noexcept { return nar_shim(a.v * b.v); }
    friend constexpr nar_shim operator/(nar_shim a, nar_shim b) noexcept { return nar_shim(a.v / b.v); }
    friend constexpr nar_shim operator-(nar_shim a) noexcept { return nar_shim(-a.v); }
    constexpr nar_shim& operator+=(nar_shim o) noexcept { v += o.v; return *this; }
    constexpr nar_shim& operator-=(nar_shim o) noexcept { v -= o.v; return *this; }
    constexpr nar_shim& operator*=(nar_shim o) noexcept { v *= o.v; return *this; }
    constexpr nar_shim& operator/=(nar_shim o) noexcept { v /= o.v; return *this; }

    // A total order, with the NaN below every number and equal to itself.
    friend constexpr std::weak_ordering operator<=>(nar_shim a, nar_shim b) noexcept {
        const bool na = a.v != a.v, nb = b.v != b.v;
        if (na || nb) return nb <=> na;
        return a.v < b.v ? std::weak_ordering::less
             : a.v > b.v ? std::weak_ordering::greater : std::weak_ordering::equivalent;
    }
    friend constexpr bool operator==(nar_shim a, nar_shim b) noexcept { return (a <=> b) == 0; }

    friend nar_shim abs(nar_shim a) { return nar_shim(std::abs(a.v)); }
    friend nar_shim sqrt(nar_shim a) { return nar_shim(std::sqrt(a.v)); }
    friend nar_shim frexp(nar_shim a, int* e) { return nar_shim(std::frexp(a.v, e)); }
    friend nar_shim ldexp(nar_shim a, int e) { return nar_shim(std::ldexp(a.v, e)); }
    friend std::ostream& operator<<(std::ostream& os, nar_shim a) { return os << a.v; }
};

} // namespace mtl5_test

template <> class std::numeric_limits<mtl5_test::nar_shim> : public mtl5_test::limits_of<mtl5_test::nar_shim, double> {};
