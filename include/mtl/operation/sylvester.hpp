#pragma once
// MTL5 -- Sylvester equations A X + X B = C and A X - X B = C (#650)
//
// sylvester_triangular() solves the equation when A and B are already upper
// quasi-triangular (a real Schur form: 1x1 and 2x2 diagonal blocks) or upper
// triangular (a complex Schur form). It is a block back substitution, the
// algorithm of Bartels & Stewart (1972) as LAPACK's trsyl implements it:
// X is computed one diagonal block at a time, and each block solves a system
// of at most four unknowns.
//
// sylvester() solves it for general A and B, by reducing both to Schur form
// first (Bartels-Stewart), as MATLAB's sylvester does: the real Schur form for
// real A and B, the complex one for complex A and B (#650).
//
// Both are generic in the element type: they need + - * /, comparisons, and
// abs found by ADL, so they run for posits, cfloats, LNS, double-double and
// the other user-defined types, real or complex. dense2D<float/double> and
// dense2D<std::complex<float/double>> dispatch to LAPACK trsyl when
// MTL5_HAS_LAPACK is defined.
#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <mtl/concepts/matrix.hpp>
#include <mtl/concepts/scalar.hpp>
#include <mtl/concepts/magnitude.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/math/accumulator_traits.hpp>
#include <mtl/math/pow2_scaling.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/operation/schur.hpp>
#include <mtl/detail/unit_roundoff.hpp>
#include <mtl/interface/dispatch_traits.hpp>
#ifdef MTL5_HAS_LAPACK
#include <mtl/interface/lapack.hpp>
#endif

namespace mtl {

/// The sign between the two terms of a Sylvester equation:
/// plus for A X + X B = C, minus for A X - X B = C.
enum class sylvester_sign { plus, minus };

/// The solution of a Sylvester equation.
template <typename Value>
struct sylvester_result {
    mat::dense2D<Value> X;  ///< the solution
    /// True when the equation is singular or nearly so: an eigenvalue of A is
    /// within roundoff of an eigenvalue of -B (of B, for sylvester_sign::minus).
    /// Pivots below that threshold were replaced by it, so X solves a nearby
    /// equation and may be large and inaccurate, as with LAPACK trsyl's info = 1.
    bool perturbed = false;
};

/// The solution of a Sylvester equation scaled against overflow, as LAPACK
/// trsyl returns it: X solves A X + sgn X B = scale * C with 0 < scale <= 1.
/// scale < 1 only when the solution itself, or an intermediate of its
/// computation, would exceed the range of the element type.
template <typename Value>
struct sylvester_scaled_result {
    mat::dense2D<Value> X;          ///< the solution of the scaled equation
    magnitude_t<Value> scale{1};    ///< the factor applied to C, in (0, 1]
    bool perturbed = false;         ///< as in sylvester_result
};

namespace detail {

/// Whether a solution entry is representable: finite, and below the largest
/// value of the real type (a posit saturates there rather than overflowing).
/// A complex entry is checked part by part: (0.8 max, 0.8 max) is representable
/// although its modulus is not (review of #990).
template <typename T>
bool sylvester_representable(const T& x) {
    using std::abs;
    using real_type = magnitude_t<T>;
    if (!(x - x == T(0))) return false;
    const real_type big = std::numeric_limits<real_type>::max();
    if constexpr (is_complex_v<T>)
        return abs(x.real()) < big && abs(x.imag()) < big;
    else
        return abs(x) < big;
}

/// The diagonal blocks of an upper quasi-triangular square matrix, as their
/// starting indices followed by n. A 2x2 block starts at k when T(k+1, k) != 0.
/// Throws std::invalid_argument when T is not square or not quasi-triangular:
/// a nonzero below the subdiagonal, or two adjacent nonzero subdiagonals.
template <typename M>
std::vector<std::size_t> quasi_triangular_blocks(const M& T, const char* who, const char* name) {
    using value_type = typename M::value_type;
    const std::size_t n = T.num_rows();
    if (T.num_cols() != n)
        throw std::invalid_argument(std::string(who) + ": " + name + " must be square");
    const value_type zero(0);
    for (std::size_t j = 0; j < n; ++j)
        for (std::size_t i = j + 2; i < n; ++i)
            if (!(T(i, j) == zero))
                throw std::invalid_argument(std::string(who) + ": " + name +
                                            " must be upper quasi-triangular");
    std::vector<std::size_t> starts;
    for (std::size_t k = 0; k < n; ) {
        starts.push_back(k);
        if (k + 1 < n && !(T(k + 1, k) == zero)) {
            if (k + 2 < n && !(T(k + 2, k + 1) == zero))
                throw std::invalid_argument(std::string(who) + ": " + name +
                                            " has two adjacent nonzero subdiagonal entries");
            k += 2;
        } else {
            k += 1;
        }
    }
    starts.push_back(n);
    return starts;
}

/// The range limits of a Sylvester solve, from numeric_limits:
///
/// - smlnum = safmin * (m n / eps), LAPACK trsyl's floor for the singularity
///   threshold. As in schur(), it is used only when it is below eps: a
///   fixed-point type's smallest value is no safe minimum, and half
///   precision's gives a floor near 0.06 m n.
/// - bignum = max * eps / (m n), the size above which the scaled solve scales.
///   For double and for posits it is LAPACK's eps / (safmin m n); unlike that
///   form it also suits a type whose safe minimum is far from 1 / max, such as
///   half. It is used only when it is above 1.
///
/// A type without numeric_limits has neither.
template <typename R>
struct sylvester_limits {
    R smlnum{};
    R bignum{};
    bool have_floor = false;
    bool have_bignum = false;
};

template <typename R>
sylvester_limits<R> make_sylvester_limits(std::size_t m, std::size_t n, const R& eps) {
    sylvester_limits<R> l;
    const R mn(double(m) * double(n));
    const R smlnum = std::numeric_limits<R>::min() * (mn / eps);
    if (smlnum > R(0) && smlnum < eps) {
        l.smlnum = smlnum;
        l.have_floor = true;
    }
    const R bignum = std::numeric_limits<R>::max() * eps / mn;
    if (bignum > R(1)) {
        l.bignum = bignum;
        l.have_bignum = true;
    }
    return l;
}

/// The largest power of two f <= 1 with x * f <= 1, for x > 1.
template <typename R>
R scale_down_to_one(R x) {
    R f(1);
    const R half(0.5);
    for (int i = 0; i < 100000 && x * f > R(1); ++i) f = f * half;
    return f;
}

/// x * 2^k, part by part for a complex type: exact in a binary type unless
/// the result overflows or becomes subnormal.
template <typename Value>
Value sylvester_scale_pow2(const Value& x, int k) {
    using real_type = magnitude_t<Value>;
    if constexpr (is_complex_v<Value>)
        return Value(math::pow2_scaling<real_type>::scale(x.real(), k),
                     math::pow2_scaling<real_type>::scale(x.imag(), k));
    else
        return math::pow2_scaling<real_type>::scale(x, k);
}

/// Solve the p*q unknowns of a p x p block a and a q x q block b (p, q <= 2),
///
///   a y + sgn y b = scaloc * rhs,
///
/// written as the Kronecker system (I_q (x) a + sgn b^T (x) I_p) vec(y) =
/// vec(rhs), by Gaussian elimination with complete pivoting, as LAPACK's dlasy2
/// does. A pivot no larger in magnitude than smin is replaced by smin; the
/// return value says whether that happened. On return rhs holds y.
///
/// scaloc is 1 unless `scaled` and a division in the back substitution would
/// exceed lim.bignum. Then the right-hand side, and the part of y already computed,
/// are scaled by a power of two that brings the dividend to at most 1, as
/// LAPACK's 1x1 case does with 1 / |dividend|; scaloc is the product of those
/// factors.
/// x / y, by Smith's algorithm for a complex T: a standard library may divide
/// a std::complex naively, through |y|^2, which overflows for y near
/// (0.8 max, 0.8 max) and gave 0 on MSVC's (review of #990).
template <typename T>
T block_quotient(const T& x, const T& y) {
    if constexpr (is_complex_v<T>) return ladiv(x, y);
    else return x / y;
}

template <typename T, typename R>
bool solve_sylvester_block(const T (&a)[2][2], int p, const T (&b)[2][2], int q, const T& sgn,
                           T (&rhs)[2][2], const R& smin, const sylvester_limits<R>& lim,
                           bool scaled, R& scaloc) {
    using std::abs;
    const int n = p * q;
    T M[4][4];
    T v[4];
    const T zero(0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) M[i][j] = zero;
        v[i] = rhs[i % p][i / p];
    }
    // Row (r, c) is unknown r + p*c: sum_t a(r,t) y(t,c) + sgn sum_t y(r,t) b(t,c).
    for (int c = 0; c < q; ++c)
        for (int r = 0; r < p; ++r) {
            const int u = r + p * c;
            for (int t = 0; t < p; ++t) M[u][t + p * c] += a[r][t];
            for (int t = 0; t < q; ++t) M[u][r + p * t] += sgn * b[t][c];
        }

    bool perturbed = false;
    int col[4] = {0, 1, 2, 3};   // col[k]: the unknown held in column k
    for (int k = 0; k < n; ++k) {
        int pr = k, pc = k;
        R best = abs(M[k][k]);
        for (int i = k; i < n; ++i)
            for (int j = k; j < n; ++j)
                if (best < abs(M[i][j])) { best = abs(M[i][j]); pr = i; pc = j; }
        if (pr != k) {
            for (int j = 0; j < n; ++j) { const T t = M[k][j]; M[k][j] = M[pr][j]; M[pr][j] = t; }
            const T t = v[k]; v[k] = v[pr]; v[pr] = t;
        }
        if (pc != k) {
            for (int i = 0; i < n; ++i) { const T t = M[i][k]; M[i][k] = M[i][pc]; M[i][pc] = t; }
            const int t = col[k]; col[k] = col[pc]; col[pc] = t;
        }
        if (abs(M[k][k]) <= smin) { M[k][k] = T(smin); perturbed = true; }   // as dlasy2
        for (int i = k + 1; i < n; ++i) {
            const T f = block_quotient(M[i][k], M[k][k]);
            for (int j = k + 1; j < n; ++j) M[i][j] -= f * M[k][j];
            v[i] -= f * v[k];
        }
    }
    scaloc = R(1);
    T y[4];
    // The back substitution's products M_kj y_j can overflow although y does
    // not: a large off-diagonal pivot row times a y_j that a small second
    // pivot made large (review of issue 997's fix). When scaled, bound
    // |v_k| + sum_j |M_kj| |y_j| in binary exponents first, part by part for
    // a complex T, and scale the block's state by a power of two when the
    // bound could reach max. At most four terms, so 2 more bits.
    auto part = [](const T& x) -> R {
        using std::abs;
        if constexpr (is_complex_v<T>) {
            const R r = abs(x.real()), i = abs(x.imag());
            return r < i ? i : r;
        } else {
            return abs(x);
        }
    };
    using pow2 = math::pow2_scaling<R>;
    const int e_limit = pow2::exponent(std::numeric_limits<R>::max()) - 1;
    constexpr int complex_bit = is_complex_v<T> ? 1 : 0;
    for (int k = n; k-- > 0; ) {
        if (scaled) {
            int top = std::numeric_limits<int>::min();
            const R av = part(v[k]);
            if (av > R(0)) top = pow2::exponent(av) + 1;
            for (int j = k + 1; j < n; ++j) {
                const R am = part(M[k][j]), ay = part(y[j]);
                if (am > R(0) && ay > R(0)) {
                    const int e = pow2::exponent(am) + pow2::exponent(ay) + 2 + complex_bit;
                    if (top < e) top = e;
                }
            }
            if (top != std::numeric_limits<int>::min() && top + 2 > e_limit) {
                const int d = top + 2 - e_limit;
                for (int j = k + 1; j < n; ++j) y[j] = sylvester_scale_pow2(y[j], -d);
                for (int i = 0; i <= k; ++i) v[i] = sylvester_scale_pow2(v[i], -d);
                scaloc = pow2::scale(scaloc, -d);
            }
        }
        T s = v[k];
        for (int j = k + 1; j < n; ++j) s -= M[k][j] * y[j];
        // |s / M_kk| > bignum: scale everything computed so far and the
        // remaining right-hand side, so that |s| <= 1 and |y_k| <= 1 / smin.
        if (scaled && lim.have_bignum) {
            const R as = abs(s), am = abs(M[k][k]);
            if (am < R(1) && as > R(1) && as > lim.bignum * am) {
                const R f = scale_down_to_one(as);
                const T ft(f);
                s = s * ft;
                for (int j = k + 1; j < n; ++j) y[j] = y[j] * ft;
                for (int i = 0; i < k; ++i) v[i] = v[i] * ft;
                scaloc = scaloc * f;
            }
        }
        y[k] = block_quotient(s, M[k][k]);
    }
    for (int k = 0; k < n; ++k) rhs[col[k] % p][col[k] / p] = y[k];
    return perturbed;
}

/// The in-house solve behind sylvester_triangular (scaled == false: no
/// scaling, scale stays 1) and sylvester_triangular_scaled (scaled == true).
/// A, B and C are validated by the caller.
template <typename Accumulator, typename MA, typename MB, typename MC>
sylvester_scaled_result<typename MC::value_type>
sylvester_triangular_inhouse(const MA& A, const MB& B, const MC& C, sylvester_sign sign,
                             const std::vector<std::size_t>& ablocks,
                             const std::vector<std::size_t>& bblocks, bool scaled) {
    using value_type = typename MC::value_type;
    using real_type  = magnitude_t<value_type>;
    using size_type  = std::size_t;
    using std::abs;
    const size_type m = A.num_rows(), n = B.num_rows();

    // LAPACK trsyl's threshold: smin = max(eps * max(|a_ij|, |b_ij|), smlnum).
    // A complex entry is measured by its larger part, within sqrt(2) of the
    // modulus: the modulus of (0.8 max, 0.8 max) overflows, and an infinite
    // smin replaced every pivot (review of #990).
    const real_type eps = machine_epsilon<real_type>();
    auto size_of = [](const value_type& x) -> real_type {
        using std::abs;
        if constexpr (is_complex_v<value_type>) {
            const real_type r = abs(x.real()), i = abs(x.imag());
            return r < i ? i : r;
        } else {
            return abs(x);
        }
    };
    real_type norm(0);
    for (size_type i = 0; i < m; ++i)
        for (size_type j = 0; j < m; ++j)
            if (norm < size_of(A(i, j))) norm = size_of(A(i, j));
    for (size_type i = 0; i < n; ++i)
        for (size_type j = 0; j < n; ++j)
            if (norm < size_of(B(i, j))) norm = size_of(B(i, j));
    const auto lim = make_sylvester_limits<real_type>(m, n, eps);
    real_type smin = eps * norm;
    if (lim.have_floor && smin < lim.smlnum) smin = lim.smlnum;
    if (!(smin > real_type(0))) smin = eps;   // A and B are zero

    using Acc = std::conditional_t<std::is_void_v<Accumulator>, value_type, Accumulator>;
    using AT  = math::accumulator_traits<Acc, value_type>;
    const bool plus = sign == sylvester_sign::plus;
    const value_type sgn = plus ? value_type(1) : value_type(-1);

    sylvester_scaled_result<value_type> r{mat::dense2D<value_type>(m, n), real_type(1), false};
    auto& X = r.X;
    for (size_type i = 0; i < m; ++i)
        for (size_type j = 0; j < n; ++j) X(i, j) = value_type(0);

    // The scaled solve bounds each block's right-hand side before forming it
    // (issue 997). Reference trsyl scales only at a division by a pivot below
    // 1, so a sum of products such as A(k, j) X(j, l) could overflow first and
    // X came back infinite with scale = 1, although the exact X fits. LAPACK's
    // trsyl3 bounds these sums; this is the same idea, block by block.
    //
    // The bound is |scale C_kl| + na max|A_kj| max|X_jl| + nb max|X_kj| max|B_jl|
    // over the block, with na and nb the numbers of terms, taken in binary
    // exponents so that the bound itself cannot overflow. A product of complex
    // entries has parts up to 2 |a|_part |b|_part. Its target is max / 32:
    // the sum of three terms is below 4 times the largest, and Gaussian
    // elimination in a 4 x 4 block (2 x 2 against 2 x 2) grows an entry by at
    // most 8 with complete pivoting.
    // The product of the scalings must stay a positive value of the type, or
    // (X, scale) no longer represents the solution: in a narrow type such as
    // binary16, 2^-25 rounds to 0. That is reported rather than returned.
    auto require_positive_scale = [&] {
        if (!(r.scale > real_type(0)))
            throw std::overflow_error("mtl::sylvester_triangular_scaled: the scale factor that keeps the "
                                      "solve's intermediates in range underflows the element type");
    };
    using pow2 = math::pow2_scaling<real_type>;
    const int e_target = pow2::exponent(std::numeric_limits<real_type>::max()) - 5;
    constexpr int complex_bit = is_complex_v<value_type> ? 1 : 0;
    auto exponent_or_none = [](const real_type& x, int& e) {
        if (!(x > real_type(0))) return false;
        e = pow2::exponent(x);
        return true;
    };
    // The exponent by which the bound exceeds the target, or 0.
    auto rhs_excess = [&](size_type k, int p, size_type l, int q) -> int {
        const size_type k1 = k + static_cast<size_type>(p), l1 = l + static_cast<size_type>(q);
        real_type cw(0), aw(0), xa(0), bw(0), xb(0);
        for (size_type i = k; i < k1; ++i)
            for (size_type c = l; c < l1; ++c)
                if (cw < size_of(C(i, c))) cw = size_of(C(i, c));
        for (size_type i = k; i < k1; ++i)
            for (size_type j = k1; j < m; ++j)
                if (aw < size_of(A(i, j))) aw = size_of(A(i, j));
        for (size_type j = k1; j < m; ++j)
            for (size_type c = l; c < l1; ++c)
                if (xa < size_of(X(j, c))) xa = size_of(X(j, c));
        for (size_type j = 0; j < l; ++j)
            for (size_type c = l; c < l1; ++c)
                if (bw < size_of(B(j, c))) bw = size_of(B(j, c));
        for (size_type i = k; i < k1; ++i)
            for (size_type j = 0; j < l; ++j)
                if (xb < size_of(X(i, j))) xb = size_of(X(i, j));
        // Each term t < 2^(e + 1); the exponent of r.scale is at most 0.
        int top = std::numeric_limits<int>::min();
        int ec = 0, es = 0, ea = 0, ex = 0, en = 0;
        if (exponent_or_none(cw, ec) && exponent_or_none(r.scale, es)) top = top < ec + es + 2 ? ec + es + 2 : top;
        if (exponent_or_none(aw, ea) && exponent_or_none(xa, ex) &&
            exponent_or_none(real_type(double(m - k1)), en))
            top = top < ea + ex + en + 3 + complex_bit ? ea + ex + en + 3 + complex_bit : top;
        if (exponent_or_none(bw, ea) && exponent_or_none(xb, ex) && exponent_or_none(real_type(double(l)), en))
            top = top < ea + ex + en + 3 + complex_bit ? ea + ex + en + 3 + complex_bit : top;
        return top > e_target ? top - e_target : 0;
    };
    for (size_type lb = 0; lb + 1 < bblocks.size(); ++lb) {
        const size_type l = bblocks[lb];
        const int q = static_cast<int>(bblocks[lb + 1] - l);
        for (size_type kb = ablocks.size() - 1; kb-- > 0; ) {
            const size_type k = ablocks[kb];
            const int p = static_cast<int>(ablocks[kb + 1] - k);
            value_type a[2][2], b[2][2], rhs[2][2];
            for (int i = 0; i < p; ++i)
                for (int j = 0; j < p; ++j) a[i][j] = A(k + i, k + j);
            for (int i = 0; i < q; ++i)
                for (int j = 0; j < q; ++j) b[i][j] = B(l + i, l + j);
            // rhs = scale C_kl - sum_{j past block k} A(k, j) X(j, l)
            //                  - sgn sum_{j before block l} X(k, j) B(j, l)
            if (scaled) {
                const int d = rhs_excess(k, p, l, q);
                if (d > 0) {
                    // Everything solved so far, and C through r.scale, by 2^-d.
                    for (size_type i = 0; i < m; ++i)
                        for (size_type j = 0; j < n; ++j) X(i, j) = sylvester_scale_pow2(X(i, j), -d);
                    r.scale = math::pow2_scaling<real_type>::scale(r.scale, -d);
                    require_positive_scale();
                }
            }
            const bool c_scaled = !(r.scale == real_type(1));
            const value_type sc(r.scale);
            for (int i = 0; i < p; ++i)
                for (int c = 0; c < q; ++c) {
                    const size_type row = k + static_cast<size_type>(i);
                    const size_type cl  = l + static_cast<size_type>(c);
                    Acc acc;
                    AT::assign(acc, c_scaled ? value_type(C(row, cl) * sc) : value_type(C(row, cl)));
                    for (size_type j = k + static_cast<size_type>(p); j < m; ++j)
                        AT::add_product(acc, -A(row, j), X(j, cl));
                    for (size_type j = 0; j < l; ++j)
                        AT::add_product(acc, X(row, j), plus ? -B(j, cl) : B(j, cl));
                    rhs[i][c] = AT::template value<value_type>(acc);
                }
            real_type scaloc(1);
            if (solve_sylvester_block(a, p, b, q, sgn, rhs, smin, lim, scaled, scaloc))
                r.perturbed = true;
            if (!(scaloc == real_type(1))) {
                // Everything solved so far belongs to the old scale.
                const value_type f(scaloc);
                for (size_type i = 0; i < m; ++i)
                    for (size_type j = 0; j < n; ++j) X(i, j) = X(i, j) * f;
                r.scale = r.scale * scaloc;
                require_positive_scale();
            }
            for (int i = 0; i < p; ++i)
                for (int c = 0; c < q; ++c)
                    X(k + static_cast<size_type>(i), l + static_cast<size_type>(c)) = rhs[i][c];
        }
    }
    return r;
}

#ifdef MTL5_HAS_LAPACK
/// LAPACK trsyl on float/double or complex<float/double> dense matrices, for
/// op(A) = A and op(B) = B.
template <typename MA, typename MB, typename MC>
sylvester_scaled_result<typename MC::value_type> lapack_trsyl(const MA& A, const MB& B, const MC& C,
                                                              sylvester_sign sign) {
    using value_type = typename MC::value_type;
    using real_type  = magnitude_t<value_type>;
    const std::size_t m = C.num_rows(), n = C.num_cols();
    const int mi = static_cast<int>(m), ni = static_cast<int>(n);
    std::vector<value_type> a(m * m), b(n * n), c(m * n);
    for (std::size_t j = 0; j < m; ++j)
        for (std::size_t i = 0; i < m; ++i) a[j * m + i] = A(i, j);
    for (std::size_t j = 0; j < n; ++j)
        for (std::size_t i = 0; i < n; ++i) b[j * n + i] = B(i, j);
    for (std::size_t j = 0; j < n; ++j)
        for (std::size_t i = 0; i < m; ++i) c[j * m + i] = C(i, j);
    real_type scale(1);
    const int isgn = sign == sylvester_sign::plus ? 1 : -1;
    const int info = interface::lapack::trsyl('N', 'N', isgn, mi, ni, a.data(), mi > 0 ? mi : 1,
                                              b.data(), ni > 0 ? ni : 1, c.data(),
                                              mi > 0 ? mi : 1, &scale);
    if (info < 0)
        throw std::logic_error("mtl::sylvester_triangular: LAPACK trsyl rejected argument " +
                               std::to_string(-info));
    sylvester_scaled_result<value_type> r{mat::dense2D<value_type>(m, n), scale, info == 1};
    for (std::size_t j = 0; j < n; ++j)
        for (std::size_t i = 0; i < m; ++i) r.X(i, j) = c[j * m + i];
    return r;
}
#endif // MTL5_HAS_LAPACK

} // namespace detail

namespace detail {

/// Validate, dispatch and solve, for sylvester_triangular (scaled == false) and
/// sylvester_triangular_scaled (scaled == true).
template <typename Accumulator, typename MA, typename MB, typename MC>
sylvester_scaled_result<typename MC::value_type>
sylvester_triangular_solve(const MA& A, const MB& B, const MC& C, sylvester_sign sign, bool scaled) {
    using value_type = typename MC::value_type;
    using real_type  = magnitude_t<value_type>;
    static_assert(std::is_same_v<typename MA::value_type, value_type> &&
                  std::is_same_v<typename MB::value_type, value_type>,
                  "mtl::sylvester_triangular: A, B and C must have the same element type");
    constexpr const char* who = "mtl::sylvester_triangular";
    const auto ablocks = quasi_triangular_blocks(A, who, "A");
    const auto bblocks = quasi_triangular_blocks(B, who, "B");
    const std::size_t m = A.num_rows(), n = B.num_rows();
    if (C.num_rows() != m || C.num_cols() != n)
        throw std::invalid_argument("mtl::sylvester_triangular: C must be A.num_rows() x B.num_rows()");
    auto finite = [](const value_type& x) { return x - x == value_type(0); };
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < m; ++j)
            if (!finite(A(i, j))) throw std::invalid_argument("mtl::sylvester_triangular: A has a NaN or infinite entry");
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (!finite(B(i, j))) throw std::invalid_argument("mtl::sylvester_triangular: B has a NaN or infinite entry");
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (!finite(C(i, j))) throw std::invalid_argument("mtl::sylvester_triangular: C has a NaN or infinite entry");

    if (m == 0 || n == 0)
        return sylvester_scaled_result<value_type>{mat::dense2D<value_type>(m, n), real_type(1), false};

#ifdef MTL5_HAS_LAPACK
    // trsyl scales only at a division by a small pivot, so a block's sum of
    // products can overflow and return an infinite X with scale = 1 although
    // the exact X fits (issue 997). Such a result is solved again in-house,
    // which bounds those sums when scaled; unscaled, it reports the overflow.
    // trsyl also multiplies its scale factors without a check, so a long
    // chain of them can underflow to scale = 0 beside a finite, nonzero X
    // (review of #998). That result goes to the in-house solve too, which
    // reports it.
    auto acceptable = [&](const sylvester_scaled_result<value_type>& res) {
        if (!(res.scale > real_type(0))) return false;
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                if (!finite(res.X(i, j))) return false;
        return true;
    };
    if constexpr (interface::accumulator_allows_blas_v<Accumulator>) {
        if constexpr (interface::BlasDenseMatrix<MA> && interface::BlasDenseMatrix<MB> &&
                      interface::BlasDenseMatrix<MC>) {
            auto res = lapack_trsyl(A, B, C, sign);
            if (acceptable(res)) return res;
        } else if constexpr (interface::BlasHermitianMatrix<MA> && interface::BlasHermitianMatrix<MB> &&
                             interface::BlasHermitianMatrix<MC>) {
            // ctrsyl/ztrsyl read A and B as upper triangular: a 2x2 block would
            // be ignored, so such input takes the in-house path. So does a
            // coefficient whose modulus would overflow: ztrsyl's threshold is
            // eps times the largest modulus, which is then infinite, and it
            // replaces every pivot by it (review of #990).
            using part_type = typename value_type::value_type;
            const part_type big = std::numeric_limits<part_type>::max() / part_type(2);
            bool huge = false;
            auto scan = [&](const auto& M, std::size_t k) {
                using std::abs;
                for (std::size_t i = 0; i < k; ++i)
                    for (std::size_t j = 0; j < k; ++j)
                        if (abs(M(i, j).real()) > big || abs(M(i, j).imag()) > big) huge = true;
            };
            scan(A, m);
            scan(B, n);
            if (!huge && ablocks.size() == m + 1 && bblocks.size() == n + 1) {
                auto res = lapack_trsyl(A, B, C, sign);
                if (acceptable(res)) return res;
            }
        }
    }
#endif
    return sylvester_triangular_inhouse<Accumulator>(A, B, C, sign, ablocks, bblocks, scaled);
}

} // namespace detail

/// Solve A X + X B = scale * C (sylvester_sign::plus, the default) or
/// A X - X B = scale * C (sylvester_sign::minus) for X and a scale factor
/// 0 < scale <= 1, as LAPACK trsyl does. A and B are as for
/// sylvester_triangular(). Use as
/// `auto [X, scale, perturbed] = mtl::sylvester_triangular_scaled(TA, TB, C);`.
///
/// scale is 1 unless the solution, or an intermediate of its computation,
/// would exceed the range of the element type. Then the solve scales the
/// right-hand side down by powers of two as it goes, so that X stays
/// representable, and reports the product of those factors.
/// This is for callers that need only the direction or the relative size of X,
/// such as condition estimators, which solve many nearly singular equations;
/// sylvester_triangular() is the call for X itself.
///
/// The solve scales once a block's solution would exceed max * eps / (m n),
/// from numeric_limits; for double and for posits that is LAPACK's
/// eps / (safmin m n). The margin of eps / (m n) below the largest value keeps
/// the later sums of products of A, B and X in range. A type without
/// numeric_limits has no threshold and always gets scale = 1. It also scales
/// before forming a block's right-hand side, C_kl minus the sums of products
/// of A, B and the X already solved, once a bound on it, taken in binary
/// exponents, exceeds max / 32 (issue 997); reference trsyl leaves those sums
/// unguarded, as LAPACK's trsyl3 does not. A LAPACK result with an infinite or
/// NaN entry is solved again in-house. Scaling is by
/// powers of two, so entries of X far smaller than its largest can become
/// subnormal or zero; that is the price of a representable X.
///
/// Throws std::invalid_argument as sylvester_triangular() does. Dispatches to
/// LAPACK trsyl in the same cases, passing its scale through.
template <typename Accumulator = void, FieldMatrix MA, FieldMatrix MB, FieldMatrix MC>
auto sylvester_triangular_scaled(const MA& A, const MB& B, const MC& C,
                                 sylvester_sign sign = sylvester_sign::plus) {
    return detail::sylvester_triangular_solve<Accumulator>(A, B, C, sign, true);
}

/// Solve A X + X B = C (sylvester_sign::plus, the default) or A X - X B = C
/// (sylvester_sign::minus) for X, where A (m x m) and B (n x n) are upper
/// quasi-triangular, as schur() returns them, or upper triangular, as
/// rsf2csf() returns them. C and X are m x n. Use as
/// `auto [X, perturbed] = mtl::sylvester_triangular(TA, TB, C);`.
///
/// The equation has a unique solution exactly when A and -B (B, for minus)
/// have no eigenvalue in common. When they come within roundoff of one,
/// the result's `perturbed` flag is set; see sylvester_result.
///
/// Throws std::invalid_argument when A or B is not square or not upper
/// quasi-triangular, when C is not m x n, or when an entry of A, B or C is NaN
/// or infinite. Throws std::overflow_error when X is too large to represent in
/// the element type: an entry that is infinite, NaN, or at the type's largest
/// value, where a posit saturates. Without that check an IEEE type would return
/// infinities and a posit maxpos, silently. sylvester_triangular_scaled()
/// returns such an X scaled down instead. The in-house path solves unscaled
/// first, so it keeps the small entries of an X with a wide range. When that
/// overflows, it solves again scaled and returns X divided back if that fits:
/// a block's sum of products can overflow although X does not (issue 997).
///
/// In-house path, for every element type, real or complex:
///   - X is computed block column by block column of B from the left, and in
///     each, block row by block row of A from the bottom. Each block solves
///     A_kk Y + sgn Y B_ll = C_kl - sum_j A_kj X_jl - sgn sum_j X_kj B_jl, of at
///     most 2x2 unknowns, by complete pivoting (LAPACK dlasy2).
///   - The sums are accumulated in `Accumulator` (leading, default void: plain
///     arithmetic in the element type), so a quire makes each one exact.
///   - The singularity threshold is LAPACK trsyl's, eps * max(max|a_ij|,
///     max|b_ij|), with its safe-minimum floor when numeric_limits gives one
///     that is below eps.
///
/// Dispatches to LAPACK trsyl when MTL5_HAS_LAPACK is defined, the accumulator
/// is void and A, B and C are dense float/double, or dense complex<float/double>
/// with A and B upper triangular.
template <typename Accumulator = void, FieldMatrix MA, FieldMatrix MB, FieldMatrix MC>
auto sylvester_triangular(const MA& A, const MB& B, const MC& C,
                          sylvester_sign sign = sylvester_sign::plus) {
    using value_type = typename MC::value_type;
    using real_type  = magnitude_t<value_type>;
    using std::abs;
    constexpr const char* overflow_message =
        "mtl::sylvester_triangular: the solution is too large to represent in the element "
        "type (sylvester_triangular_scaled returns it scaled)";
    // A type without an infinity (a posit) saturates at its largest value, so
    // an intermediate that overflows can leave a wrong but finite X: 32 (P / 16)
    // saturates to P = maxpos, and a later division hides it. Such a type
    // takes the guarded, scaled solve from the start; it returns scale = 1 and
    // the unscaled X for input that never comes near the bound.
    constexpr bool saturating = !std::numeric_limits<real_type>::has_infinity;
    auto s = detail::sylvester_triangular_solve<Accumulator>(A, B, C, sign, saturating);
    const std::size_t m = s.X.num_rows(), n = s.X.num_cols();
    auto representable = [&](const mat::dense2D<value_type>& X) {
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                if (!detail::sylvester_representable(X(i, j))) return false;
        return true;
    };
    // The in-house solve does not scale, so overflow shows in X itself: an
    // infinity or NaN in an IEEE type, or an entry at the largest value in a
    // type that saturates (a posit's maxpos). The inputs are finite. An
    // overflow there may be only in an intermediate, a block's sum of products,
    // while X fits (issue 997): the scaled solve then returns X scaled, and X
    // is returned when dividing back fits.
    if (!saturating && s.scale == real_type(1) && !representable(s.X)) {
        s = detail::sylvester_triangular_solve<Accumulator>(A, B, C, sign, true);
        if (s.scale == real_type(1)) throw std::overflow_error(overflow_message);
    }
    if (!(s.scale == real_type(1))) {
        // LAPACK trsyl, or the scaled retry. X = X_scaled / scale is returned
        // when it is representable.
        // The largest part, not the modulus, as in sylvester_representable:
        // a complex X/scale with parts near max is representable although its
        // modulus is not (review of #990).
        real_type amax(0);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                if constexpr (is_complex_v<value_type>) {
                    if (amax < abs(s.X(i, j).real())) amax = abs(s.X(i, j).real());
                    if (amax < abs(s.X(i, j).imag())) amax = abs(s.X(i, j).imag());
                } else if (amax < abs(s.X(i, j))) {
                    amax = abs(s.X(i, j));
                }
            }
        const bool fits = amax <= std::numeric_limits<real_type>::max() * s.scale;
        if (!fits) throw std::overflow_error(overflow_message);
        const value_type sc(s.scale);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j) s.X(i, j) = s.X(i, j) / sc;
    }
    if (!representable(s.X)) throw std::overflow_error(overflow_message);
    return sylvester_result<value_type>{std::move(s.X), s.perturbed};
}

namespace detail {

/// The largest |x| over X's entries; for a complex type the largest |part|,
/// as in sylvester_representable.
template <typename Value>
magnitude_t<Value> sylvester_max_part(const mat::dense2D<Value>& X) {
    using std::abs;
    magnitude_t<Value> amax(0);
    for (std::size_t i = 0; i < X.num_rows(); ++i)
        for (std::size_t j = 0; j < X.num_cols(); ++j) {
            if constexpr (is_complex_v<Value>) {
                if (amax < abs(X(i, j).real())) amax = abs(X(i, j).real());
                if (amax < abs(X(i, j).imag())) amax = abs(X(i, j).imag());
            } else if (amax < abs(X(i, j))) {
                amax = abs(X(i, j));
            }
        }
    return amax;
}

/// The k >= 0 for which p * 2^-k <= bound: 0 when p <= bound already, and
/// otherwise the smallest k the binary exponents of p and bound guarantee.
/// p and bound are positive and finite.
template <typename R>
int sylvester_downscale_exponent(const R& p, const R& bound) {
    if (!(p > bound) || !(p - p == R(0))) return 0;
    // p < 2^(e_p + 1) and bound >= 2^e_b, so p 2^-(e_p + 1 - e_b) < bound.
    return math::pow2_scaling<R>::exponent(p) - math::pow2_scaling<R>::exponent(bound) + 1;
}

/// The part of sylvester() after its two Schur decompositions, for callers that
/// solve many equations with the same A and B (sqrtm_cond, issue 1105): A =
/// QA TA QA^H and B = QB TB QB^H, as schur() returns them, and C (m x n)
/// finite. Throws as sylvester() does after its schur() calls.
template <typename Accumulator, typename Value, typename MC>
sylvester_result<Value> sylvester_schur_solve(const mat::dense2D<Value>& QA, const mat::dense2D<Value>& TA,
                                              const mat::dense2D<Value>& QB, const mat::dense2D<Value>& TB,
                                              const MC& C, sylvester_sign sign) {
    using value_type = Value;
    using real_type  = magnitude_t<value_type>;
    using size_type  = std::size_t;
    const size_type m = TA.num_rows(), n = TB.num_rows();
    if (m == 0 || n == 0)
        return sylvester_result<value_type>{mat::dense2D<value_type>(m, n), false};

    // The Schur form of a finite matrix can still overflow: T's diagonal holds
    // the eigenvalues, which can exceed the largest entry by up to a factor n.
    // sylvester_triangular would report that as a NaN or infinite input.
    // A type with an infinity overflows to it, so an entry equal to max is a
    // valid coefficient (A = [max]); a type without one (a posit) saturates
    // there instead, so max itself is taken as overflow.
    auto schur_entry_ok = [](const value_type& x) {
        if constexpr (std::numeric_limits<real_type>::has_infinity)
            return x - x == value_type(0);
        else
            return detail::sylvester_representable(x);
    };
    auto require_schur = [&](const mat::dense2D<value_type>& Q, const mat::dense2D<value_type>& T,
                             const char* name) {
        for (size_type i = 0; i < T.num_rows(); ++i)
            for (size_type j = 0; j < T.num_cols(); ++j)
                if (!schur_entry_ok(T(i, j)) || !schur_entry_ok(Q(i, j)))
                    throw std::overflow_error(std::string("mtl::sylvester: the Schur form of ") + name +
                                              " is too large to represent in the element type, although " +
                                              name + " is finite");
    };
    require_schur(QA, TA, "A");
    require_schur(QB, TB, "B");

    // Q^H: the transpose, conjugated for a complex type.
    auto transpose = [](const mat::dense2D<value_type>& Q) {
        mat::dense2D<value_type> Qt(Q.num_cols(), Q.num_rows());
        for (size_type i = 0; i < Q.num_rows(); ++i)
            for (size_type j = 0; j < Q.num_cols(); ++j) {
                if constexpr (is_complex_v<value_type>) Qt(j, i) = std::conj(Q(i, j));
                else Qt(j, i) = Q(i, j);
            }
        return Qt;
    };

    // Inputs to a basis change with no part above `bound` keep every entry and
    // partial sum in range, with a factor of 2 to spare: 2 sqrt(m n) <= m + n,
    // and a part of a complex entry is at most its modulus, which is at most
    // sqrt(2) times its largest part.
    const real_type growth = real_type(double(m + n)) * real_type(is_complex_v<value_type> ? 2.0 : 1.0);
    const real_type bound = std::numeric_limits<real_type>::max() / growth;

    // F = Q_A^H (2^-kc C) Q_B
    mat::dense2D<value_type> Cm(m, n);
    for (size_type i = 0; i < m; ++i)
        for (size_type j = 0; j < n; ++j) Cm(i, j) = C(i, j);
    const int kc = detail::sylvester_downscale_exponent(detail::sylvester_max_part(Cm), bound);
    if (kc != 0)
        for (size_type i = 0; i < m; ++i)
            for (size_type j = 0; j < n; ++j) Cm(i, j) = detail::sylvester_scale_pow2(Cm(i, j), -kc);
    mat::dense2D<value_type> W(m, n), F(m, n);
    mult<Accumulator>(transpose(QA), Cm, W);
    mult<Accumulator>(W, QB, F);

    // Y unscaled, so that X keeps its small entries. Y can overflow although
    // X does not, by up to the same factor sqrt(m n), and so can the solve's
    // own products T_A(k, j) Y(j, l) and Y(k, j) T_B(j, l). Then Y is solved
    // again for 2^-kf F, with kf large enough to keep all of them in range
    // when X is representable:
    //   |Y| <= sqrt(m n) max|X| <= max (m + n) / 2, and each sum has at most
    //   m + n products of an entry of T, at most t = max(1, max|T|), with one
    //   of Y; so 2^-kf <= 1 / (2 (m + n)^2 t) keeps each sum below max / 4.
    // An overflow in that solve means X is out of range.
    constexpr const char* overflow_message =
        "mtl::sylvester: the solution is too large to represent in the element type";
    auto solve = [&](const mat::dense2D<value_type>& rhs) {
        return sylvester_triangular<Accumulator>(TA, TB, rhs, sign);
    };
    int kf = 0;
    sylvester_result<value_type> y;
    try {
        y = solve(F);
    } catch (const std::overflow_error&) {
        using pow2 = math::pow2_scaling<real_type>;
        const real_type one(1);
        real_type t = one;
        for (const real_type& a : {detail::sylvester_max_part(TA), detail::sylvester_max_part(TB)})
            if (t < a) t = a;
        const int eg = pow2::exponent(real_type(double(m + n))) + 1;   // m + n < 2^eg
        // A complex product's part is at most sqrt(2) times the product of the
        // largest parts, hence one more factor of 2.
        kf = 2 * eg + 1 + (is_complex_v<value_type> ? 1 : 0) + (one < t ? pow2::exponent(t) + 1 : 0);
        for (size_type i = 0; i < m; ++i)
            for (size_type j = 0; j < n; ++j) F(i, j) = detail::sylvester_scale_pow2(F(i, j), -kf);
        try {
            y = solve(F);
        } catch (const std::overflow_error&) {
            throw std::overflow_error(overflow_message);
        }
    }
    mat::dense2D<value_type>& Y = y.X;
    const bool perturbed = y.perturbed;

    // X = Q_A (2^-ky Y) Q_B^H
    const int ky = detail::sylvester_downscale_exponent(detail::sylvester_max_part(Y), bound);
    if (ky != 0)
        for (size_type i = 0; i < m; ++i)
            for (size_type j = 0; j < n; ++j) Y(i, j) = detail::sylvester_scale_pow2(Y(i, j), -ky);
    mat::dense2D<value_type> X(m, n);
    mult<Accumulator>(QA, Y, W);
    mult<Accumulator>(W, transpose(QB), X);

    // Undo the scalings, then check X with the test sylvester_triangular
    // applies to Y. Undoing them only enlarges X, so an entry that overflows
    // here is out of range in the true X too.
    const int k = kc + kf + ky;
    for (size_type i = 0; i < m; ++i)
        for (size_type j = 0; j < n; ++j) {
            if (k != 0) X(i, j) = detail::sylvester_scale_pow2(X(i, j), k);
            if (!detail::sylvester_representable(X(i, j))) throw std::overflow_error(overflow_message);
        }
    return sylvester_result<value_type>{std::move(X), perturbed};
}

} // namespace detail

/// Solve A X + X B = C (sylvester_sign::plus, the default) or A X - X B = C
/// (sylvester_sign::minus) for general square A (m x m) and B (n x n), and C
/// (m x n), by the Bartels-Stewart method: A = Q_A T_A Q_A^H and
/// B = Q_B T_B Q_B^H by schur(), then T_A Y + Y T_B = Q_A^H C Q_B by
/// sylvester_triangular(), and X = Q_A Y Q_B^H. Use as
/// `auto [X, perturbed] = mtl::sylvester(A, B, C);`.
///
/// Errors, each naming its cause:
///   - std::invalid_argument when A or B is not square, when C is not m x n,
///     or when an entry of A, B or C is NaN or infinite ("mtl::sylvester: C has
///     a NaN or infinite entry"), checked here in the caller's basis;
///   - std::overflow_error when the Schur form of A or B is not representable,
///     although A and B are finite (an eigenvalue beyond the range);
///   - std::overflow_error when X itself is too large to represent: an entry
///     that is infinite, NaN, or at the type's largest value;
///   - std::runtime_error from schur() when its QR iteration does not converge.
///
/// A large finite C, or a large Y, does not cause an error when X is
/// representable (issue 991). The basis changes can grow an entry by up to
/// sqrt(m n), and a real or imaginary part of a complex entry by sqrt(2 m n);
/// so does each partial sum of the products. Where C, or Y before the
/// back-transform, has a part above max / (m + n) (max / (2 (m + n)) for a
/// complex type), it is scaled down by a power of two first, and X is scaled
/// back at the end. In a binary type that scaling rounds nothing, unless it
/// makes an entry much smaller than the largest subnormal or zero. Y is first
/// solved unscaled; only when that solve overflows, in Y or in its own
/// products of T_A or T_B with Y, is it solved again for 2^-k F, with k from
/// m + n and the largest entry of the Schur forms. Input below these bounds
/// takes none of these steps and gives the same X as before.
///
/// `Accumulator` (leading, default void) is forwarded to schur(),
/// sylvester_triangular() and the four matrix products. Real and complex
/// element types: for complex A and B the Schur forms are complex and
/// triangular, and the transforms use Q^H (#650).
template <typename Accumulator = void, FieldMatrix MA, FieldMatrix MB, FieldMatrix MC>
auto sylvester(const MA& A, const MB& B, const MC& C, sylvester_sign sign = sylvester_sign::plus) {
    using value_type = typename MC::value_type;
    using size_type  = std::size_t;
    static_assert(std::is_same_v<typename MA::value_type, value_type> &&
                  std::is_same_v<typename MB::value_type, value_type>,
                  "mtl::sylvester: A, B and C must have the same element type");
    const size_type m = A.num_rows(), n = B.num_rows();
    if (A.num_cols() != m || B.num_cols() != n)
        throw std::invalid_argument("mtl::sylvester: A and B must be square");
    if (C.num_rows() != m || C.num_cols() != n)
        throw std::invalid_argument("mtl::sylvester: C must be A.num_rows() x B.num_rows()");

    // Checked here, in the caller's basis: after the basis change a NaN would
    // be reported for F, and a finite C that the change made overflow would
    // be reported as a non-finite C (issue 991).
    auto require_finite = [](const auto& M, size_type rows, size_type cols, const char* name) {
        for (size_type i = 0; i < rows; ++i)
            for (size_type j = 0; j < cols; ++j) {
                const value_type x = M(i, j);
                if (!(x - x == value_type(0)))
                    throw std::invalid_argument(std::string("mtl::sylvester: ") + name +
                                                " has a NaN or infinite entry");
            }
    };
    require_finite(A, m, m, "A");
    require_finite(B, n, n, "B");
    require_finite(C, m, n, "C");
    if (m == 0 || n == 0)
        return sylvester_result<value_type>{mat::dense2D<value_type>(m, n), false};

    auto [QA, TA] = schur<Accumulator>(A);
    auto [QB, TB] = schur<Accumulator>(B);
    return detail::sylvester_schur_solve<Accumulator>(QA, TA, QB, TB, C, sign);
}

} // namespace mtl
