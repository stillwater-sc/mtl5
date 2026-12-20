#pragma once
// MTL5 -- Inspect expression-template trees at compile time.
//
// MTL5's arithmetic operators return lightweight expression objects that merely
// describe a computation; the concrete type of such an expression encodes the
// whole tree. There is no runtime object to "print", so this header turns each
// node type into a readable string (via __PRETTY_FUNCTION__) and recurses over
// the tree with the operand accessors that the matrix expression nodes expose.
//
//   auto e = 3.0f * b + 4.0f * c + 5.0f * d;   // b, c, d are dense2D
//   MTL_TREE_DUMP(e, std::cout);
//
// Each line is prefixed with the edge that reached it ("root", "lhs"/"rhs" for
// a binary node's first()/second(), "operand" for unary/scaling nodes), so a
// leaf can be paired with the operator and edge just above it.
//
// When NDEBUG is defined (release builds) MTL_TREE_DUMP expands to a no-op and
// neither the expression nor the stream is evaluated.
//
// Limitations (mirroring what the expression nodes expose):
//   - Matrix element-wise nodes (mat_mat_op_expr), the lazy product
//     (mat_mat_times_expr), negation (mat_negate_expr) and scalar scaling
//     (mat_scal_op_expr / mat_rscal_op_expr) expose first()/second()/operand()
//     and are recursed into. Note mat_mat_times_expr is opt-in: mat::operator*
//     is eager, so a normal "A * B" never produces a product node.
//   - Vector expression nodes (vec_vec_op_expr, vec_scal_op_expr, vec_negate_expr)
//     expose no operand accessors, so they are printed type-only; the full type
//     still encodes the tree, just not broken out per level.
//   - Scalar operands are printed by type, not value (the nodes store them
//     privately with no getter).
//
// MTL_TREE_DUMP compiles to no-op under NDEBUG so it never affects release code.

#include <mtl/functor/scalar/divide.hpp>
#include <mtl/functor/scalar/minus.hpp>
#include <mtl/functor/scalar/plus.hpp>
#include <mtl/functor/scalar/times.hpp>
#include <mtl/mat/expr/mat_expr.hpp>
#include <mtl/traits/is_expression.hpp>
#include <mtl/vec/expr/vec_expr.hpp>

#include <cstddef>
#include <ostream>
#include <string>
#include <string_view>
#include <typeinfo>

namespace mtl::debug {

/// Drop the MTL namespace noise from a type name so the tree reads like
/// `mat_mat_op_expr<mat_scal_op_expr<double, const dense2D<double>&, times>, ...>`.
/// Longest prefixes first: `mtl::mat::expr::` before `mtl::mat::` before `mtl::`.
inline std::string compress_type(std::string s) {
    static constexpr std::string_view noise[] = {
        "mtl::mat::expr::",   "mtl::vec::expr::", "mtl::functor::scalar::",
        "mtl::mat::",         "mtl::vec::",       "mtl::",
    };
    for (const std::string_view n : noise) {
        for (std::size_t i = s.find(n); i != std::string::npos; i = s.find(n, i)) s.erase(i, n.size());
    }
    return s;
}

/// Human-readable type name for T, extracted from __PRETTY_FUNCTION__.
/// GCC:  "... [with T = <type>; std::string = ...]"
/// Clang: "... [T = <type>]"
template <typename T>
std::string type_name() {
    const std::string_view p = __PRETTY_FUNCTION__;
    std::size_t a = p.find("T = ");
    if (a == std::string_view::npos) return typeid(T).name();  // MSVC etc.
    a += 4;
    std::size_t b = p.find(';', a);
    const std::size_t c = p.find(']', a);
    if (b == std::string_view::npos || (c != std::string_view::npos && c < b)) b = c;
    if (b == std::string_view::npos) b = p.size();
    return compress_type(std::string(p.substr(a, b - a)));
}

namespace detail {

// -- Node-kind predicates (the same classification expr_alias.hpp uses) ------

template <typename T> inline constexpr bool is_mat_binary_v = false;
template <typename E1, typename E2, template <typename, typename> class SF>
inline constexpr bool is_mat_binary_v<mtl::mat::expr::mat_mat_op_expr<E1, E2, SF>> = true;

template <typename T> inline constexpr bool is_mat_product_v = false;
template <typename E1, typename E2>
inline constexpr bool is_mat_product_v<mtl::mat::expr::mat_mat_times_expr<E1, E2>> = true;

template <typename T> inline constexpr bool is_mat_negate_v = false;
template <typename E>
inline constexpr bool is_mat_negate_v<mtl::mat::expr::mat_negate_expr<E>> = true;

template <typename T> inline constexpr bool is_mat_scal_v = false;
template <typename S, typename M, template <typename, typename> class SF>
inline constexpr bool is_mat_scal_v<mtl::mat::expr::mat_scal_op_expr<S, M, SF>> = true;

template <typename T> inline constexpr bool is_mat_rscal_v = false;
template <typename M, typename S, template <typename, typename> class SF>
inline constexpr bool is_mat_rscal_v<mtl::mat::expr::mat_rscal_op_expr<M, S, SF>> = true;

// -- Operation symbol for the binary element-wise functor --------------------

template <typename T> inline constexpr const char* op_symbol_v = "op";
template <typename E1, typename E2>
inline constexpr const char* op_symbol_v<mtl::mat::expr::mat_mat_op_expr<E1, E2, mtl::functor::scalar::plus>> = "+";
template <typename E1, typename E2>
inline constexpr const char* op_symbol_v<mtl::mat::expr::mat_mat_op_expr<E1, E2, mtl::functor::scalar::minus>> = "-";
template <typename E1, typename E2>
inline constexpr const char* op_symbol_v<mtl::mat::expr::mat_mat_op_expr<E1, E2, mtl::functor::scalar::times>> = "*";
template <typename E1, typename E2>
inline constexpr const char* op_symbol_v<mtl::mat::expr::mat_mat_op_expr<E1, E2, mtl::functor::scalar::divide>> = "/";

// -- Scalar type of a scaling node -------------------------------------------

template <typename T> struct scalar_of;
template <typename S, typename M, template <typename, typename> class SF>
struct scalar_of<mtl::mat::expr::mat_scal_op_expr<S, M, SF>> { using type = S; };
template <typename M, typename S, template <typename, typename> class SF>
struct scalar_of<mtl::mat::expr::mat_rscal_op_expr<M, S, SF>> { using type = S; };

inline std::string indent(int depth) { return std::string(static_cast<std::size_t>(depth) * 4, ' '); }

template <typename T>
void dump_expr(const T& e, int depth, std::ostream& os, const char* edge = "root") {
    if constexpr (is_mat_binary_v<T>) {
        os << indent(depth) << edge << ": " << op_symbol_v<T> << "  mat_mat_op_expr  (" << type_name<T>()
           << ")\n";
        dump_expr(e.first(), depth + 1, os, "lhs");
        dump_expr(e.second(), depth + 1, os, "rhs");
    } else if constexpr (is_mat_product_v<T>) {
        os << indent(depth) << edge << ": *  mat_mat_times_expr  (" << type_name<T>() << ")\n";
        dump_expr(e.first(), depth + 1, os, "lhs");
        dump_expr(e.second(), depth + 1, os, "rhs");
    } else if constexpr (is_mat_negate_v<T>) {
        os << indent(depth) << edge << ": -  mat_negate_expr  (" << type_name<T>() << ")\n";
        dump_expr(e.operand(), depth + 1, os, "operand");
    } else if constexpr (is_mat_scal_v<T>) {
        os << indent(depth) << edge << ": *  mat_scal_op_expr  (scalar = "
           << type_name<typename scalar_of<T>::type>() << ")\n";
        dump_expr(e.operand(), depth + 1, os, "operand");
    } else if constexpr (is_mat_rscal_v<T>) {
        os << indent(depth) << edge << ": *  mat_rscal_op_expr  (scalar = "
           << type_name<typename scalar_of<T>::type>() << ")\n";
        dump_expr(e.operand(), depth + 1, os, "operand");
    } else if constexpr (mtl::traits::is_expression_v<T>) {
        // Vector expression nodes (and any future expression kind) expose no
        // operand accessors, so print the type only -- it still encodes the tree.
        os << indent(depth) << edge << ": (expression, no accessors)  " << type_name<T>() << "\n";
    } else {
        os << indent(depth) << edge << ": leaf  " << type_name<T>() << "\n";
    }
}

} // namespace detail

namespace detail {

template <typename T>
void tree_dump(const T& expr, std::ostream& os) {
    os << type_name<T>() << "\n";
    dump_expr(expr, 0, os);
}

} // namespace detail

} // namespace mtl::debug

/// Print the expression-template tree rooted at `expr` to `os`.
/// No-op when NDEBUG is defined in the calling code
#ifdef NDEBUG
#define MTL_TREE_DUMP(expr, os) ((void)0)
#else
#define MTL_TREE_DUMP(expr, os)                                                                    \
    ((os) << "MTL_TREE_DUMP(" #expr ")\n", ::mtl::debug::detail::tree_dump((expr), (os)))
#endif
