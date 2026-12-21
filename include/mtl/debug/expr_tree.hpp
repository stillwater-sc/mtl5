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
// The tree is drawn with ASCII connectors (`|-`, `` `- `` and `|`), e.g.
//
//   -  mat_mat_op_expr
//   |- +  mat_mat_op_expr
//   |  |- *  mat_scal_op_expr
//   |  |  `- leaf  dense2D<double>
//   |  `- leaf  dense2D<double>
//   `- leaf  dense2D<double>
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
//   - Scalar operands are not printed: the nodes store them privately with no
//     getter, and internal nodes show only their kind.
//
// MTL_TREE_DUMP compiles to nothing under NDEBUG so it never affects release code.
#include <cctype>
#include <cstddef>
#include <ostream>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeinfo>
#include <utility>

#include <mtl/functor/scalar/divide.hpp>
#include <mtl/functor/scalar/minus.hpp>
#include <mtl/functor/scalar/plus.hpp>
#include <mtl/functor/scalar/times.hpp>
#include <mtl/mat/expr/mat_expr.hpp>
#include <mtl/traits/is_expression.hpp>
#include <mtl/vec/expr/vec_expr.hpp>

namespace mtl::debug {

/// Remove every `name<...>` template argument (and its separating comma) from
/// `s`, matching nested angle brackets. Used to drop verbose implementation
/// details such as `parameters<tag::row_major, ..., memory_space::host>`.
inline std::string elide_template_arg(std::string s, std::string_view name) {
    const std::string needle = std::string(name) + "<";
    for (std::size_t i = s.find(needle); i != std::string::npos; i = s.find(needle, i)) {
        const bool boundary =
            i == 0 || !(std::isalnum(static_cast<unsigned char>(s[i - 1])) || s[i - 1] == '_');
        if (!boundary) {
            i += needle.size();
            continue;
        }
        std::size_t depth = 0;
        std::size_t j = i + name.size();
        for (; j < s.size(); ++j) {
            if (s[j] == '<') ++depth;
            else if (s[j] == '>' && --depth == 0) { ++j; break; }
        }
        std::size_t start = i;
        while (start > 0 && s[start - 1] == ' ') --start;
        const bool has_comma = start > 0 && s[start - 1] == ',';
        if (has_comma) --start;
        std::size_t end = j;
        if (has_comma) {
            if (end < s.size() && s[end] == ' ') ++end;  // "...> >" -> "...>"
        } else if (end < s.size() && s[end] == ',') {
            ++end;
            if (end < s.size() && s[end] == ' ') ++end;
        }
        s.erase(start, end - start);
        i = start;
    }
    return s;
}

namespace detail {

/// True when position `i` in `s` starts a fresh type token, i.e. it is not the
/// tail of a longer identifier (`my_mtl::`) or of a nested namespace
/// (`foo::mtl::`). Used before erasing namespace prefixes or keywords.
inline bool type_token_boundary(const std::string& s, std::size_t i) {
    if (i == 0) return true;
    const char c = s[i - 1];
    return !(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == ':');
}

/// MSVC spells type names with elaborated-type keywords: "struct mtl::mat::dense2D".
inline void strip_msvc_type_keywords(std::string& s) {
    for (const std::string_view kw : {"class ", "struct ", "union ", "enum "}) {
        for (std::size_t i = s.find(kw); i != std::string::npos; i = s.find(kw, i)) {
            if (type_token_boundary(s, i)) s.erase(i, kw.size());
            else i += kw.size();
        }
    }
}

/// Extract T from an MSVC __FUNCSIG__ of the form
///   "... mtl::debug::type_name<struct foo::bar<float> >(void)"
inline std::string msvc_type_name(const char* signature) {
    const std::string s = signature;
    const std::string marker = "type_name<";
    std::size_t a = s.find(marker);
    if (a == std::string::npos) return {};
    a += marker.size();
    std::size_t depth = 1;
    std::size_t b = a;
    for (; b < s.size(); ++b) {
        if (s[b] == '<') ++depth;
        else if (s[b] == '>' && --depth == 0) break;
    }
    std::string t = s.substr(a, b - a);
    strip_msvc_type_keywords(t);
    return t;
}

} // namespace detail

/// Drop the MTL namespace noise from a type name so the tree reads like
/// `mat_mat_op_expr<mat_scal_op_expr<double, const dense2D<double>&, times>, ...>`.
/// Longest prefixes first: `mtl::mat::expr::` before `mtl::mat::` before `mtl::`.
inline std::string compress_type(std::string s) {
    static constexpr std::string_view noise[] = {
        "mtl::mat::expr::",   "mtl::vec::expr::", "mtl::functor::scalar::",
        "mtl::mat::",         "mtl::vec::",       "mtl::",
    };
    for (const std::string_view n : noise) {
        for (std::size_t i = s.find(n); i != std::string::npos; i = s.find(n, i)) {
            if (!detail::type_token_boundary(s, i)) { i += n.size(); continue; }
            s.erase(i, n.size());
        }
    }
    return elide_template_arg(std::move(s), "parameters");
}

/// Last-resort type name, used only if the compiler signature cannot be parsed.
template <typename T>
std::string type_name_fallback() {
#if defined(__cpp_rtti) || defined(_CPPRTTI)
    return typeid(T).name();
#else
    return "<type>";
#endif
}

/// Human-readable type name for T, extracted from the compiler's function
/// signature.
/// GCC:   "... [with T = <type>; std::string = ...]"
/// Clang: "... [T = <type>]"
/// MSVC:  "... mtl::debug::type_name<struct foo::bar<float> >(void)"
template <typename T>
std::string type_name() {
#if defined(_MSC_VER)
    std::string t = detail::msvc_type_name(__FUNCSIG__);
    if (!t.empty()) return compress_type(std::move(t));
    return type_name_fallback<T>();
#else
    const std::string_view p = __PRETTY_FUNCTION__;
    std::size_t a = p.find("T = ");
    if (a == std::string_view::npos) return type_name_fallback<T>();
    a += 4;
    // Walk to the end of T, tracking template/paren/array nesting so that a
    // type containing ';', ']' or '>' is not truncated.
    std::size_t b = a;
    int depth = 0;
    for (; b < p.size(); ++b) {
        const char c = p[b];
        if (c == '<' || c == '(' || c == '[') {
            ++depth;
        } else if (c == '>' || c == ')') {
            if (depth > 0) --depth;
        } else if (c == ']') {
            if (depth == 0) break;  // closing bracket of "[with ...]" / "[T = ...]"
            --depth;
        } else if (c == ';' && depth == 0) {
            break;  // GCC's "[with T = ...; std::string = ...]"
        }
    }
    return compress_type(std::string(p.substr(a, b - a)));
#endif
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

// -- Operation symbol -------------------------------------------------------

/// Readable name of a scalar functor template. SF is a template, not a type,
/// so it is instantiated with the node's actual operand types just to obtain a
/// printable name ("plus", "foo::my_functor", ...). Known functors map to
/// their operator.
template <template <typename, typename> class SF, typename A, typename B>
struct functor_symbol {
    static std::string get() {
        std::string n = type_name<SF<A, B>>();
        if (const auto lt = n.find('<'); lt != std::string::npos) n.erase(lt);
        return n.empty() ? std::string("op") : n;
    }
};

template <typename A, typename B>
struct functor_symbol<mtl::functor::scalar::plus, A, B> {
    static std::string get() { return "+"; }
};
template <typename A, typename B>
struct functor_symbol<mtl::functor::scalar::minus, A, B> {
    static std::string get() { return "-"; }
};
template <typename A, typename B>
struct functor_symbol<mtl::functor::scalar::times, A, B> {
    static std::string get() { return "*"; }
};
template <typename A, typename B>
struct functor_symbol<mtl::functor::scalar::divide, A, B> {
    static std::string get() { return "/"; }
};

template <typename T>
struct op_symbol_traits {
    static std::string get() { return "op"; }
};

template <typename E1, typename E2, template <typename, typename> class SF>
struct op_symbol_traits<mtl::mat::expr::mat_mat_op_expr<E1, E2, SF>> {
    static std::string get() {
        return functor_symbol<SF,
                              typename std::remove_cvref_t<E1>::value_type,
                              typename std::remove_cvref_t<E2>::value_type>::get();
    }
};

template <typename S, typename M, template <typename, typename> class SF>
struct op_symbol_traits<mtl::mat::expr::mat_scal_op_expr<S, M, SF>> {
    static std::string get() {
        return functor_symbol<SF, S, typename std::remove_cvref_t<M>::value_type>::get();
    }
};

template <typename M, typename S, template <typename, typename> class SF>
struct op_symbol_traits<mtl::mat::expr::mat_rscal_op_expr<M, S, SF>> {
    static std::string get() {
        return functor_symbol<SF, typename std::remove_cvref_t<M>::value_type, S>::get();
    }
};

template <typename T>
std::string op_symbol() { return op_symbol_traits<T>::get(); }

template <typename T>
void dump_expr(const T& e, std::ostream& os, const std::string& prefix, bool last, bool root = false) {
    const std::string branch = root ? std::string{} : prefix + (last ? "`- " : "|- ");
    const std::string child_prefix = root ? std::string{} : prefix + (last ? "   " : "|  ");
    if constexpr (is_mat_binary_v<T>) {
        os << branch << op_symbol<T>() << "  mat_mat_op_expr\n";
        dump_expr(e.first(), os, child_prefix, false);
        dump_expr(e.second(), os, child_prefix, true);
    } else if constexpr (is_mat_product_v<T>) {
        os << branch << "*  mat_mat_times_expr\n";
        dump_expr(e.first(), os, child_prefix, false);
        dump_expr(e.second(), os, child_prefix, true);
    } else if constexpr (is_mat_negate_v<T>) {
        os << branch << "-  mat_negate_expr\n";
        dump_expr(e.operand(), os, child_prefix, true);
    } else if constexpr (is_mat_scal_v<T>) {
        os << branch << op_symbol<T>() << "  mat_scal_op_expr\n";
        dump_expr(e.operand(), os, child_prefix, true);
    } else if constexpr (is_mat_rscal_v<T>) {
        os << branch << op_symbol<T>() << "  mat_rscal_op_expr\n";
        dump_expr(e.operand(), os, child_prefix, true);
    } else if constexpr (mtl::traits::is_expression_v<T>) {
        // Vector expression nodes (and any future expression kind) expose no
        // operand accessors, so print the type only -- it still encodes the tree.
        os << branch << "(expression, no accessors)  " << type_name<T>() << "\n";
    } else {
        os << branch << "leaf  " << type_name<T>() << "\n";
    }
}

} // namespace detail

namespace detail {

template <typename T>
void tree_dump(const T& expr, std::ostream& os) {
    os << type_name<T>() << "\n";
    dump_expr(expr, os, "", true, true);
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
