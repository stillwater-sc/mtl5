#pragma once
// MTL5 -- which element types a zero-filling device allocation may hold (#1017)
//
// AllocatingMemorySpace promises value-initialized elements. Device memory
// cannot run a host constructor, so a device runtime allocates by filling
// bytes with zero, which is T{} only for some types: a trivially
// default-constructible T, whose value-initialization is zero-initialization,
// and std::complex, whose zero is all-zero bytes. A type with a default member
// initializer (struct S { int v = 7; }) is not one of them, and a device
// runtime's allocation does not accept it.
#include <complex>
#include <type_traits>

namespace mtl::detail {

/// std::complex of a floating-point type, whose zero is all-zero bytes.
template <typename T>
struct is_float_complex : std::false_type {};
template <typename T>
struct is_float_complex<std::complex<T>> : std::is_floating_point<T> {};

template <typename T>
inline constexpr bool zero_fill_is_value_init_v =
    (std::is_trivially_default_constructible_v<T> && std::is_trivially_destructible_v<T>)
    || is_float_complex<T>::value;

} // namespace mtl::detail
