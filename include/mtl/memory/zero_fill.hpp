#pragma once
// MTL5 -- which element types a zero-filling device allocation may hold (#1017)
//
// AllocatingMemorySpace promises value-initialized elements. Device memory
// cannot run a host constructor, so a device runtime allocates by filling
// bytes with zero, which is T{} only for some types. Triviality does not
// decide it: a pointer to member is trivial, yet its null value is -1 under
// the Itanium ABI, and so is a struct that holds one. So the accepted types
// are a conservative list whose zero is all-zero bytes on every platform MTL5
// supports, and a program opts another type in by specializing
// mtl::zero_fill_is_value_init.
#include <complex>
#include <cstddef>
#include <type_traits>

namespace mtl {

/// Whether all-zero bytes are T{}: arithmetic types, enumerations, object and
/// function pointers, std::nullptr_t, and std::complex of a floating-point
/// type. Specialize it as std::true_type for a type of your own whose T{} is
/// zero bytes, to keep it in device memory.
template <typename T>
struct zero_fill_is_value_init
    : std::bool_constant<std::is_arithmetic_v<T> || std::is_enum_v<T> || std::is_pointer_v<T>
                         || std::is_null_pointer_v<T>> {};
template <typename T>
struct zero_fill_is_value_init<std::complex<T>> : std::is_floating_point<T> {};

} // namespace mtl

namespace mtl::detail {

template <typename T>
inline constexpr bool zero_fill_is_value_init_v = ::mtl::zero_fill_is_value_init<std::remove_cv_t<T>>::value;

} // namespace mtl::detail
