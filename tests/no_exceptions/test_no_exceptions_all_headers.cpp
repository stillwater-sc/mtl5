// MTL5 -- all of MTL5 can be included without exceptions and RTTI (issue 1114)
//
// Compile-only. A raw throw (or try) in a non-template function anywhere in
// the library fails this build; with exceptions disabled, every error path
// must go through mtl::detail::throw_or_abort. Built with GCC, the compiler
// of the bare-metal and Zephyr toolchains, and with Clang 21 or later. Older
// Clang also rejects a throw in a template whose expression does not depend
// on its parameters, when it parses the template, and hundreds of MTL5's
// templates throw that way, so tests/CMakeLists.txt does not build this file
// with Clang before 21. Nor with the sparse direct solver bindings enabled
// (UMFPACK, SuperLU, KLU, CHOLMOD, SPQR): they wrap host libraries that no
// firmware links, and throw on those libraries' errors.
#include <mtl/mtl.hpp>

#if MTL5_HAS_EXCEPTIONS
#  error "this test must be built with exceptions disabled"
#endif

int main() { return 0; }
