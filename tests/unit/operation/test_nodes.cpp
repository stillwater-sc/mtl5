// The inference nodes of issue 1226 on the host, in float against the
// host's own run in double: the shared cases in
// tests/unit/device/node_cases.hpp, which every device backend runs too.
#include <catch2/catch_test_macros.hpp>

#include <mtl/mtl.hpp>

namespace node_backend {
using space = mtl::memory_space::host;
inline void require_device() {}
} // namespace node_backend

#define NODE_TAG "[host]"
#include "../device/node_cases.hpp"
