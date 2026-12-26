#pragma once
// MTL5 -- mtl::device::stream<R>, declared (#1136)
//
// The primary template, which each runtime with streams specializes:
// cuda_runtime.hpp for runtime::cuda, hip_runtime.hpp for runtime::hip. The
// operations that take a stream are in <mtl/device/stream.hpp>.

namespace mtl::device {

/// An ordered queue of device operations on runtime R (#1136). An operation
/// given a stream enqueues its work on it and returns; operations on one
/// stream run in the order they were given; wait() waits for them all.
template <typename R>
class stream;

} // namespace mtl::device
