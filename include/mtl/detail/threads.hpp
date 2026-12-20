#pragma once
// MTL5 -- building where the C++ library has no threads (eaw issue 79)
//
// MTL5's kernels run their parallel regions on a pool of std::threads
// (<mtl/parallel/thread_pool.hpp>). A bare-metal or RTOS toolchain whose C++
// library is built without a thread model -- libstdc++ for arm-none-eabi, or
// for Zephyr's arm-zephyr-eabi, which an Arduino Zephyr core builds sketches
// with -- has no std::thread, std::mutex or std::condition_variable, and the
// pool fails to compile. Code on such a path goes through this header:
//
//   * MTL5_HAS_THREADS is 1 when the C++ library has threads, else 0. It is 0
//     for libstdc++ built without gthreads (no _GLIBCXX_HAS_GTHREADS), and 1
//     otherwise. Define it yourself before including MTL5 to override the
//     detection: 0 on a hosted build gives the serial pool there too.
//   * With MTL5_HAS_THREADS 0, thread_pool is a serial pool of size 1 with the
//     same interface: run() and the parallel loops run on the caller, which is
//     what a pool of one does anyway, so results are those of a one-thread run.
//     MTL5_SHARED_POOL and MTL5_POOL_SPIN need threads and are an error.
//
// With threads, behaviour is unchanged.

#include <cstddef>   // the C++ library's configuration macros (__GLIBCXX__ and the like)

#if !defined(MTL5_HAS_THREADS)
#  if defined(__GLIBCXX__) && !defined(_GLIBCXX_HAS_GTHREADS)
#    define MTL5_HAS_THREADS 0
#  else
#    define MTL5_HAS_THREADS 1
#  endif
#endif
