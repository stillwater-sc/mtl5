# Building for microcontrollers

MTL5 builds for microcontrollers whose toolchain has no exceptions, no RTTI and no threads, such as a Cortex-M on Zephyr or bare metal. It has been run on the Arduino Ventuno Q's STM32H5F5 (a Cortex-M33 at 240 MHz) through Arduino's Zephyr core (issue 1114, branes-ai/embodied-ai-workloads#79).

## What MTL5 detects

Two macros describe the target. Each is detected, and you can define either one yourself before including MTL5 to override it.

| Macro | 1 when | 0 when | Without it |
|---|---|---|---|
| `MTL5_HAS_EXCEPTIONS` (`mtl/detail/exceptions.hpp`) | the compiler has exceptions enabled | `-fno-exceptions` | A contract violation that would throw calls `std::abort()` (#652). |
| `MTL5_HAS_THREADS` (`mtl/detail/threads.hpp`) | the C++ library has a thread model | libstdc++ built without gthreads (`arm-none-eabi`, `arm-zephyr-eabi`) | `thread_pool` is a serial pool of size 1, with the same interface. |

**The serial pool.** Every parallel region runs on the caller, in order, as a pool of one runs it on a hosted build. So a kernel's result is its one-thread result. `configure()` and `MTL5_NUM_THREADS` cannot change the size. `MTL5_SHARED_POOL` and `MTL5_POOL_SPIN` need threads, and defining either with `MTL5_HAS_THREADS` 0 is a compile error.

## What is covered

Two tests are built with `-fno-exceptions -fno-rtti -Werror`, each with the default pool and with `MTL5_HAS_THREADS=0`.

- **`test_firmware_kernels`** runs these kernels in float and double, with GCC and Clang: `mult` (matrix and matrix-vector, also with `trans`), `cholesky_factor` and `cholesky_solve`, `lu_factor` and `lu_solve`, `inv`, `copy`, `dot` and `two_norm`.
- **`test_no_exceptions_all_headers`** includes all of `<mtl/mtl.hpp>`, with GCC and with Clang 21 or later. No non-template function in the library throws on such a build. The sparse direct solvers' bindings (UMFPACK, SuperLU, KLU, CHOLMOD, SPQR) are left out: they wrap host libraries that no firmware links.

**Clang before 21 can include only the kernels' headers.** It rejects a `throw` in any template whose expression does not depend on the template's parameters, when it parses the template, and hundreds of MTL5's templates throw that way. GCC, the compiler of the bare-metal and Zephyr toolchains, and newer Clang reject a `throw` only in a template that is instantiated.

**Other templates may still throw.** GCC reports only the first such error in a file. Compile with Clang 21 to list every one, and route each through `mtl::detail::throw_or_abort`, as these kernels do.

## Arduino's Zephyr core

The Arduino Q boards' core, `arduino:zephyr`, builds sketches with GCC 14.3 from the Zephyr SDK. Its flags are `-std=gnu++17 -fno-exceptions -fno-rtti`, and it uses Zephyr's minimal C++ library. To build MTL5 in a sketch:

- **Use C++20,** placing it after the core's `-std` so it wins:

  ```bash
  arduino-cli compile -b arduino:zephyr:ventunoq:link_mode=static \
      --build-property "compiler.cpp.extra_flags=-std=gnu++20 -I<mtl5>/include -I<build>/include" .
  ```

  `<build>/include` holds `mtl/version.hpp`, which CMake generates, and `<mtl/mtl.hpp>` includes it. The narrower headers (`mtl/mat/dense2D.hpp`, `mtl/operation/mult.hpp`, ...) do not need it.
- **Keep MTL5 out of the files that include `Arduino.h`.** `Arduino.h` defines a function-like macro `F(x)` (flash strings), and MTL5 uses `F` as a name. Put the numerical code in its own `.cpp` file, or `#undef F` after `Arduino.h`.
- **Mind the memory.** On the Ventuno Q a sketch gets 256 KB of RAM for its globals and allocations; the loader keeps the rest of the 1.5 MB. Three `n × n` float matrices fit up to about n = 128. Fixed-size, on-stack containers (`tag::on_stack`) need no allocation at all.
- **Print through the router bridge.** On the Q boards `Serial` is the link to Linux. Print with `Arduino_RouterBridge`'s `Monitor` instead, and read it on the Linux side at `127.0.0.1:7500`.
