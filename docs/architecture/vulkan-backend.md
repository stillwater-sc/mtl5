# The Vulkan backend: Adreno and other GPUs

MTL5 runs dense `float` products on GPUs through Vulkan compute, with its own shaders. It was built for Qualcomm Adreno GPUs, which have no vendor BLAS, and it runs on any Vulkan 1.0 device with a compute queue. It is the fourth backend on the accelerator core, after [Metal](metal-backend.md), [CUDA](cuda-backend.md) and [HIP](hip-backend.md), and follows [the accelerator backend architecture](../design/accelerator-backend-architecture.md). Tracked in issue 1022, under the umbrella #225.

## The decision: Vulkan, not OpenCL

Issue 1022 asked for the compute API to be chosen per target device, with the devices named first.

**The target device** is an Arduino Ventuno Q board:
- **Chip:** a Qualcomm QCS8300 ("Monaco") with an **Adreno 623** GPU, 8 CPU cores and 14 GiB of memory.
- **Software:** Ubuntu 24.04 with Qualcomm's 6.8 kernel.
- **Driver:** the GPU runs on the upstream `msm` DRM driver, so its Vulkan driver is Mesa's Turnip: Mesa 25.2.8, Vulkan 1.3.

What that driver reports:

| Property | Adreno 623 (Turnip) |
|---|---|
| FP64 in shaders | no |
| FP16, int64 in shaders | yes |
| Shared memory per workgroup | 32 KiB |
| Invocations per workgroup | 2048 |
| Subgroup size | 128 |
| Largest storage buffer | 128 MiB |
| Memory | one 11.2 GiB heap, device-local and host-visible, with a coherent, cached type |

**Vulkan compute was chosen** (decided 2026-12-03):
- **Qualcomm's own OpenCL is not available.** It needs Qualcomm's `kgsl` kernel driver, which this board does not run.
- **The only OpenCL is Mesa's rusticl,** which is younger on Adreno than Turnip. With it, CLBlast would supply BLAS but no factorizations.
- **Either API needs MTL5's own kernels** for everything beyond BLAS. With Vulkan the products are MTL5's shaders too.
- **Vulkan carries to the other Adreno platforms.** It is the better-supported compute API on Windows on Snapdragon X and on newer Android drivers.

Nothing in the backend is specific to Adreno, so the option is named for the API, `MTL5_WITH_VULKAN`, and the runtime is `runtime::vulkan`.

## Enabling it

```bash
cmake -B build -DMTL5_WITH_VULKAN=ON
```

It needs the Vulkan headers and loader and `glslc`: `libvulkan-dev` and `glslc` on Debian and Ubuntu, or the LunarG Vulkan SDK.
- **The shaders:** the GLSL shaders in `src/vulkan/` are compiled to SPIR-V by `glslc` when the library is built, and embedded in it.
- **The library:** `MTL5::vulkan` is a static library, built from `src/mtl5_vulkan.cpp`. It links `Vulkan::Vulkan` and defines `MTL5_HAS_VULKAN`.
- **Without it:** code built without the option is unchanged.

```cmake
target_link_libraries(my_app PRIVATE MTL5::vulkan)
```

An installed MTL5 built with the option exports `MTL5::vulkan`, and its package configuration finds Vulkan for the consumer.

## Memory

`runtime::vulkan` names memory by a buffer and a byte offset, not a pointer, as `runtime::metal` does. The handle is `runtime::vulkan::buffer<T>`.

| Space | Vulkan allocation | Host access |
|---|---|---|
| `memory_space::device<runtime::vulkan>` | a `VkBuffer`, device-local where the device has it | none through MTL5 |
| `memory_space::shared<runtime::vulkan>` | a `VkBuffer` in host-visible, coherent memory, mapped | yes |

- **Zero-filled.** Every allocation is zero-filled, so it holds only element types whose value is all-zero bytes, as on the other backends (`include/mtl/memory/zero_fill.hpp`).
- **Shared memory costs no copies on an integrated GPU.** On the Adreno, and on any GPU that shares the CPU's memory, it is the GPU's own memory, mapped for the host. The host touches it only between calls: every MTL5 call waits for the GPU before it returns.
- **Device memory** on a discrete GPU is memory the host cannot map, reached by staging copies. On an integrated GPU it is the same memory as shared memory, which the backend maps for its own copies only.
- **No pinned memory.** Shared memory is already host memory the GPU reads in place, so pinned memory is not offered.

```cpp
#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

using shrd = mtl::memory_space::shared<mtl::runtime::vulkan>;   // or shared<> in a Vulkan build
mtl::mat::dense2D<float> A = ..., B = ...;
auto sA = mtl::copy_to<shrd>(A);
auto sB = mtl::copy_to<shrd>(B);
auto sC = mtl::copy_to<shrd>(mtl::mat::dense2D<float>(A.num_rows(), B.num_cols()));
mtl::mult(sA, sB, sC);                    // src/vulkan/sgemm.comp
float c00 = sC(0, 0);                     // read in place
```

## Operations

| Call | Operands | Runs as |
|---|---|---|
| `mult(A, B, C)` | `dense2D<float>`, all in Vulkan memory | `src/vulkan/sgemm.comp`, or `src/vulkan/sgemm_staged.comp` when neither B's columns nor A's rows are adjacent in memory (see the kernels below) |
| `mult(A, x, y)` | `dense2D<float>` and `dense_vector<float>`, all in Vulkan memory | `src/vulkan/sgemv.comp` |

- **`float` only.** The shaders compute in `float`, and most Adreno GPUs have no FP64, so `supports<double>` is false. A `double` (or custom-typed) container in shared memory takes the host routines; in device memory it does not compile. A non-default `Accumulator` (#585) never reaches the GPU either.
- **Placement follows the operands.** If every operand is in Vulkan device or shared memory, in any mix, the call runs on the GPU. A pinned operand keeps the call off the GPU. The dispatch trace counts `gemm_vulkan` and `gemv_vulkan`.
- **Orientation is free.** Each shader addresses its operands by an element offset and a row and a column stride, so every mix of row-major and column-major operands runs without a transposed copy.
- **Synchronous.** Each call submits its work and waits for it, as phase 1 of the design promises, and reports a Vulkan failure as `std::runtime_error`. One mutex serializes the backend's queue, so calls from several threads are safe but do not overlap.
- **Aliasing.** A product whose result shares memory with an operand goes through a temporary.
- **Factorizations** do not run on Vulkan yet. `lu_factor` and `cholesky_factor` on shared Vulkan memory take the host routines; on device memory they do not compile.

### The kernels

- **`sgemm`:** two shaders with one tile. A workgroup of 16 × 8 = 128 invocations, the most Vulkan guarantees on every device, computes a 64 × 128 tile of `C`. Each invocation keeps an 8 × 8 block of `C` in registers, so each step of the inner index loads 8 elements of `A` and 8 of `B` for 64 multiply-adds. Each element sums its products in the order of the inner index.
  - **`sgemm.comp`** reads `A` and `B` straight from their buffers, with no shared memory. It is the fast one when `B`'s columns are adjacent in memory: the 16 invocations of a row then read 16 adjacent elements of `B`.
  - **`sgemm_staged.comp`** stages 8 steps of `B` at a time in shared memory, loaded along whichever of its dimensions is adjacent. It runs only when `B`'s columns are not adjacent and `A`'s rows are not either.
  - **The choice:** a product whose `B` has adjacent columns runs `sgemm.comp`. One whose `A` has adjacent rows instead is computed as `Cᵀ = Bᵀ Aᵀ`, which has that form, and the shader writes `C` through its transposed strides. The rest run `sgemm_staged.comp`. `mtl5_vulkan_sgemm_staged_submissions` counts those, for tests.
- **`sgemv`:** one workgroup of 64 invocations computes one element of `y`. Each invocation sums a strided share of the row, and the partial sums are added as a tree.
- **Speed of `sgemm`,** on the Adreno 623 (issue 1022, second part). The first shader, with a 16 × 16 tile and two elements of `C` per invocation, ran at about 17 GFLOP/s. A standalone harness timed variants at n = 1024 with all operands row-major:

  | variant | GFLOP/s |
  |---|---:|
  | the first shader | 18.5 |
  | shared-memory tiles, 8 × 4 per invocation | 40 |
  | no shared memory, 8 × 4 per invocation | 54 |
  | no shared memory, 8 × 8 per invocation (`sgemm.comp`) | 69 |
  | the same, 8 × 16 per invocation | 4, presumably register spills |
  | `vec4` loads along the contiguous dimensions | 52 |

  - **Orientation.** Reading `B` directly is fast only when its columns are adjacent: with `B` column-major it fell to 17 GFLOP/s. Staging `B` in shared memory (`sgemm_staged.comp`) runs 44 to 51 GFLOP/s in every orientation, which is why it covers the case the transposed form cannot.
  - **The GPU's peak.** A shader of independent multiply-adds runs at about 300 GFLOP/s, so `sgemm.comp` reaches about a quarter of it.
  - **Through `mult`,** `mtl5_bench`'s `accel` area on device memory: 64 GFLOP/s at n = 1024 and 66 at 2048, against 17.6 and 17.4 before. The board's four Cortex-A78C cores reach 120 and 123 at those sizes with OpenBLAS (the backends page's host row), so the CPU is still the faster one for `sgemm`.
- **`sgemv`** is a first version, written for correctness and every orientation.

### Limits

- **Buffer size.** Each operand's whole buffer is bound, so a buffer larger than the device's `maxStorageBufferRange` cannot be used: 128 MiB on the Adreno 623, a 5792 × 5792 `float` matrix. Such a call throws `std::runtime_error`.
- **32-bit indices.** Sizes and offsets are passed to the shaders as 32-bit integers, which that limit already bounds.
- **Long GPU jobs.** A GPU driver resets a job that runs too long: on the Adreno 623 under the `msm` driver, one dispatch of about a second loses the device (n = 1792 `sgemm` took 0.91 s and passed, n = 2048 at 1.4 s did not). So `sgemm` splits a product into submissions that aim at 4 GFLOP each, about 70 ms there when the tiles fill the GPU, and 0.15 to 0.25 s for a single tile. The smallest submission, one row of tiles and one step of k, can exceed that: for a product more than about 31 million columns wide, which the buffer limit below allows only for k = 1 (128 MiB holds 33.5 million floats). The device must still accept that many workgroups (`maxComputeWorkGroupCount`); a product that needs more is refused with `std::runtime_error`.
  - **The work is counted as the shader does it.** Every invocation of a 64 × 128 tile runs all its steps of the inner index, even past the edge of `C`, so a row of tiles costs 2 · 64 · (w rounded up to 128) FLOPs per step, where w is the width of the product the shader writes: C's columns, or C's rows when it writes Cᵀ (a column-major C, or the transposed form above). A 1 × k times k × 1 product is one workgroup running k steps, about 0.6 µs each on the Adreno: k = 2²² (4,194,304) would be one job of about 2.5 s.
  - **Blocks of rows** in whole tiles, as many as fit the budget, shared out evenly so the last block is not a sliver.
  - **Parts of the inner index** when one row of tiles is already over the budget: k is split into the fewest equal parts that fit. Each part after the first runs the shader built with `ACCUMULATE`, which starts each sum from the value in `C`, so the products are added in the same order and the result has the same bits as from one submission. The common case keeps its `writeonly` `C`, which was about 5% faster.
  - `mtl5_vulkan_set_dispatch_budget` changes the budget and `mtl5_vulkan_sgemm_submissions` counts the submissions, for tests.
- **Allocations.** Each container is one Vulkan memory allocation. The device caps how many may be live (`maxMemoryAllocationCount`), and the backend keeps the last one for its staging transfers. When a heap runs out, the next compatible memory type is tried. Running out raises `std::bad_alloc`; a backend that cannot run raises `std::runtime_error` with Vulkan's message.
- **Alignment.** The host addresses shared memory through `vkMapMemory`, whose pointer Vulkan aligns to at least 64 bytes, so shared memory holds types aligned to 64 bytes or less. Device memory has no such limit.

### When the GPU fails

- **Memory that runs out** raises `std::bad_alloc`: Vulkan's out-of-memory results, the allocation count, or a heap too small. The backend keeps working.
- **Any other failed Vulkan call** raises `std::runtime_error` from the MTL5 call that made it, with Vulkan's message. The backend keeps working, unless the device was lost.
- **A lost device** disables the backend: later calls raise `std::runtime_error`, and so does host access to shared memory, whose contents Vulkan no longer guarantees. Pointers taken before the loss must not be used. Containers can still be destroyed, since Vulkan treats a lost device's resources as no longer in use.
- **Waiting for submitted work.** Every call is synchronous: when it returns, the GPU no longer touches its buffers. If waiting for the work fails, other than by losing the device, the wait is retried, and then the whole device is waited for. If either wait succeeds, the call returns normally. If neither does, the process aborts with a message rather than hand the caller shared memory the GPU might still write; this is the one failure a caller cannot catch.
- **A borrowed result.** A result in a memory space that does not allocate (caller-owned buffers) works as any other: when it overlaps an operand, the product goes through a temporary in Vulkan device memory and is copied back.

## Choosing the device

The backend uses one Vulkan device for the whole process.
- **By default** it takes the first discrete GPU, else the first integrated GPU, else the first other GPU, and only then a CPU implementation such as Mesa's lavapipe.
- **`MTL5_VULKAN_DEVICE=<i>`** names the device by its index in `vkEnumeratePhysicalDevices` order. `vulkaninfo --summary` lists them.
- **`runtime::vulkan::device_name()`** says which device was chosen. `runtime::vulkan::init_error()` says why none could be used.

## Testing

`tests/unit/vulkan/` checks MTL5's host routines against the GPU's results for:
- **Allocations and copies,** including unaligned byte copies and copies through staging buffers.
- **Every orientation of `mult`,** at sizes across the shader's tile edges, and operands at offsets inside a larger buffer.
- **The edge cases:** empty dimensions and aliasing.
- **The paths that stay off the GPU:** the host path for `double`, and pinned operands.

A test skips itself on a machine without a Vulkan device, and fails instead when `MTL5_REQUIRE_VULKAN` is set.

- **Failures injected.** `mtl5_vulkan_inject_fault` makes the next memory allocation run out, or the next fence reset fail with `VK_ERROR_UNKNOWN`. The tests check that running out raises `std::bad_alloc`, that any other failure raises `std::runtime_error`, and that the backend keeps working after either.
- **Device memory without the mapping.** Device memory is mapped for copies where the device allows it, which on the Adreno and on lavapipe is always. The tests turn that off with `mtl5_vulkan_set_device_mapping(0)`, so the staging-buffer and transfer-command paths a discrete GPU takes run too.
- **In CI:** GitHub's hosted runners have no GPU, but Mesa's lavapipe implements Vulkan on the CPU. CI's `Linux x64 Vulkan (lavapipe)` lane builds the library and the tests and runs them there on every PR, with `MTL5_REQUIRE_VULKAN` set.
- **On the board:** lavapipe is not the Adreno. Timing, and how a real driver behaves, are checked on the board.

### The procedure on the Adreno board

The board needs the build tools and Vulkan's development packages:

```bash
sudo apt install cmake ninja-build glslc libvulkan-dev vulkan-tools
vulkaninfo --summary          # should list "Adreno623" (Mesa Turnip), and llvmpipe
```

Then build and run the tests with gcc and with clang. Ubuntu 24.04's clang has no `clang-scan-deps`, which CMake's Ninja generator wants for C++20 targets. MTL5 uses no modules, so turn the scan off:

```bash
cmake -S . -B build-gcc -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ \
      -DMTL5_WITH_VULKAN=ON -DMTL5_BUILD_EXAMPLES=OFF
cmake --build build-gcc -j4 --target vulkan_test_vulkan
MTL5_REQUIRE_VULKAN=1 ctest --test-dir build-gcc -R '^vulkan_' --output-on-failure

cmake -S . -B build-clang -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ \
      -DCMAKE_CXX_SCAN_FOR_MODULES=OFF -DMTL5_WITH_VULKAN=ON -DMTL5_BUILD_EXAMPLES=OFF
cmake --build build-clang -j4 --target vulkan_test_vulkan
MTL5_REQUIRE_VULKAN=1 ctest --test-dir build-clang -R '^vulkan_' --output-on-failure

# The same tests on the board's lavapipe, as CI runs them. Replace 1 with
# lavapipe's index from `vulkaninfo --summary` (GPU1, "llvmpipe", on the board):
MTL5_VULKAN_DEVICE=1 MTL5_REQUIRE_VULKAN=1 build-gcc/tests/unit/vulkan_test_vulkan
```

On 2026-12-03 all 19 test cases (226 assertions) passed on the Adreno 623 and on the board's lavapipe, with gcc 13.3 and clang 18.

## Not done yet

- **Faster shaders:** register blocking, wider tiles, and `sgemv` tuned for each orientation.
- **A board session on the backends page:** `platform.sh --variants vulkan` runs the device benchmarks; the Arduino board's session follows once this code is on `main`.
- **Factorizations** (LU and Cholesky) as MTL5's own shaders, and whether custom number types should reach the GPU, which overlaps with domain flow on the KPU (#251).
- **The other Adreno targets:** Windows on Snapdragon X and Android are untested.
- **macOS through MoltenVK:** the backend enables Vulkan's portability extensions when the loader and device offer them, so MoltenVK's devices are listed and usable, but it has not been run there. Apple GPUs have [the Metal backend](metal-backend.md).
- **Streams** (`stream<runtime::vulkan>`), so calls can overlap.
