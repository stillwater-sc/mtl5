# The HIP backend: AMD GPUs

MTL5 runs dense `float` and `double` products, LU and Cholesky factorizations, and their solves on AMD GPUs through ROCm: HIP, rocBLAS and rocSOLVER. It is the third backend on the accelerator core, after [Metal](metal-backend.md) and [CUDA](cuda-backend.md), mirrors the CUDA backend operation for operation, and follows [the accelerator backend architecture](../design/accelerator-backend-architecture.md). Tracked in issue 1019, under the umbrella #225.

## Enabling it

```bash
cmake -B build -DMTL5_WITH_HIP=ON -DCMAKE_PREFIX_PATH=/opt/rocm
```

The backend is header-only C++ over the C APIs of the HIP runtime, rocBLAS, rocSOLVER and hipRTC, so the host compiler (gcc or clang) builds it: hipcc is not involved. `MTL5::hip` is an interface target that links ROCm's `hip::host` (which defines `__HIP_PLATFORM_AMD__`), `roc::rocblas`, `roc::rocsolver` and `hiprtc::hiprtc`, and defines `MTL5_HAS_HIP`. MTL5's own kernels (the row reductions, #1123) are the CUDA backend's source (`device_kernel_source.hpp`), compiled by hipRTC at their first use, once per process and architecture (the device's `gcnArchName`), and loaded as a module (`hip_rtc.hpp`); see the CUDA backend for the decision. hipRTC ships in `hip-dev` and `hip-runtime-amd`. Code built without it is unchanged. ROCm's `hip` package configuration looks for `hipcc` and the device libraries (`AMDDeviceLibs`), though the build never runs them. A full ROCm installation has both; a minimal one needs `hip-dev`, `rocblas-dev`, `rocsolver-dev` and `rocm-device-libs`.

```cmake
target_link_libraries(my_app PRIVATE MTL5::hip)
```

An installed MTL5 built with the option exports `MTL5::hip`, and its package configuration finds `hip`, `rocblas`, `rocsolver` and `hiprtc` for the consumer.

## Memory

`runtime::hip` names memory by pointers. HIP's unified virtual addressing makes every pointer unique across the host and the devices, so one `hipMemcpy` copies in any direction.

| Space | HIP allocation | Host access |
|---|---|---|
| `memory_space::device<runtime::hip>` | `hipMalloc` | none: only the GPU touches it |
| `memory_space::shared<runtime::hip>` | `hipMallocManaged` | yes |
| `memory_space::pinned<runtime::hip>` | `hipHostMalloc` | yes: page-locked host memory |

Every kind allocates zero-filled memory. Since device memory cannot run a constructor, it holds only element types whose value is all-zero bytes: arithmetic types, enumerations, pointers and floating-point `std::complex`. A program opts another such type in by specializing `mtl::zero_fill_is_value_init` (`include/mtl/memory/zero_fill.hpp`). Shared memory is the natural space on an APU such as the Radeon 780M in the Ryzen 8845HS and 8945HS, whose GPU shares the CPU's physical memory; on a discrete card the driver migrates its pages. Where `runtime::hip::concurrent_managed_access()` is false, the host must not touch shared memory while a kernel may be running. MTL5's calls wait for the device before they return, but GPU work started by another thread is not covered. Pinned memory is host memory that copies quickly; operations on it run on the host.

```cpp
#include <mtl/mtl.hpp>
#include <mtl/interface/hip.hpp>

using dev = mtl::memory_space::device<mtl::runtime::hip>;   // or device<> in a HIP build
mtl::mat::dense2D<double> A = ..., B = ...;
auto dA = mtl::copy_to<dev>(A);
auto dB = mtl::copy_to<dev>(B);
auto dC = mtl::copy_to<dev>(mtl::mat::dense2D<double>(A.num_rows(), B.num_cols()));
mtl::mult(dA, dB, dC);                    // rocblas_dgemm
std::vector<std::size_t> pivot;
mtl::lu_factor(dA, pivot);                // rocsolver_dgetrf
auto C = mtl::to_host(dC);
```

## Operations

| Call | Operands | Runs as |
|---|---|---|
| `mult(A, B, C)` | `dense2D`, all in HIP memory | `rocblas_<t>gemm` |
| `mult(A, x, y)` | `dense2D` and `dense_vector`, all in HIP memory | `rocblas_<t>gemv` |
| `lu_factor(A, pivot)` | `dense2D` in HIP memory | `rocsolver_<t>getrf` |
| `lu_solve(LU, pivot, x, b)` | the factor and `dense_vector`s, all in HIP memory | `rocsolver_<t>getrs` |
| `cholesky_factor(A)` | `dense2D` in HIP memory | `rocsolver_<t>potrf` |
| `cholesky_solve(L, x, b)` | the factor and `dense_vector`s, all in HIP memory | `rocsolver_<t>potrs` |
| `row_max(A, r)`, `row_sum(A, r)`, `row_sum_squares(A, r)` | `dense2D` and `dense_vector`, all in HIP memory | MTL5's kernel, through hipRTC: one block of 128 threads per row. A matrix of fewer than 64 rows longer than 16 * 1024 runs the `_split` kernel instead: a block of threads per block of 16 * 1024, each stage its own launch (#1174) |
| `row_softmax(X, Y)`, `row_softmax(X, Y, causal{offset})` | two `dense2D`, all in HIP memory; `Y` may be `X` | MTL5's kernel, through hipRTC: one block of 128 threads per row, in three passes (#1120). A matrix of fewer than 64 rows longer than 16 * 1024 runs the `_split` kernel instead: a block of threads per block of 16 * 1024, each stage its own launch (#1174), with each row's maximum and sum combined from its blocks' |
| `row_layer_norm(X, gamma, beta, Y, eps)`, `row_rms_norm(X, gamma, Y, eps)` | two `dense2D` and two `dense_vector`, all in HIP memory; `Y` may be `X` | MTL5's kernel, through hipRTC: one block of 128 threads per row (#1121). A matrix of fewer than 64 rows longer than 16 * 1024 runs the `_split` kernel instead: a block of threads per block of 16 * 1024, each stage its own launch (#1174), the overflow and underflow rescan included |
| `epilogue(C, b, act[, R[, residual_op::mul]])`, `bias_add(C, b)`, `gelu(C[, form])`, `silu(C)`, `residual_add(C, R)`, `residual_mul(C, R)`, `glu(C, act, R)`, `attention_temperature(X, pos0, scale, floor_len)` | `dense2D` `C` and `R` and a `dense_vector` `b`, all in HIP memory | MTL5's kernel, through hipRTC: one pass over `C` (#1122); the residual added or multiplied, and a per-row attention temperature applied last (#1137) |
| `mult_strided_batched(alpha, A, B, beta, C, batch[, op_a, op_b])`, `mult_batched(alpha, A, B, beta, C[, op_a, op_b])` | three `dense2D` (or ranges of them) of one value type in HIP memory | `rocblas_?gemm_strided_batched` and `rocblas_?gemm_batched`: every product in one call (#1119) |
| `mult(W, x, y)` for a block-quantized `block_matrix` `W` (mxint8, mxfp4, q8_0, q4_0, q5_0, q4_k, q6_k, f16 or bf16) | `W` and two `dense_vector<float>`, all in HIP memory | `mtl5_block_gemv`, compiled by hipRTC: decodes each weight inside the kernel, one workgroup a row, 32 weights at a time (#1124) |
| `mult(W, X, Y)` for a block-quantized `block_matrix` `W` (mxint8, mxfp4, q8_0, q4_0, q5_0, q4_k, q6_k, f16 or bf16) | `W` and two `dense2D<float>` of either orientation, all in HIP memory | `mtl5_block_gemm`, compiled by hipRTC: a 32 x 32 tile of `Y` per workgroup, its weights decoded into shared memory 32 steps of k at a time (#1124) |
| `gather_rows(W, tokens, Y)` for a block-quantized `block_matrix` `W` (mxint8, mxfp4, q8_0, q4_0, q5_0, q4_k, q6_k, f16 or bf16): an embedding lookup | `W` and a `dense2D<float>` `Y` of either orientation, all in HIP memory; `tokens` a host `std::span<const std::uint32_t>`, each checked against `W`'s rows | `mtl5_block_gather`, compiled by hipRTC: one workgroup a row of `Y`, each weight decoded as the block gemm decodes it; the token ids are copied to the device first (#1137) |
| `rope(X, head_dim, pos0, theta_scale[, freq_factors][, mode][, scaling])`: rotary position embedding, row `i` at position `pos0 + i`, both pair layouts and YaRN | `dense2D` `X` of `float` or `double`, and `freq_factors` a `dense_vector` of the same type, all in HIP memory | `mtl5_srope` and `mtl5_drope`, compiled by hipRTC: one thread a pair, its angle built by repeated multiplication as the host builds it (#1137) |
| `pixel_shuffle(X, grid_w, s, Y)`: the patch merge of vision encoders, each `s` × `s` block of a `grid_w`-wide grid of patch rows into one row of `s² n` | `dense2D` `X` and `Y` of one value type, `float` or `double`, in HIP memory | `mtl5_spixel_shuffle` and `mtl5_dpixel_shuffle`, compiled by hipRTC: one thread an element of `Y`, in `Y`'s storage order; a copy, bit for bit (#1148) |
| `add_rows(X, T, Y)`: `Y(i, :) = X(i, :) + T(i, :)`, the learned position embeddings of vision encoders, `T` a dense or block-quantized table of at least `X`'s rows | `dense2D` `X`, `T` and `Y` of one value type, `float` or `double`, in HIP memory; or a `block_matrix` `T` in HIP memory with `X` and `Y` `dense2D<float>` there | `mtl5_sadd_rows` and `mtl5_dadd_rows`, compiled by hipRTC: one thread an element of `Y`; for a block table `mtl5_block_add_rows`, one block of threads a row, each weight decoded by `mtl5_block_weight` as the row gather decodes it (#1148) |
| `self_attention(Q, K, V, head_dim, scale, O)`: bidirectional multi-head attention, every query over every key, as vision encoders compute it | `dense2D<float>` `Q`, `K`, `V` and `O` in HIP memory, in any orientation | `mtl5_self_attention`, compiled by hipRTC: `mtl5_attention`'s body built for float `K` and `V`, one block of 128 threads a (row, head), `head_dim` at most 256 (#1148) |
| `kv_append(K, V, Kc, Vc, pos0)`: rows `pos0 ..` of a binary16 KV cache = `K` and `V`, rounded to nearest, ties to even | `dense2D<float>` `K` and `V`, and row-major `dense2D<std::uint16_t>` caches, all in HIP memory | `mtl5_kv_append`, compiled by hipRTC: one thread an element (#1137) |
| `causal_attention(Q, Kc, Vc, head_dim, pos0, scale, O)`: grouped-query attention of row `i` over the cache rows `0 .. pos0 + i`, `q` and the probabilities rounded to binary16 as ggml rounds them | `dense2D<float>` `Q` and `O`, and row-major `dense2D<std::uint16_t>` caches, all in HIP memory; `head_dim` at most 256 | `mtl5_attention`, compiled by hipRTC: one block of 128 threads a (row, head), in three passes (the maximum score, the sum of exponentials, then 128 positions at a time weighting V) (#1137) |

- **`float` and `double`,** one value type across the operands of a call. Other element types, and custom number types, take the host routines in shared memory and do not compile in device memory. A non-default `Accumulator` (#585) never reaches the GPU either.
- **Placement follows the operands.** Every operand in HIP device or shared memory, mixed freely, runs on the GPU. A pinned operand keeps the call off the GPU: with shared and pinned operands it runs on the host, and with a device-memory operand it does not compile, since the host cannot read that operand. Copy it to device or shared memory first. The dispatch trace counts `gemm_hip`, `gemv_hip`, `getrf_hip`, `getrs_hip`, `potrf_hip` and `potrs_hip`.
- **Orientation is free.** rocBLAS and rocSOLVER read column-major storage, so a row-major matrix is its stored transpose. Products pass the transpose flags that give the right result, and a row-major `C` is computed as `C^T = B^T A^T`. A row-major LU is transposed into column-major scratch (`rocblas_<t>geam`) and back, as is the factor in each row-major solve. A row-major Cholesky needs no transpose: its stored transpose is the same symmetric matrix, whose upper factor `L^T` lies exactly where `L` lies.
- **Synchronous.** Each call waits for the device, as phase 1 of the design promises, and reports a HIP, rocBLAS or rocSOLVER error as `std::runtime_error`. Each thread has its own rocBLAS handle (rocSOLVER uses the same one) for each device it uses (`hipSetDevice` picks the device). Operands live on the current device (`hipSetDevice` picks it): phase 1 does not move work between GPUs, and an operand allocated on another device is not detected. A call given a stream skips that wait when its operands run on the device; a call whose operands take the host path, and a copy from pageable memory, can still wait: see *Streams* below.
- **Aliasing.** A product whose result shares memory with an operand goes through a temporary. A solve may take `x` and `b` as the same vector, and solves in place; an `x` that overlaps part of `b`, or the factor, goes through a temporary.
- **A long row in the row norms, softmax and reductions** (#1174). With fewer than 64 rows, a row longer than 16 * 1024 runs the `_split` kernels of `device_kernel_source.hpp`, which CUDA shares, through `device_row_split.hpp`: a block of threads per block of the row, then one per row to combine them. The block and the row count were measured on the Jetson Orin Nano under CUDA (see `cuda-backend.md`); no AMD GPU has run them. `mtl::interface::hip::set_row_block` sets the block and `row_split_runs` counts the split runs, for tests.

## Streams

A `mtl::device::stream<mtl::runtime::hip>` (#1136) lets a sequence of operations wait once, at its end:

```cpp
#include <mtl/mtl.hpp>
#include <mtl/interface/hip.hpp>

mtl::device::stream<mtl::runtime::hip> s;   // a HIP stream on the current device
mtl::mult(W, X, Y, s);                       // enqueues, returns at once
mtl::row_rms_norm(Y, gamma, Z, eps, s);      // runs after the mult
mtl::copy(Z, host_z, s);
s.wait();                                    // one synchronization
```

- **The operations that take one,** as their last argument (`include/mtl/device/stream.hpp`): `mult` (gemm and gemv, dense or block-quantized), `row_softmax`, `row_layer_norm`, `row_rms_norm`, `epilogue`, `glu`, `bias_add`, `residual_add`, `residual_mul`, and `copy`. Each runs the operation of the same name with its kernels, rocBLAS calls, zero fills and copies enqueued on the stream.
- **Order and access.** Operations on one stream run in order. Until `wait()` returns, the host must not touch their operands, host ones included, and every operand must outlive it. `ready()` says whether `wait()` would return at once. A stream is used by one thread at a time.
- **Temporaries.** An operation's device temporaries, such as the one a product takes when its result shares storage with an operand, come from a stream-ordered memory pool of the stream's own (`hipMemPoolCreate`, `hipMallocFromPoolAsync`) and are freed on the stream (`hipFreeAsync`), after the work that uses them. The pool is the stream's alone, since the device's default pool may hand one stream a block another stream frees, and make it wait for that stream's work. So freeing these temporaries never makes a wait depend on another stream's work. A device without a pool, shared memory, and a pool temporary whose `hipFreeAsync` fails, free them at `wait()` instead, where `hipFree` synchronizes the whole device: there `wait()` also waits for the device's other work. HIP has no stream-ordered free for shared memory, so this is a limitation, not a choice. Do not hold another stream, with a host function the caller releases only after this `wait()` returns, while waiting for a stream with such temporaries: the two would wait for each other. `pending_frees()` counts those.
- **Runtimes.** An operand in another runtime's memory than the stream's does not compile: that runtime's work would go on its own default stream.
- **Errors.** An error in enqueueing throws at the call. An error in the work, a kernel's or the device's, throws `std::runtime_error` from `wait()`, or from a later call, since HIP reports an earlier asynchronous error at the next call that checks for one. That holds for an error the runtime returns. Before HIP 7.0 a kernel's memory fault aborts the process instead, and from 7.0 on it still does while core dumps are enabled (a nonzero `ulimit -c`): no call can catch that. `test_hip_stream_error` skips itself before 7.0.
- **Copies.** A copy to or from the device is enqueued. Its host operand, pinned or pageable, is in use until `wait()`, since HIP may read or write a pageable buffer after an asynchronous copy returns. A copy from or to pageable memory may also wait for the stream's earlier work before it returns, as HIP allows: use pinned memory for a copy that must not. A copy between two host-accessible spaces waits for the stream first.
- **What still waits.** The overloads without a stream wait, as before. The factorizations, solves and eigensolvers have no stream overloads, since they read results back. An operation on a stream whose operands take the host path, such as a product with a pinned operand, waits for the stream first, then runs on the host before the call returns. The path is fixed by the operands' types. The stream orders itself with HIP's null stream, so a waiting call after stream work runs after it. A program built with `HIP_API_PER_THREAD_DEFAULT_STREAM` has a per-thread default stream that this ordering does not cover, so it calls `wait()` first.
- **Implementation.** Each overload opens a per-thread scope (`device::stream<R>::scope`) for the length of the call. Inside it, the backend launches on the stream, uses the stream's own rocBLAS handle, made on first use and bound to it (`rocblas_set_stream`). A handle never changes streams, so no two streams share a workspace, skips its device synchronization, and defers frees to the stream's list. `wait()` is `hipStreamSynchronize`, followed by those frees. `native_handle()` returns the HIP stream, for the caller's own kernels.

## Factorizations

The factorizations return what the host routines return, and leave the same factor in `A`, as on Metal:

- **Pivots are the host's convention:** row `i` was interchanged with row `pivot[i]`, 0-based. rocSOLVER's 1-based pivots are converted, so a factor from the GPU solves on the host, and the reverse.
- **Failures are the host's.** rocSOLVER reports the first zero pivot, but a blocked factorization leaves a different partial factor from the host's, and a NaN pivot is not reported. The backend saves a device copy of `A`, factors in place, and tests the factor's diagonal as the host does (zero or NaN for LU, not positive for Cholesky). On a failure the host routine factors the copy instead, so the return code and the contents of `A` match the host exactly. The shared mechanism is `include/mtl/interface/device_fallback.hpp`.
- **The other triangle** of a Cholesky factor is left as it was, as rocSOLVER and the host routine both leave it.
- **Size.** rocBLAS and rocSOLVER take dimensions as `rocblas_int` (32-bit unless ROCm is built for ILP64), so a larger matrix throws `std::length_error`. A non-square matrix in device memory throws `std::invalid_argument`; one in shared memory first meets the host routine's assertion, as a host matrix does. The solves check the factor's shape themselves, in every build.

## Precision and supported GPUs

Every ROCm GPU has FP64, but consumer RDNA parts run it at a small fraction of FP32. `double` operands run on the GPU anyway; a benchmark should state which precision it ran in.

ROCm's official support list is narrower than the GPUs that run it. The Radeon 780M (`gfx1103`) in the Ryzen NUCs is not an official target, and rocBLAS ships no tuned kernels for it; `HSA_OVERRIDE_GFX_VERSION=11.0.0` makes it pose as a `gfx1100` card, which works widely but is unsupported (see issue 1019 for the findings). A discrete card on ROCm's list is the dependable test target.

## Testing

`tests/unit/hip/` checks the allocations, the copies, every orientation of `mult`, and LU and Cholesky (factors, pivots, solves, failures and edges) against MTL5's host routines, in `float` and `double`. `test_hip_row_split.cpp` runs the long-row cases of `tests/unit/device/row_split_cases.hpp`, which the Vulkan and Metal backends share, in `float` and `double`, and checks that a matrix of 64 rows keeps the unsplit kernels (#1174). A test skips itself on a machine without a HIP device, and fails instead when `MTL5_REQUIRE_HIP` is set.

GitHub's hosted runners have no AMD GPU. CI's `Linux x64 HIP` lane installs HIP, rocBLAS and rocSOLVER from AMD's apt repository, builds the tests with the host compiler and runs them, so each one compiles, links and loads, then skips. The GPU runs happen on a machine with an AMD GPU:

```bash
cmake -B build -DMTL5_WITH_HIP=ON -DCMAKE_PREFIX_PATH=/opt/rocm
# every hip_test_* program, one target each (the help target lists them)
cmake --build build --target $(cmake --build build --target help | grep -o 'hip_test_[a-z0-9_]*' | sort -u)
MTL5_REQUIRE_HIP=1 ctest --test-dir build -R '^hip_' --output-on-failure
```

A self-hosted runner on such a machine (a cloud GPU instance, or a NUC with the override) would turn the lane into a GPU lane by setting `MTL5_REQUIRE_HIP`.

## Not done yet

- **A GPU run.** The tests have run against a host emulation of the HIP, rocBLAS and rocSOLVER APIs and in CI to the skip, not yet on an AMD GPU.
- **Eigenvalues and the SVD** through rocSOLVER (`syevd`, `gesvd`), and complex element types.
- **Several right-hand sides per solve,** and rocSPARSE for sparse matrices. The streams have not run on an AMD GPU either.
- **HIP on NVIDIA.** `runtime::hip` targets AMD GPUs; NVIDIA GPUs use the CUDA backend directly, and HIP-allocated memory stays `runtime::hip` memory whatever the hardware (design doc).
