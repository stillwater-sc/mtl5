# The CUDA backend: NVIDIA GPUs

MTL5 runs dense `float` and `double` products, LU and Cholesky factorizations and their solves, the symmetric eigensolver and the SVD on NVIDIA GPUs through cuBLAS and cuSOLVER. It is the second backend on the accelerator core, after [Metal](metal-backend.md), and follows [the accelerator backend architecture](../design/accelerator-backend-architecture.md). Tracked in issues 1018 and 1087, under the umbrella #225.

## Enabling it

```bash
cmake -B build -DMTL5_WITH_CUDA=ON                      # finds the CUDA toolkit
cmake -B build -DMTL5_WITH_CUDA=ON -DCUDAToolkit_ROOT=/usr/local/cuda-12.9
```

The backend is header-only C++ over the C APIs of the CUDA runtime, cuBLAS, cuSOLVER and NVRTC, so the host compiler builds it: nvcc is not involved. `MTL5::cuda` is an interface target that links `CUDA::cudart`, `CUDA::cublas`, `CUDA::cusolver` and `CUDA::nvrtc` and defines `MTL5_HAS_CUDA`. Code built without it is unchanged.

**MTL5's own kernels** (the row reductions, #1123, and the device operations after them) are CUDA C++ source in `include/mtl/interface/device_kernel_source.hpp`, which the HIP backend shares. NVRTC compiles them to PTX at their first use, once per process and compute capability (`cuda_rtc.hpp`), and each device loads the PTX as a module through the driver's module functions, which the runtime hands out (`cudaGetDriverEntryPoint`), so no program links the driver library and a binary still loads on a machine without a CUDA driver. The PTX targets the device's compute capability, or the newest one this NVRTC knows when the device is newer, and the driver compiles it for the device. The first call therefore pays the compilation, a fraction of a second: a benchmark's warm-up takes it. This keeps the backend header-only (the decision of 2026-12-20, over a compiled `.cu` library), and needs CUDA 12.0 or later.

```cmake
target_link_libraries(my_app PRIVATE MTL5::cuda)
```

An installed MTL5 built with the option exports `MTL5::cuda`, and its package configuration finds the CUDA toolkit for the consumer.

## Memory

`runtime::cuda` names memory by pointers. CUDA's unified virtual addressing makes every pointer unique across the host and the devices, so one `cudaMemcpy` copies in any direction.

| Space | CUDA allocation | Host access |
|---|---|---|
| `memory_space::device<runtime::cuda>` | `cudaMalloc` | none: only the GPU touches it |
| `memory_space::shared<runtime::cuda>` | `cudaMallocManaged` | yes |
| `memory_space::pinned<runtime::cuda>` | `cudaMallocHost` | yes: page-locked host memory |

Every kind allocates zero-filled memory. Since device memory cannot run a constructor, it holds only element types whose value is all-zero bytes: arithmetic types, enumerations, pointers and floating-point `std::complex`. A program opts another such type in by specializing `mtl::zero_fill_is_value_init` (`include/mtl/memory/zero_fill.hpp`). Shared memory is the natural space on an integrated GPU such as the Jetson, which shares the CPU's physical memory; on a discrete card the driver migrates its pages. Where `runtime::cuda::concurrent_managed_access()` is false (Windows, WSL and some Tegra devices), the host must not touch shared memory while a kernel may be running. MTL5's calls wait for the device before they return, but GPU work started by another thread is not covered. Pinned memory is host memory that copies quickly; operations on it run on the host.

```cpp
#include <mtl/mtl.hpp>
#include <mtl/interface/cuda.hpp>

using dev = mtl::memory_space::device<mtl::runtime::cuda>;   // or device<> in a CUDA build
mtl::mat::dense2D<double> A = ..., B = ...;
auto dA = mtl::copy_to<dev>(A);
auto dB = mtl::copy_to<dev>(B);
auto dC = mtl::copy_to<dev>(mtl::mat::dense2D<double>(A.num_rows(), B.num_cols()));
mtl::mult(dA, dB, dC);                    // cublasDgemm
std::vector<std::size_t> pivot;
mtl::lu_factor(dA, pivot);                // cusolverDnDgetrf
auto C = mtl::to_host(dC);
```

## Operations

| Call | Operands | Runs as |
|---|---|---|
| `mult(A, B, C)` | `dense2D`, all in CUDA memory | `cublas<t>gemm` |
| `mult(A, x, y)` | `dense2D` and `dense_vector`, all in CUDA memory | `cublas<t>gemv` |
| `lu_factor(A, pivot)` | `dense2D` in CUDA memory | `cusolverDn<t>getrf` |
| `lu_solve(LU, pivot, x, b)` | the factor and `dense_vector`s, all in CUDA memory | `cusolverDn<t>getrs` |
| `cholesky_factor(A)` | `dense2D` in CUDA memory | `cusolverDn<t>potrf` |
| `cholesky_solve(L, x, b)` | the factor and `dense_vector`s, all in CUDA memory | `cusolverDn<t>potrs` |
| `eigenvalue_symmetric(A)`, `eigen_symmetric(A)` | `dense2D` in CUDA memory | `cusolverDn<t>syevd` |
| `svd(A, U, S, V)`, `svd(A, U, s, V)`, `svd(A, s, V)`, `svd(A)` | `dense2D` in CUDA memory | `cusolverDn<t>gesvd` |
| `row_max(A, r)`, `row_sum(A, r)`, `row_sum_squares(A, r)` | `dense2D` and `dense_vector`, all in CUDA memory | MTL5's kernel, through NVRTC: one block of 128 threads per row. A matrix of fewer than 64 rows longer than 16 * 1024 runs the `_split` kernel instead: a block of threads per block of 16 * 1024, each stage its own launch (#1174) |
| `row_softmax(X, Y)`, `row_softmax(X, Y, causal{offset})` | two `dense2D`, all in CUDA memory; `Y` may be `X` | MTL5's kernel, through NVRTC: one block of 128 threads per row, in three passes (#1120). A matrix of fewer than 64 rows longer than 16 * 1024 runs the `_split` kernel instead: a block of threads per block of 16 * 1024, each stage its own launch (#1174), with each row's maximum and sum combined from its blocks' |
| `row_layer_norm(X, gamma, beta, Y, eps)`, `row_rms_norm(X, gamma, Y, eps)` | two `dense2D` and two `dense_vector`, all in CUDA memory; `Y` may be `X` | MTL5's kernel, through NVRTC: one block of 128 threads per row (#1121). A matrix of fewer than 64 rows longer than 16 * 1024 runs the `_split` kernel instead: a block of threads per block of 16 * 1024, each stage its own launch (#1174), the overflow and underflow rescan included |
| `epilogue(C, b, act[, R[, residual_op::mul]])`, `bias_add(C, b)`, `gelu(C[, form])`, `silu(C)`, `residual_add(C, R)`, `residual_mul(C, R)`, `glu(C, act, R)`, `attention_temperature(X, pos0, scale, floor_len)` | `dense2D` `C` and `R` and a `dense_vector` `b`, all in CUDA memory | MTL5's kernel, through NVRTC: one pass over `C` (#1122); the residual added or multiplied, and a per-row attention temperature applied last (#1137) |
| `mult_strided_batched(alpha, A, B, beta, C, batch[, op_a, op_b])`, `mult_batched(alpha, A, B, beta, C[, op_a, op_b])` | three `dense2D` (or ranges of them) of one value type in CUDA memory | `cublas?gemmStridedBatched` and `cublas?gemmBatched`: every product in one call (#1119) |
| `mult(W, x, y)` for a block-quantized `block_matrix` `W` (mxint8, mxfp4, q8_0, q4_0, q5_0, q4_k, q6_k, f16 or bf16) | `W` and two `dense_vector<float>`, all in CUDA memory | `mtl5_block_gemv`, compiled by NVRTC: decodes each weight inside the kernel, one workgroup a row, 32 weights at a time (#1124) |
| `mult(W, X, Y)` for a block-quantized `block_matrix` `W` (mxint8, mxfp4, q8_0, q4_0, q5_0, q4_k, q6_k, f16 or bf16) | `W` and two `dense2D<float>` of either orientation, all in CUDA memory | `mtl5_block_gemm`, compiled by NVRTC: a 32 x 32 tile of `Y` per workgroup, its weights decoded into shared memory 32 steps of k at a time (#1124) |
| `gather_rows(W, tokens, Y)` for a block-quantized `block_matrix` `W` (mxint8, mxfp4, q8_0, q4_0, q5_0, q4_k, q6_k, f16 or bf16): an embedding lookup | `W` and a `dense2D<float>` `Y` of either orientation, all in CUDA memory; `tokens` a host `std::span<const std::uint32_t>`, each checked against `W`'s rows | `mtl5_block_gather`, compiled by NVRTC: one workgroup a row of `Y`, each weight decoded as the block gemm decodes it; the token ids are copied to the device first (#1137) |
| `rope(X, head_dim, pos0, theta_scale[, freq_factors][, mode][, scaling])`: rotary position embedding, row `i` at position `pos0 + i`, both pair layouts and YaRN | `dense2D` `X` of `float` or `double`, and `freq_factors` a `dense_vector` of the same type, all in CUDA memory | `mtl5_srope` and `mtl5_drope`, compiled by NVRTC: one thread a pair, its angle built by repeated multiplication as the host builds it (#1137) |
| `pixel_shuffle(X, grid_w, s, Y)`: the patch merge of vision encoders, each `s` × `s` block of a `grid_w`-wide grid of patch rows into one row of `s² n` | `dense2D` `X` and `Y` of one value type, `float` or `double`, in CUDA memory | `mtl5_spixel_shuffle` and `mtl5_dpixel_shuffle`, compiled by NVRTC: one thread an element of `Y`, in `Y`'s storage order; a copy, bit for bit (#1148) |
| `add_rows(X, T, Y)`: `Y(i, :) = X(i, :) + T(i, :)`, the learned position embeddings of vision encoders, `T` a dense or block-quantized table of at least `X`'s rows | `dense2D` `X`, `T` and `Y` of one value type, `float` or `double`, in CUDA memory; or a `block_matrix` `T` in CUDA memory with `X` and `Y` `dense2D<float>` there | `mtl5_sadd_rows` and `mtl5_dadd_rows`, compiled by NVRTC: one thread an element of `Y`; for a block table `mtl5_block_add_rows`, one block of threads a row, each weight decoded by `mtl5_block_weight` as the row gather decodes it (#1148) |
| `self_attention(Q, K, V, head_dim, scale, O)`: bidirectional multi-head attention, every query over every key, as vision encoders compute it | `dense2D<float>` `Q`, `K`, `V` and `O` in CUDA memory, in any orientation | `mtl5_self_attention`, compiled by NVRTC: `mtl5_attention`'s body built for float `K` and `V`, one block of 128 threads a (row, head), `head_dim` at most 256 (#1148) |
| `kv_append(K, V, Kc, Vc, pos0)`: rows `pos0 ..` of a binary16 KV cache = `K` and `V`, rounded to nearest, ties to even | `dense2D<float>` `K` and `V`, and row-major `dense2D<std::uint16_t>` caches, all in CUDA memory | `mtl5_kv_append`, compiled by NVRTC: one thread an element (#1137) |
| `causal_attention(Q, Kc, Vc, head_dim, pos0, scale, O)`: grouped-query attention of row `i` over the cache rows `0 .. pos0 + i`, `q` and the probabilities rounded to binary16 as ggml rounds them | `dense2D<float>` `Q` and `O`, and row-major `dense2D<std::uint16_t>` caches, all in CUDA memory; `head_dim` at most 256 | `mtl5_attention`, compiled by NVRTC: one block of 128 threads a (row, head), in three passes (the maximum score, the sum of exponentials, then 128 positions at a time weighting V) (#1137) |

- **`float` and `double`,** one value type across the operands of a call. Other element types, and custom number types, take the host routines in shared memory and do not compile in device memory. A non-default `Accumulator` (#585) never reaches the GPU either.
- **Placement follows the operands.** Every operand in CUDA device or shared memory, mixed freely, runs on the GPU. A pinned operand keeps the call off the GPU: with shared and pinned operands it runs on the host, and with a device-memory operand it does not compile, since the host cannot read that operand. Copy it to device or shared memory first. The dispatch trace counts `gemm_cuda`, `gemv_cuda`, `getrf_cuda`, `getrs_cuda`, `potrf_cuda`, `potrs_cuda`, `syevd_cuda`, `gesvd_cuda` and `row_reduce_cuda`.
- **Orientation is free.** cuBLAS and cuSOLVER read column-major storage, so a row-major matrix is its stored transpose. Products pass the transpose flags that give the right result, and a row-major `C` is computed as `C^T = B^T A^T`. A row-major LU is transposed into column-major scratch (`cublas<t>geam`) and back, as is the factor in each row-major solve. A row-major Cholesky needs no transpose: its stored transpose is the same symmetric matrix, whose upper factor `L^T` lies exactly where `L` lies.
- **Synchronous.** Each call waits for the device, as phase 1 of the design promises, and reports a CUDA, cuBLAS or cuSOLVER error as `std::runtime_error`. Each thread has its own cuBLAS and cuSOLVER handles, one pair for each device it uses (`cudaSetDevice` picks the device). Operands live on the current device (`cudaSetDevice` picks it): phase 1 does not move work between GPUs, and an operand allocated on another device is not detected. A call given a stream skips that wait when its operands run on the device; a call whose operands take the host path, and a copy from pageable memory, can still wait: see *Streams* below.
- **Aliasing.** A product whose result shares memory with an operand goes through a temporary. A solve may take `x` and `b` as the same vector, and solves in place; an `x` that overlaps part of `b`, or the factor, goes through a temporary.
- **A long row in the row norms, softmax and reductions** (#1174). One block of threads a row leaves most of the GPU idle when the rows are few: on the Jetson Orin Nano a layer norm of one row of 2^25 took 386 ms. With fewer than 64 rows, a row longer than 16 * 1024 now runs the `_split` kernels of `device_kernel_source.hpp`, whose host side is `device_row_split.hpp`: 13.6 ms for that layer norm, 10.3 for the softmax, 2.5 for the row sum. From 64 rows on, the rows alone fill the GPU, and splitting them was slower, so they keep the one-block kernels. `mtl::interface::cuda::set_row_block` sets the block and `row_split_runs` counts the split runs, for tests.

## Streams

A `mtl::device::stream<mtl::runtime::cuda>` (#1136) lets a sequence of operations wait once, at its end:

```cpp
#include <mtl/mtl.hpp>
#include <mtl/interface/cuda.hpp>

mtl::device::stream<mtl::runtime::cuda> s;   // a CUDA stream on the current device
mtl::mult(W, X, Y, s);                       // enqueues, returns at once
mtl::row_rms_norm(Y, gamma, Z, eps, s);      // runs after the mult
mtl::copy(Z, host_z, s);
s.wait();                                    // one synchronization
```

- **The operations that take one,** as their last argument (`include/mtl/device/stream.hpp`): `mult` (gemm and gemv, dense or block-quantized), `row_softmax`, `row_layer_norm`, `row_rms_norm`, `epilogue`, `glu`, `bias_add`, `residual_add`, `residual_mul`, and `copy`. Each runs the operation of the same name with its kernels, cuBLAS calls, zero fills and copies enqueued on the stream.
- **Order and access.** Operations on one stream run in order. Until `wait()` returns, the host must not touch their operands, host ones included, and every operand must outlive it. `ready()` says whether `wait()` would return at once. A stream is used by one thread at a time.
- **Temporaries.** An operation's device temporaries, such as the one a product takes when its result shares storage with an operand, come from a stream-ordered memory pool of the stream's own (`cudaMemPoolCreate`, `cudaMallocFromPoolAsync`) and are freed on the stream (`cudaFreeAsync`), after the work that uses them. The pool is the stream's alone, since the device's default pool may hand one stream a block another stream frees, and make it wait for that stream's work. So freeing these temporaries never makes a wait depend on another stream's work. A device without a pool, shared memory, and a pool temporary whose `cudaFreeAsync` fails, free them at `wait()` instead, where `cudaFree` synchronizes the whole device: there `wait()` also waits for the device's other work. CUDA has no stream-ordered free for shared memory, so this is a limitation, not a choice. Do not hold another stream, with a host function the caller releases only after this `wait()` returns, while waiting for a stream with such temporaries: the two would wait for each other. `pending_frees()` counts those.
- **Runtimes.** An operand in another runtime's memory than the stream's does not compile: that runtime's work would go on its own default stream.
- **Errors.** An error in enqueueing throws at the call. An error in the work, a kernel's or the device's, throws `std::runtime_error` from `wait()`, or from a later call, since CUDA reports an earlier asynchronous error at the next call that checks for one.
- **Copies.** A copy to or from the device is enqueued. Its host operand, pinned or pageable, is in use until `wait()`, since CUDA may read or write a pageable buffer after an asynchronous copy returns. A copy from or to pageable memory may also wait for the stream's earlier work before it returns, as CUDA allows: use pinned memory for a copy that must not. A copy between two host-accessible spaces waits for the stream first.
- **What still waits.** The overloads without a stream wait, as before. The factorizations, solves and eigensolvers have no stream overloads, since they read results back. An operation on a stream whose operands take the host path, such as a product with a pinned operand, waits for the stream first, then runs on the host before the call returns. The path is fixed by the operands' types. The stream orders itself with CUDA's legacy default stream, so a waiting call after stream work runs after it. A program built with `CUDA_API_PER_THREAD_DEFAULT_STREAM` has a per-thread default stream that this ordering does not cover, so it calls `wait()` first.
- **Implementation.** Each overload opens a per-thread scope (`device::stream<R>::scope`) for the length of the call. Inside it, the backend launches on the stream, uses the stream's own cuBLAS handle and cuSOLVER handle, made on first use and bound to it (`cublasSetStream`). A handle never changes streams, so no two streams share a workspace, skips its device synchronization, and defers frees to the stream's list. `wait()` is `cudaStreamSynchronize`, followed by those frees. `native_handle()` returns the CUDA stream, for the caller's own kernels.

## Factorizations

The factorizations return what the host routines return, and leave the same factor in `A`, as on Metal:

- **Pivots are the host's convention:** row `i` was interchanged with row `pivot[i]`, 0-based. cuSOLVER's 1-based pivots are converted, so a factor from the GPU solves on the host, and the reverse.
- **Failures are the host's.** cuSOLVER reports the first zero pivot, but a blocked factorization leaves a different partial factor from the host's, and a NaN pivot is not reported. The backend saves a device copy of `A`, factors in place, and tests the factor's diagonal as the host does (zero or NaN for LU, not positive for Cholesky). On a failure the host routine factors the copy instead, so the return code and the contents of `A` match the host exactly. The shared mechanism is `include/mtl/interface/device_fallback.hpp`.
- **The other triangle** of a Cholesky factor is left as it was, as cuSOLVER and the host routine both leave it.
- **Size.** cuBLAS and cuSOLVER take dimensions as `int`, so a larger matrix throws `std::length_error`. A non-square matrix in device memory throws `std::invalid_argument`; one in shared memory first meets the host routine's assertion, as a host matrix does. The solves check the factor's shape themselves, in every build.

## Eigenvalues and the SVD

Added in issue 1087. The results are host containers, as the functions' signatures already fix: the eigenvalues, the eigenvectors, and `U`, `S` and `V` come back to host memory, and `A` is not changed, since cuSOLVER works on a device copy.

- **The eigensolver reads `A`'s lower triangle,** as the host's LAPACK path does. Of a row-major `A`'s stored transpose, that is the upper triangle, which is what `syevd` is asked for. Eigenvalues are ascending, and `eigen_symmetric`'s column `k` is the eigenvector of eigenvalue `k`.
- **`gesvd` takes only a tall matrix** (`m >= n`). A wide one is transposed into column-major scratch (`cublas<t>geam`), and its SVD is read with `U` and `V` exchanged: for `A^T = U' S V'^T`, `A = V' S U'^T`. Since a row-major matrix is already its stored transpose, a wide row-major `A` needs no copy beyond the one `gesvd` overwrites, and neither does a tall column-major one. Only the vectors the call returns are computed: the full form computes the full `U`, the thin form the thin one, and the `V`-only form no `U` at all.
- **A NaN or infinite entry throws `std::invalid_argument`,** as on the host (#853). `cublas<t>asum` sums `|a|` over `A` on the GPU, and a NaN or an infinity makes the sum non-finite. So can a large finite matrix, so a non-finite sum has the host read `A` and decide entry by entry. A non-square matrix has no eigenvalues and throws `std::invalid_argument` too.
- **When cuSOLVER does not converge,** the call throws `std::runtime_error` with its `info`, as the LAPACK path does.
- **`tol` and `max_iter`** belong to the host's iterations and are unused, as on the LAPACK path.
- **On the Jetson Orin Nano** (2026-12-09), the eigensolver and all four SVD forms matched the host routines in `float` and `double`, in both orientations and both memory kinds, including tall, wide and square matrices.

## Precision

Every CUDA GPU has FP64, but consumer and embedded parts (the Jetson's Orin among them) run it at a small fraction of FP32. `double` operands run on the GPU anyway; a benchmark should state which precision it ran in.

## Testing

`tests/unit/cuda/` checks the allocations, the copies, every orientation of `mult`, LU and Cholesky (factors, pivots, solves, failures and edges), and the eigensolver and SVD (against the host's values, by reconstruction and orthonormality, and their edges) against MTL5's host routines, in `float` and `double`. `test_cuda_row_split.cpp` runs the long-row cases of `tests/unit/device/row_split_cases.hpp`, which the Vulkan and Metal backends share, in `float` and `double`, and checks that a matrix of 64 rows keeps the unsplit kernels (#1174). A test skips itself on a machine without a CUDA device, and fails instead when `MTL5_REQUIRE_CUDA` is set.

GitHub's hosted runners have no NVIDIA GPU. CI's `Linux x64 CUDA` lane installs the toolkit, builds the tests with the host compiler and runs them, so each one compiles, links and loads, then skips. The GPU runs happen on a machine with an NVIDIA GPU:

```bash
cmake -B build -DMTL5_WITH_CUDA=ON
# every cuda_test_* program, one target each (the help target lists them)
cmake --build build --target $(cmake --build build --target help | grep -o 'cuda_test_[a-z0-9_]*' | sort -u)
MTL5_REQUIRE_CUDA=1 ctest --test-dir build -R '^cuda_' --output-on-failure
```

A self-hosted runner on such a machine (a cloud GPU instance or the Jetson) would turn the lane into a GPU lane by setting `MTL5_REQUIRE_CUDA`.

**On a GPU:** the tests passed on a Jetson Orin Nano on 2026-12-02, at c42321f: JetPack 6.2.1, CUDA 12.6, GCC 11.4, aarch64. 15 of 16 test cases and all 411 assertions passed. The tests check the dispatch trace, so the operations ran on the GPU, not on the host fallback. The one skip is the per-device handle test, which needs two CUDA devices.

## Not done yet

Tracked in issue 1087.

- **A discrete NVIDIA card.** The Orin's shared memory is the same physical memory on both sides. On a discrete card the driver migrates pages between the card and the host, and that path has not run.
- **Two or more GPUs**, for the skipped per-device handle test.
- **Complex element types,** for every operation.
- **Several right-hand sides per solve,** and cuSPARSE for sparse matrices.
