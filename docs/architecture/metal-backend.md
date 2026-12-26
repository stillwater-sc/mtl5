# The Metal backend: Apple GPUs

MTL5 runs dense `float` products, LU and Cholesky factorizations, and their solves on Apple GPUs through Metal and Metal Performance Shaders (MPS). It is the first backend built on the accelerator core, and the design it follows is in [the accelerator backend architecture](../design/accelerator-backend-architecture.md); this page covers what the Metal backend provides and how to use it. Tracked in issue 1021, under the umbrella #225.

## Enabling it

```bash
cmake -B build -DMTL5_WITH_METAL=ON      # Apple platforms only
```

Metal and MPS are Objective-C APIs, and MTL5 is header-only C++. The option builds one Objective-C++ file, `src/mtl5_metal.mm`, into the `MTL5::metal` library. A target that links `MTL5::metal` gets `MTL5_HAS_METAL`, and with it `runtime::metal` and the MPS dispatch in `include/mtl/interface/metal.hpp`. Everything else is unchanged, including code built without the option. MTL5's own kernels (the row reductions, #1123) are MSL source in `src/mtl5_metal.mm`, compiled with `newLibraryWithSource` at their first use, once per process, with fast math off (the row maximum tests for a NaN).

```cmake
target_link_libraries(my_app PRIVATE MTL5::metal)
```

## Memory

`runtime::metal` names its memory by a buffer and a byte offset, not a pointer: the non-pointer handles of the core (see [memory spaces](memory-spaces.md)).

| Space | Metal storage | Host access |
|---|---|---|
| `memory_space::device<runtime::metal>` | `MTLStorageModePrivate` | none: only the GPU touches it |
| `memory_space::shared<runtime::metal>` | `MTLStorageModeShared` | yes, through the buffer's contents pointer |

Apple silicon has one physical memory, so shared storage is ordinary memory that both the CPU and the GPU address. Private storage is still device-only to the program: the host has no address for it, and element access does not compile. There is no `pinned<runtime::metal>`, since shared storage already lets the GPU read host memory in place. Both kinds allocate zero-filled buffers. Since device memory cannot run a constructor, it holds only element types whose value is all-zero bytes: arithmetic types, enumerations, pointers and floating-point `std::complex`. A program opts another such type in by specializing `mtl::zero_fill_is_value_init` (`include/mtl/memory/zero_fill.hpp`).

```cpp
#include <mtl/mtl.hpp>
#include <mtl/interface/metal.hpp>

using dev = mtl::memory_space::device<mtl::runtime::metal>;
mtl::mat::dense2D<float> A = ..., B = ...;
auto dA = mtl::copy_to<dev>(A);          // to the GPU
auto dB = mtl::copy_to<dev>(B);
auto dC = mtl::copy_to<dev>(mtl::mat::dense2D<float>(A.num_rows(), B.num_cols()));
mtl::mult(dA, dB, dC);                   // MPSMatrixMultiplication
auto C = mtl::to_host(dC);               // back
```

`copy`, `copy_to` and `to_host` move data through blits; a copy to or from shared storage is a `memcpy`.

## Operations

| Call | Operands | Runs as |
|---|---|---|
| `mult(A, B, C)` | `dense2D<float>`, all in Metal memory, any mix of orientations | `MPSMatrixMultiplication` |
| `mult(A, x, y)` | `dense2D<float>` and `dense_vector<float>`, all in Metal memory | `MPSMatrixVectorMultiplication` |
| `lu_factor(A, pivot)` | `dense2D<float>` in Metal memory | `MPSMatrixDecompositionLU` |
| `lu_solve(LU, pivot, x, b)` | the factor, and `dense_vector<float>`s, all in Metal memory | `MPSMatrixSolveLU` |
| `cholesky_factor(A)` | `dense2D<float>` in Metal memory | a blocked factorization: `MPSMatrixDecompositionCholesky` on the diagonal blocks, `MPSMatrixSolveTriangular` and `MPSMatrixMultiplication` for the rest. With LAPACK linked, the host's `spotrf` below `cholesky_gpu_min_order` (see below) |
| `cholesky_solve(L, x, b)` | the factor, and `dense_vector<float>`s, all in Metal memory | `MPSMatrixSolveCholesky` |
| `row_max(A, r)`, `row_sum(A, r)`, `row_sum_squares(A, r)` | `dense2D<float>` and `dense_vector<float>`, all in Metal memory | MTL5's MSL kernel `srowreduce`: one threadgroup of 64 threads per row. A row longer than 8 * 1024 runs `srowreduce_split`: a threadgroup per block of 8 * 1024, then one per row to combine the blocks (#1174) |
| `row_softmax(X, Y)`, `row_softmax(X, Y, causal{offset})` | two `dense2D<float>`, all in Metal memory; `Y` may be `X` | MTL5's MSL kernel `srowsoftmax`: one threadgroup of 64 threads per row, in three passes (#1120). A row longer than 8 * 1024 runs `srowsoftmax_split`, each pass a dispatch over blocks of 8 * 1024, with each row's maximum and sum combined from its blocks' (#1174) |
| `row_layer_norm(X, gamma, beta, Y, eps)`, `row_rms_norm(X, gamma, Y, eps)` | two `dense2D<float>` and two `dense_vector<float>`, all in Metal memory; `Y` may be `X` | MTL5's MSL kernel `srownorm`: one threadgroup of 64 threads per row (#1121). A row longer than 8 * 1024 runs `srownorm_split`, each pass a dispatch over blocks of 8 * 1024, the overflow and underflow rescan included (#1174) |
| `epilogue(C, b, act[, R[, residual_op::mul]])`, `bias_add(C, b)`, `gelu(C[, form])`, `silu(C)`, `residual_add(C, R)`, `residual_mul(C, R)`, `glu(C, act, R)`, `attention_temperature(X, pos0, scale, floor_len)` | `dense2D<float>` `C` and `R` and a `dense_vector<float>` `b`, all in Metal memory | MTL5's MSL kernel `sepilogue`: one pass over `C` (#1122); the residual added or multiplied, and a per-row attention temperature applied last (#1137) |
| `mult_strided_batched(alpha, A, B, beta, C, batch[, op_a, op_b])`, `mult_batched(alpha, A, B, beta, C[, op_a, op_b])` | three `dense2D<float>` (or ranges of them) in Metal memory, any orientation | `MPSMatrixMultiplication`, one per product, all in one command buffer (#1119) |
| `mult(W, x, y)` for a block-quantized `block_matrix` `W` (mxint8, mxfp4, q8_0, q4_0, q5_0, q4_k, q6_k, f16 or bf16) | `W` and two `dense_vector<float>`, all in Metal memory | the MSL kernel `sblockgemv`: decodes each weight inside the kernel, one workgroup a row, 32 weights at a time (#1124) |
| `mult(W, X, Y)` for a block-quantized `block_matrix` `W` (mxint8, mxfp4, q8_0, q4_0, q5_0, q4_k, q6_k, f16 or bf16) | `W` and two `dense2D<float>` of either orientation, all in Metal memory | the MSL kernel `sblockgemm`: a 32 x 32 tile of `Y` per workgroup, its weights decoded into shared memory 32 steps of k at a time (#1124) |
| `gather_rows(W, tokens, Y)` for a block-quantized `block_matrix` `W` (mxint8, mxfp4, q8_0, q4_0, q5_0, q4_k, q6_k, f16 or bf16): an embedding lookup | `W` and a `dense2D<float>` `Y` of either orientation, all in Metal memory; `tokens` a host `std::span<const std::uint32_t>`, each checked against `W`'s rows | the MSL kernel `sblockgather`: one threadgroup a row of `Y`, each weight decoded as `sblockgemm` decodes it; the token ids are copied into a shared buffer (#1137) |
| `rope(X, head_dim, pos0, theta_scale[, freq_factors][, mode][, scaling])`: rotary position embedding, row `i` at position `pos0 + i`, both pair layouts and YaRN | `dense2D<float>` `X` and `freq_factors` a `dense_vector<float>`, all in Metal memory | the MSL kernel `srope`: one thread a pair, its angle built by repeated multiplication as the host builds it; the library compiles in safe math mode with the precise math functions, so `cos`, `sin` and `/` are precise (#1137) |
| `pixel_shuffle(X, grid_w, s, Y)`: the patch merge of vision encoders, each `s` × `s` block of a `grid_w`-wide grid of patch rows into one row of `s² n` | `dense2D<float>` `X` and `Y` in Metal memory | the MSL kernel `spixelshuffle`: one thread an element of `Y`, in `Y`'s storage order; a copy, bit for bit (#1148) |
| `add_rows(X, T, Y)`: `Y(i, :) = X(i, :) + T(i, :)`, the learned position embeddings of vision encoders, `T` a dense or block-quantized table of at least `X`'s rows | `dense2D<float>` `X`, `T` and `Y` in Metal memory; or a `block_matrix` `T` there | the MSL kernel `saddrows`: one thread an element of `Y`; for a block table `sblockaddrows`, one threadgroup a row, each weight decoded by `bg_weight` as `sblockgather` decodes it (#1148) |
| `self_attention(Q, K, V, head_dim, scale, O)`: bidirectional multi-head attention, every query over every key, as vision encoders compute it | `dense2D<float>` `Q`, `K`, `V` and `O` in Metal memory, in any orientation | the MSL kernel `sself_attention`: `sattention`'s body built for float `K` and `V`, one threadgroup of 128 a (row, head), `head_dim` at most 256 (#1148) |
| `kv_append(K, V, Kc, Vc, pos0)`: rows `pos0 ..` of a binary16 KV cache = `K` and `V`, rounded to nearest, ties to even | `dense2D<float>` `K` and `V`, and row-major `dense2D<std::uint16_t>` caches, all in Metal memory | the MSL kernel `skvappend`: one thread an element, the rounding in integer arithmetic (#1137) |
| `causal_attention(Q, Kc, Vc, head_dim, pos0, scale, O)`: grouped-query attention of row `i` over the cache rows `0 .. pos0 + i`, `q` and the probabilities rounded to binary16 as ggml rounds them | `dense2D<float>` `Q` and `O`, and row-major `dense2D<std::uint16_t>` caches, all in Metal memory; `head_dim` at most 256 | the MSL kernel `sattention`: one threadgroup of 128 a (row, head), in three passes (the maximum score, the sum of exponentials, then 128 positions at a time weighting V); the conversions in integer arithmetic, so subnormal halves are kept (#1137) |

- **Placement follows the operands.** A call whose operands are all in Metal memory (device or shared, mixed) runs on the GPU, with two exceptions, both under Factorizations: with LAPACK linked, `cholesky_factor` of a matrix of order below `cholesky_gpu_min_order` runs on the CPU; and a factorization that MPS reports as failed, or whose factor has a pivot the host would reject, is redone by the host routine. The dispatch trace counts these calls as `gemm_metal`, `gemv_metal`, `getrf_metal`, `getrs_metal`, `potrf_metal`, `potrs_metal` and `row_reduce_metal`, whichever processor finishes them. Only the LAPACK hand-off of `cholesky_factor` also counts as `potrf_metal_host`; a host routine redoing a failed factorization counts nothing extra.
- **Orientation is free.** MPS reads row-major matrices; a column-major operand is its stored transpose, and the backend passes MPS the transpose flags that give the right product.
- **Aliasing.** A result that shares a buffer with an operand is computed through a temporary, as the host kernels do.
- **Synchronous.** Each call waits for its command buffer, as phase 1 of the design promises. A call given a stream commits its command buffers and returns: see *Streams* below.
- **A long row in the row norms, softmax and reductions** (#1174). One threadgroup a row left most of the GPU idle: a layer norm of 2^25 took 640 ms on the M2. A row longer than 8 * 1024 now runs the `_split` kernels, a threadgroup per block, all passes in one compute encoder: 10.9 ms for that layer norm, 6.2 for the softmax, 1.7 for the row sum. On the M2, 8 * 1024 was the fastest block for one row of 2^14 to 2^25 and for 8 to 512 rows of 2^14 to 2^16, apart from 128 or 256 rows of 2^14 (at most 0.3 ms slower). `mtl5_metal_set_row_block` sets the block and `mtl5_metal_row_split_runs` counts the split runs, for tests.
- **The default accumulator only.** MPS does not form each entry as one reduction, so a call with a non-void `Accumulator` (mixed-precision reductions, #585) does not reach it. On operands in shared memory it takes the host routine. Operands in device memory have no such overload, so the call does not compile: copy them to host-accessible memory first.

## Streams

A `mtl::device::stream<mtl::runtime::metal>` (#1136) lets a sequence of operations wait once, at its end, as on CUDA and HIP:

```cpp
#include <mtl/mtl.hpp>
#include <mtl/interface/metal.hpp>

mtl::device::stream<mtl::runtime::metal> s;   // a command queue of its own
mtl::mult(W, X, Y, s);                        // commits, returns at once
mtl::row_rms_norm(Y, gamma, Z, eps, s);       // runs after the mult
s.wait();                                     // one synchronization
```

- **The operations that take one** are those of `include/mtl/device/stream.hpp`, as on CUDA: `mult` (gemm and gemv, dense or block-quantized), `row_softmax`, `row_layer_norm`, `row_rms_norm`, `epilogue`, `glu`, `bias_add`, `residual_add`, `residual_mul`, and `copy`.
- **A queue of its own.** A stream is an `MTLCommandQueue`. Inside a stream's scope the Metal layer (`src/mtl5_metal.mm`) commits each command buffer to that queue without waiting. Command buffers on one queue run in the order they were committed, so the operations run in order, and `wait()` waits for the last one and checks that none failed. `native_handle()` gives the queue, for the caller's own command buffers.
- **Order and access.** Until `wait()` returns, the host must not touch the operations' operands, and every operand must outlive it. `ready()` says whether `wait()` would return at once. A stream is used by one thread at a time.
- **Temporaries.** A command buffer retains the buffers it uses, so an operation's temporaries are released as it returns, and nothing waits for `wait()`: `pending_frees()` is always 0. No wait depends on another stream's work.
- **Copies.** A copy from host memory into device (private) memory copies the host bytes into a staging buffer at the call, so the host memory is free when the call returns, then blits them in order on the stream. A copy between a device-memory buffer and another buffer, device or shared, is a blit on the stream. A copy between two host-accessible spaces, such as host memory and shared memory, or two shared buffers, takes the host path: it waits for the stream, then copies at once. So does a copy to host memory, and a transfer of a range that is not a whole number of four-byte words, which goes through the host.
- **Factorizations** called inside a stream's scope, which the stream overloads never do, wait for the stream first: they read their pivots, diagonal and status on the host.
- **Errors.** An error in committing throws at the call. A failed command buffer throws `std::runtime_error` from `wait()`, or from a later call that waits for the stream, such as a copy to the host.
- **What still waits.** The overloads without a stream wait, as before, and the factorizations and solves have no stream overloads. An operation whose operands take the host path, such as a product with a host-memory operand, waits for the stream first, then runs on the host before the call returns.
- **Tests.** `test_metal_stream.cpp` runs the shared cases of `tests/unit/device/stream_cases.hpp`. Metal has no stream capture: the test counts the command buffers committed to the stream and to the shared queue (`mtl5_metal_stream_commits`, `mtl5_metal_shared_commits`). Its gate is a command buffer that waits on an `MTLSharedEvent`, which a thread signals when the test opens it. Metal has no fault to provoke, so it has no error test.

## Factorizations

`lu_factor` and `cholesky_factor` return what the host routines return, and leave the same factor in `A`:

- **The pivots are the host's convention,** which is also LAPACK's and MPS's: row `i` was interchanged with row `pivot[i]`. A factor and pivots from the GPU solve on the host, and the reverse.
- **Failures are the host's.** MPS reports that a factorization failed but not at which pivot. The backend factors out of place, from a device copy of `A`, and tests the factor's diagonal as the host does (zero or NaN for LU, not positive for Cholesky). On a failure, or a rejected pivot, the host routine factors that copy instead, so the return code (`k + 1` for the first bad pivot) and the contents of `A` are exactly the host's. The copy costs one extra `n x n` buffer during the call.
- **Orientation.** MPS reads row-major storage. A column-major LU is transposed into row-major scratch for MPS and its factor back (`MPSMatrixCopy`), and each solve transposes the factor the same way. A column-major Cholesky needs no transpose: `A` is symmetric, and the upper factor of its stored transpose is `L^T`, which lies exactly where `L` lies in `A`.
- **The other triangle.** The host Cholesky leaves the strictly upper triangle as it was, and so does this backend, as the CUDA, HIP and Vulkan backends do (#1104). The blocked update below overwrites it, so the backend copies it back from the device copy of `A` it factors from, one blit per row in the same command buffer. The tests check it.
- **Cholesky factors blocks** (#1036). On an Apple M2, `MPSMatrixDecompositionCholesky` on the whole matrix ran at 5.9 GFLOP/s at `n = 2048`, against 147 for MPS's LU and 2700 for its matrix multiply. So the backend uses MPS's Cholesky only for the 64-wide diagonal blocks (128-wide from `n = 4096`). `MPSMatrixSolveTriangular` forms each panel, and `MPSMatrixMultiplication` updates the trailing matrix, which holds nearly all the flops. All of it is encoded in one command buffer. Without LAPACK this ran at 112 GFLOP/s at `n = 2048` and 282 at 4096, in device memory. The update computes whole trailing blocks, which overwrites the strictly upper triangle; it is restored afterwards (above).
- **With LAPACK linked, small and medium orders run on the host.** Accelerate's `spotrf` beat the blocked GPU factorization on the M2 up to `n = 5120` (487 against 401 GFLOP/s), and lost from 6144 on (377 against 484). So below `interface::metal::cholesky_gpu_min_order`, 6144 by default, the backend copies `A` to the host, factors it there, and copies the factor back. The copies are a `memcpy` for shared memory and a blit for device memory. A program may set `cholesky_gpu_min_order` to suit its machine; the tests set it to 0 to reach the GPU path at small orders. The dispatch trace counts the hand-off as `potrf_metal_host`. `cholesky_solve` stays on MPS either way.
- **Aliasing.** A solve whose `x` shares a buffer with `b` or the factor goes through a temporary.
- **Size.** MPS numbers pivots with 32 bits, so a larger LU throws `std::length_error`. A non-square matrix in device memory throws `std::invalid_argument`. One in shared memory first meets the host routine's assertion, as a host matrix does, so an assertion-enabled build aborts.

## Precision: no FP64

Apple GPUs have no double precision, so `runtime::metal::supports<double>` is false and double operands never reach MPS.

- **In shared memory,** a `double` container is host-accessible, and operations take MTL5's host kernels.
- **In device memory,** the host cannot touch it, so an operation on it does not compile. Copy it to the host (`to_host`), or convert it to `float`.

## Testing

`tests/unit/metal/` checks the buffers, the copies, every orientation of `mult`, and LU and Cholesky (factors, pivots, solves and failures) against MTL5's host routines. `test_metal_row_split.cpp` runs the long-row cases of `tests/unit/device/row_split_cases.hpp`, which the Vulkan backend shares: the row norms, softmax and reductions with a small block, against the host's, in both orientations, in and out of place, with the causal mask and the rescan (#1174). A test skips itself on a machine without a Metal device, and fails instead when `MTL5_REQUIRE_METAL` is set.

GitHub's hosted macOS runners expose a paravirtual Metal device that MPS supports, so CI's `macOS ARM64 Metal` lane runs these tests on `macos-15` and `macos-26`. That device reports neither the Apple7 nor the Metal3 GPU family, so features gated on those families cannot be tested there.

## Not done yet

- **Several right-hand sides.** The MPS solves take a matrix of them; the MTL5 calls solve one vector at a time.
- **The other operations:** QR, eigenvalues and the SVD have no MPS kernel and would need MTL5's own.
