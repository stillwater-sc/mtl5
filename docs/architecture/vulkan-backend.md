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
| `mult(A, B, C)` | `dense2D<float>`, all in Vulkan memory | `src/vulkan/sgemm.comp`, or `src/vulkan/sgemm_staged.comp` when neither B's columns nor A's rows are adjacent in memory (see the kernels below). A product with one column or one row runs `src/vulkan/sgemv.comp` instead, in any orientation: 1.3 ms against 14 for 2048 x 2048 times one column on the Adreno 623 (#1139), and 0.9 ms against 14.5 for a column-major `A` (#1159). It does so only when the matrix and both vectors each fit one binding (`maxStorageBufferRange`, 128 MiB on the Adreno 623): sgemv binds each whole, so a larger one, such as an 8192 x 8192 float matrix there, stays on the gemm, which binds a block at a time. A product with 2 to 8 columns, or rows, runs `src/vulkan/sgemmfew.comp`, under the same binding condition (#1160): 3.4 to 7.2 ms against 14 to 15 at 2048. Read by `A`'s rows, it does so only from an inner index of 128 on (#1197) |
| `mult(A, x, y)` | `dense2D<float>` and `dense_vector<float>`, all in Vulkan memory | `src/vulkan/sgemv.comp`: one workgroup per row of a row-major `A`; for a column-major `A`, its `TRANSPOSED` variant, a workgroup per 64 rows, whose invocations each own a row and read along `A`'s stored rows (#1159): 27 ms to 0.9 ms at 2048 on the Adreno 623 |
| `row_max(A, r)`, `row_sum(A, r)`, `row_sum_squares(A, r)` | `dense2D<float>` and `dense_vector<float>`, all in Vulkan memory | `src/vulkan/srowreduce.comp`: one workgroup of 64 invocations per row, as in `sgemv.comp` (#1123). A row longer than 64 * 1024 runs `srowreduce_split.comp`: a workgroup per block of 64 * 1024, then one per row to combine the blocks (#1170) |
| `row_softmax(X, Y)`, `row_softmax(X, Y, causal{offset})` | two `dense2D<float>`, all in Vulkan memory; `Y` may be `X` | `src/vulkan/srowsoftmax.comp`: one workgroup of 64 invocations per row, in three passes (#1120). A row longer than 64 * 1024 runs `srowsoftmax_split.comp`, each pass as its own dispatch over blocks of 64 * 1024, with each row's maximum and sum combined from its blocks' (#1170) |
| `row_layer_norm(X, gamma, beta, Y, eps)`, `row_rms_norm(X, gamma, Y, eps)` | two `dense2D<float>` and two `dense_vector<float>`, all in Vulkan memory; `Y` may be `X` | `src/vulkan/srownorm.comp`: one workgroup of 64 invocations per row (#1121). A row longer than 64 * 1024 runs `srownorm_split.comp`, each pass as its own dispatch over blocks of 64 * 1024, the overflow and underflow rescan included (#1170) |
| `epilogue(C, b, act[, R[, residual_op::mul]])`, `bias_add(C, b)`, `gelu(C[, form])`, `silu(C)`, `residual_add(C, R)`, `residual_mul(C, R)`, `glu(C, act, R)`, `attention_temperature(X, pos0, scale, floor_len)` | `dense2D<float>` `C` and `R` and a `dense_vector<float>` `b`, all in Vulkan memory | `src/vulkan/sepilogue.comp`: one pass over `C` (#1122); the residual added or multiplied, and a per-row attention temperature applied last (#1137) |
| `mult_strided_batched(alpha, A, B, beta, C, batch[, op_a, op_b])`, `mult_batched(alpha, A, B, beta, C[, op_a, op_b])` | three `dense2D<float>` (or ranges of them) in Vulkan memory, any orientation | `sgemm.comp` per product, all recorded into as few submissions as the dispatch budget allows; a product with `alpha` other than 1, or `beta` other than 0 and 1, goes through one scratch block and `saxpy2d.comp` (#1119) |
| `mult(W, x, y)` for a block-quantized `block_matrix` `W` (mxint8, mxfp4, q8_0, q4_0, q5_0, q4_k, q6_k, f16 or bf16) | `W` and two `dense_vector<float>`, all in Vulkan memory | `src/vulkan/sblockgemv.comp`: decodes each weight inside the kernel, one workgroup a row in units of 32 weights (#1124). 32 invocations decode a unit together, one weight each, so they read neighbouring bytes (#1162): at 2048 on the Adreno 623, Q4_K went from 14.0 to 6.8 ms and Q8_0 from 5.7 to 3.2; the schemes gained 1.1 times (MXFP4) to 3.6 (F16) |
| `mult(W, X, Y)` for a block-quantized `block_matrix` `W` (mxint8, mxfp4, q8_0, q4_0, q5_0, q4_k, q6_k, f16 or bf16) | `W` and two `dense2D<float>` of either orientation, all in Vulkan memory | `src/vulkan/sblockgemm.comp`: a 32 x 32 tile of `Y` per workgroup, its weights decoded into shared memory 32 steps of k at a time; a long product is split into submissions within the dispatch budget (#1124). A `Y` of one column runs `sblockgemv.comp` instead, when `W`, `X` and `Y` each fit one binding and the inner index is at most 2^21, since one workgroup sums a row in one dispatch (#1162): 2.0 (Q4_K) to 3.4 (Q8_0) times faster than the tile at 2048 on the Adreno 623 |
| `gather_rows(W, tokens, Y)` for a block-quantized `block_matrix` `W` (mxint8, mxfp4, q8_0, q4_0, q5_0, q4_k, q6_k, f16 or bf16): an embedding lookup | `W` and a `dense2D<float>` `Y` of either orientation, all in Vulkan memory; `tokens` a host `std::span<const std::uint32_t>`, each checked against `W`'s rows | `src/vulkan/sblockgather.comp`: one workgroup a row of `Y`, each weight decoded as `sblockgemm.comp` decodes it; the token ids are copied into a staging buffer (#1137) |
| `rope(X, head_dim, pos0, theta_scale[, freq_factors][, mode][, scaling])`: rotary position embedding, row `i` at position `pos0 + i`, both pair layouts and YaRN | `dense2D<float>` `X` and `freq_factors` a `dense_vector<float>`, all in Vulkan memory | `src/vulkan/srope.comp`: one invocation a pair, its angle built by repeated multiplication as the host builds it; its own `sin` and `cos` (GLSL's are specified only on [-pi, pi]): a seven-part reduction by pi/2 below 2^20 and Payne and Hanek's above, within 1.6e-7 at any angle (#1137) |
| `pixel_shuffle(X, grid_w, s, Y)`: the patch merge of vision encoders, each `s` × `s` block of a `grid_w`-wide grid of patch rows into one row of `s² n` | `dense2D<float>` `X` and `Y` in Vulkan memory | `src/vulkan/spixelshuffle.comp`: one invocation an element of `Y`, in `Y`'s storage order; a copy, bit for bit (#1148) |
| `add_rows(X, T, Y)`: `Y(i, :) = X(i, :) + T(i, :)`, the learned position embeddings of vision encoders, `T` a dense or block-quantized table of at least `X`'s rows | `dense2D<float>` `X`, `T` and `Y` in Vulkan memory; or a `block_matrix` `T` there | `src/vulkan/saddrows.comp`: one invocation an element of `Y`; for a block table `sblockgather.comp` built with `ADD_ROWS`, one workgroup a row, decoding each weight as the row gather does (#1148) |
| `self_attention(Q, K, V, head_dim, scale, O)`: bidirectional multi-head attention, every query over every key, as vision encoders compute it | `dense2D<float>` `Q`, `K`, `V` and `O` in Vulkan memory, in any orientation | `src/vulkan/sattention.comp` built with `SELF`: one workgroup of 128 a (row, head), `head_dim` at most 256, a long call split into submissions within the dispatch budget (#1148) |
| `kv_append(K, V, Kc, Vc, pos0)`: rows `pos0 ..` of a binary16 KV cache = `K` and `V`, rounded to nearest, ties to even | `dense2D<float>` `K` and `V`, and row-major `dense2D<std::uint16_t>` caches, all in Vulkan memory | `src/vulkan/skvappend.comp`: one invocation an element; the caches bound as words of two halves, each half set with `atomicAnd` and `atomicOr` (#1137) |
| `causal_attention(Q, Kc, Vc, head_dim, pos0, scale, O)`: grouped-query attention of row `i` over the cache rows `0 .. pos0 + i`, `q` and the probabilities rounded to binary16 as ggml rounds them | `dense2D<float>` `Q` and `O`, and row-major `dense2D<std::uint16_t>` caches, all in Vulkan memory; `head_dim` at most 256 | `src/vulkan/sattention.comp`: one workgroup of 128 a (row, head), in three passes (the maximum score, the sum of exponentials, then 128 positions at a time weighting V); the conversions in integer arithmetic, so no 16-bit storage feature is needed (#1137) |
| `lu_factor(A, pivot)`, `cholesky_factor(A)` | `dense2D<float>` in Vulkan memory | blocked: the host factors each panel, the GPU does the rest (see the factorizations below). With LAPACK linked, the host factors orders below `lu_gpu_min_order` and `cholesky_gpu_min_order`, by default every order |
| `lu_solve`, `cholesky_solve` | the factor or a vector in Vulkan device memory | the host routine on host copies, with `x` copied back. In shared memory alone the host solves in place |

- **`float` only.** The shaders compute in `float`, and most Adreno GPUs have no FP64, so `supports<double>` is false. A `double` (or custom-typed) container in shared memory takes the host routines; in device memory it does not compile. A non-default `Accumulator` (#585) never reaches the GPU either.
- **Placement follows the operands.** If every operand is in Vulkan device or shared memory, in any mix, the call runs on the GPU. A pinned operand keeps the call off the GPU. The dispatch trace counts `gemm_vulkan`, `gemv_vulkan` and `row_reduce_vulkan`, and for the factorizations `getrf_vulkan`, `potrf_vulkan`, `getrf_vulkan_host` and `potrf_vulkan_host` (handed to host LAPACK), `getrs_vulkan` and `potrs_vulkan`.
- **Orientation is free.** Each shader addresses its operands by an element offset and a row and a column stride, so every mix of row-major and column-major operands runs without a transposed copy.
- **Synchronous.** Each call submits its work and waits for it, as phase 1 of the design promises, and reports a Vulkan failure as `std::runtime_error`. One mutex serializes the backend's queue, so calls from several threads are safe but do not overlap.
- **Aliasing.** A product whose result shares memory with an operand goes through a temporary.
- **A failed factorization is the host's.** The factorizations work on `A` in place and keep a device copy of the input. A pivot that is zero or NaN (LU), or a diagonal entry that is not positive (Cholesky), stops the GPU, and the host routine factors the copy, so the return code and the contents of `A` are exactly the host's. The pivots follow the host's convention, which is also LAPACK's.

### The kernels

- **`sgemm`:** two shaders with one tile. A workgroup of 16 × 8 = 128 invocations, the most Vulkan guarantees on every device, computes a 64 × 128 tile of `C`. Each invocation keeps an 8 × 8 block of `C` in registers, so each step of the inner index loads 8 elements of `A` and 8 of `B` for 64 multiply-adds. Each element sums its products in the order of the inner index.
  - **`sgemm.comp`** reads `A` and `B` straight from their buffers, with no shared memory. It is the fast one when `B`'s columns are adjacent in memory: the 16 invocations of a row then read 16 adjacent elements of `B`. Each invocation keeps one offset and one step for its rows of `A` and for its columns of `B`, where an offset for each took 16 more registers; a row or column past the edge of `C` reads at most the operand's last element. That ran about 8% faster on the Adreno (below).
  - **`sgemm_staged.comp`** stages 8 steps of `B` at a time in shared memory, loaded along whichever of its dimensions is adjacent. It runs only when `B`'s columns are not adjacent and `A`'s rows are not either.
  - **The choice:** a product whose `B` has adjacent columns runs `sgemm.comp`. One whose `A` has adjacent rows instead is computed as `Cᵀ = Bᵀ Aᵀ`, which has that form, and the shader writes `C` through its transposed strides. The rest run `sgemm_staged.comp`. `mtl5_vulkan_sgemm_staged_submissions` counts those, for tests.
  - **Three builds of each:** as is, with `C` `writeonly`; with `ACCUMULATE`, where each sum starts from the value in `C`, for the later parts of a long inner index; and with `UPDATE`, `C += A B` with the sums formed from 0 and added to `C` at the end, as BLAS's `sgemm` with `beta = 1` rounds, for the factorizations' trailing updates: about 50 GFLOP/s on such an update, where `ACCUMULATE` ran at 45.
  - **`C` is read through a second binding.** The two builds that read `C` take it from binding 3, the same buffer bound `readonly`, and write it through binding 2, still `writeonly`. Read and written through one read-write binding, the Adreno ran them at 24 to 26 GFLOP/s, against 57 for the plain build. SPIR-V lets a compiler assume that two variables without the `Aliased` decoration do not overlap, and GLSL cannot say `Aliased`, so the backend adds it to both variables when it loads those builds; it cost nothing on the Adreno.
  - **Split along the inner index** (#1222). A product whose `C` has fewer 64 × 128 tiles than a target, 4 by default, would leave most of the GPU idle, each of its few workgroups looping over all of k. It runs instead as `sgemm.comp` built with `SPLIT`: k is cut into slices, a slice per layer of workgroups in one dispatch, each writing its partial product to a scratch block, and `src/vulkan/sgemm_sum.comp` adds the slices into `C` in the order of the inner index. There are enough slices to make the tiles times the slices about the target, each, the last included, at least 64 steps of k, so a slice outweighs its share of the sum. The sums are rounded in another order than the whole product's, so the result can differ from it in the last bits. Only the plain build splits: a product that accumulates into `C`, is staged, or is already split into parts or blocks by the dispatch budget runs whole. So does one whose sum would need more workgroups than the device allows (`maxComputeWorkGroupCount`; the sum takes one per 16 × 8 of `C`). So does a product on a stream, or inside a factorization or batch, since the scratch is the context's, kept from one call to the next (allocating it per call cost 0.5 to 1.4 ms on the Adreno, more than the split saved). `mtl5_vulkan_set_split_k` sets the target (0 turns the split off), `mtl5_vulkan_set_split_min_steps` the least steps a slice takes, and `mtl5_vulkan_sgemm_split_runs` counts the split products and `mtl5_vulkan_sgemm_split_last_slices` gives the last one's slices, for tests and measurements.
  - **What it gains on the Adreno 623,** for 128 × 1024 × 128 with its operands in device memory (two tiles, so two slices), median µs a call, in four rounds of 300 calls (2027-01-01):

    | | whole | split |
    |---|---:|---:|
    | fence polled for up to 2 ms (the default, below) | 1,250 to 1,410 | 670 to 1,010 |
    | blocking wait only | 1,840 to 2,060 | 810 to 2,500 |

    Its GPU time, from timestamps, halves: 0.94 ms whole, 0.51 in two slices. More slices did not help: 0.52 ms in 4, 0.56 in 8, 0.63 in 16. Without the poll, the wall time is dominated by the wait (below), and the split's gain comes and goes from one round to the next.
- **`sgemv`:** one workgroup of 64 invocations computes one element of `y`. Each invocation sums a strided share of the row, and the partial sums are added as a tree.
- **`sgemmfew`** (#1160): `C = A B` for a `B` of up to 8 columns, reading `A` once and keeping 8 sums per row, where the gemm's 64 × 128 tile would compute 128 columns to keep a few. A few rows run as `Cᵀ = Bᵀ Aᵀ`.
  - **By rows,** for an `A` with adjacent rows: a workgroup of 64 invocations computes 4 rows of `C`, each invocation a strided share of them, added as a tree. With one row per workgroup, as in `sgemv`, each workgroup read all of `B`, and 8 columns took 24 ms at 2048, longer than the gemm.
  - **`TRANSPOSED`,** for an `A` with adjacent columns: a workgroup computes 64 rows, one per invocation, as `sgemv`'s variant does.
  - **A long inner index runs by rows** in both shaders, past 2^19: each invocation of a `TRANSPOSED` variant sums half of it for one row, so 2 rows and k = 2^24, which fit one binding, would have been one dispatch of about 3 s on the Adreno, past the second after which its driver loses the device. By rows, that product takes 212 ms; at 2^19, `TRANSPOSED` takes 95. `mtl5_vulkan_transposed_submissions` counts the variants' dispatches, for tests.
  - **A short inner index runs the gemm, by rows** (#1197). A workgroup of the default variant computes 4 rows of `C` whatever `k` is, so below about 128 its time is the workgroup's own, about 1.45 µs each on the Adreno from k = 4 to 64. The tall product of the #1104 test, 4,194,305 × 4 times 4 × 4, was one dispatch of about 1.5 s, past the second after which the driver loses the device; the gemm takes 2 submissions of 53 ms. So `mtl5_vulkan_sgemm` runs the gemm when the default variant would see `k` below 128, unless the gemm's tiles across would exceed the device's workgroups in x, which `sgemmfew`'s two-dimensional grid does not; `mtl5_vulkan_set_few_min_inner` changes that, for tests and measurements. From 128 on, the longest dispatch one binding allows, a 128 MiB `A`, took 107 ms. The `TRANSPOSED` variant computes 64 rows a workgroup and runs at any `k`.
  - **By rows, in blocks within the dispatch budget** (#1197), each its own dispatch, as the gemm's rows are: where the gemm cannot run a product, a short `k` still runs here. A workgroup counts as 2 × 64 × (k + 650) FLOPs, fitted to its time on the Adreno, about 1.45 µs + 1.9 ns k: at the default budget a block takes about 70 ms there, 69 at k = 4 and 61 at 4096. 2 rows times a column-major `B` of 65535 × 128 + 1 columns, which the gemm cannot run (65536 tiles across), took about 3 s in one dispatch and lost the device. The `TRANSPOSED` variant runs in one: the longest dispatch one binding allows took 70 ms.

    | `A` of 64 MiB, ms, Adreno 623 | k = 4 | 16 | 64 | 128 | 256 | 1024 |
    |---|---:|---:|---:|---:|---:|---:|
    | `A` row-major, 4 columns, `sgemmfew` | device lost | 383 | 97 | | 28 | 12.7 |
    | `A` row-major, 4 columns, gemm | 106 | 61 | 50 | | 51 | 53 |
    | `A` row-major, 2 / 8 columns, `sgemmfew` | | | 97 / 101 | 50 / 53 | 28 / 33 | |
    | `A` row-major, 2 / 8 columns, gemm | | | 50 / 50 | 49 / 52 | 50 / 54 | |
    | `A` column-major, 4 columns, `sgemmfew` (`TRANSPOSED`) | 31 | 20 | 14 | | 14 | 20 |
    | `A` column-major, 4 columns, gemm | 115 | 69 | 58 | | 55 | 55 |

  - **8 sums always:** both compute 8 columns whatever `n` is, reading `B`'s last column again for the missing ones. With a loop bounded by `n`, the sums apparently left the registers on the Adreno: the `TRANSPOSED` variant took 6.6 ms for 8 columns at 2048, where it now takes 3.9.
  - **The bound:** `mtl5_vulkan_sgemm` routes a product whose fewer dimension is at most 8, one dispatch for each group of up to 8 columns and each block of rows (by rows, blocks within the dispatch budget, above). `mtl5_vulkan_set_few_columns` changes the bound, for tests and measurements; wider products run in groups of 8 columns. `mtl5_vulkan_sgemmfew_submissions` counts the dispatches.
  - **Adreno 623, best of 11, ms:**

    | product, columns (or rows) | 2 | 4 | 8 | 12 | 16 |
    |---|---:|---:|---:|---:|---:|
    | 2048, `A` row-major, `sgemmfew` | 3.4 | 3.6 | 7.2 | 14.9 | 15.2 |
    | 2048, `A` row-major, gemm | 14.4 | 14.7 | 15.1 | 15.2 | 15.2 |
    | 2048, `A` column-major, `sgemmfew` | 3.5 | 3.9 | 3.9 | 7.5 | 7.8 |
    | 2048, `A` column-major, gemm | 14.4 | 14.5 | 14.4 | 14.4 | 14.5 |
    | 2048, a few rows times a row-major `W`, `sgemmfew` | 3.5 | 4.0 | 4.0 | 7.9 | 8.0 |
    | 2048, a few rows times a row-major `W`, gemm | 7.5 | 7.5 | 7.6 | 7.9 | 8.0 |
    | 4096, `A` row-major, `sgemmfew` | 9.5 | 10.7 | 26.6 | 53.5 | 54.9 |
    | 4096, `A` row-major, gemm | 55.7 | 56.5 | 57.8 | 57.9 | 57.8 |

    At 768, 8 columns took 0.9 to 1.8 ms against 3.0 to 3.6 for the gemm, but at 12 the gemm won by rows, 3.6 ms against 5.3: hence the bound of 8.
- **Speed of `sgemm`,** on the Adreno 623 (issue 1022, second part and later). The first shader, with a 16 × 16 tile and two elements of `C` per invocation, ran at about 17 GFLOP/s. A standalone harness timed variants at n = 1024 with all operands row-major:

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
  - **Tuned further on 2026-12-07,** with a standalone harness timing a dispatch by GPU timestamps, all operands row-major, n = 2048 unless noted:

    | variant of `sgemm.comp` | GFLOP/s | registers (vec4), waves |
    |---|---:|---|
    | as it was | 69 to 72 | 32, 4 |
    | `A` and `B` read as texel buffers (`texelFetch`) | 71 | |
    | running offsets in place of `l * a_cs`, `l * b_rs` | 66 | |
    | the next step's operands loaded before this step's products | 45 | 48, 2 |
    | one offset and one step for the rows and the columns (now `sgemm.comp`) | 75 to 77 | 32, 4 |
    | the same, with `B` read as `vec4`, four adjacent columns | 64 | 32, 4 |
    | the same, 16 × 8 invocations of 8 × 4, or 16 × 16 of 4 × 8 | 66 to 68 | 16, 8 |
    | the same, 8 × 12 or 12 × 8 per invocation | 44 | 48, 2 |
    | the same, other workgroup shapes of 8 × 8 per invocation | 61 to 74 | 32, 4 |

    - **Mesa's compiler already reads storage buffers through the texture path** (`isam`), which is why texel buffers changed nothing.
    - **Registers set the waves:** 32 vec4 registers allow 4 waves, 48 allow 2, 16 allow 8. Loading ahead or a bigger block per invocation costs waves faster than it saves loads.
    - **More waves did not help either:** with 8 waves and a 4 × 8 block, each step reads 12 elements for 32 products, against 16 for 64, and it ran slower. Whatever bounds it, latency, the texture cache's bandwidth, or both, every variant without shared memory landed between 61 and 77 GFLOP/s.
    - **In LU's trailing updates** (the `UPDATE` build) the gain was smaller: their GPU time at n = 4096 went from 761 to 727 ms.
  - **Through `mult`,** `mtl5_bench`'s `accel` area on device memory: 64 GFLOP/s at n = 1024 and 66 at 2048, against 17.6 and 17.4 before. The board's four Cortex-A78C cores reach 120 and 123 at those sizes with OpenBLAS (the backends page's host row), so the CPU is still the faster one for `sgemm`.
- **`sgemv`** is a first version, written for correctness and every orientation.

### The factorizations

`lu_factor` and `cholesky_factor` are blocked and right-looking, in panels of 128 columns (`mtl5_vulkan_sgetrf` and `mtl5_vulkan_spotrf` in `src/mtl5_vulkan.cpp`). The host does the narrow, sequential work: pivot searches and many small steps, which a GPU runs at a submission per step. The GPU does the products, which are most of the FLOPs.

- **Panels move through cached scratch.** The GPU copies each panel (`saxpy2d.comp`, an exact copy) into a mapped scratch buffer, where the host factors it, and copies it back. On the Adreno every memory type is host-visible, and A's device memory is the uncached one, which the CPU reads at about 230 MB/s: reading the panels in place took 37 ms of LU's 330 at n = 2048. The scratch buffer takes the memory a staging buffer does, which is cached there, and the allocation slot kept for one, as the panel transfers did before. The copy also serves a discrete GPU, whose device memory the host cannot map, and either order of A. Device memory's own policy is unchanged.
- **Usually one or two submissions per panel.** A recorder in the runtime puts a panel's dispatches, each followed by a barrier, into one command buffer, where each was its own submission and wait (about 0.35 ms each on the Adreno, dozens per panel). A submission also ends where the sgemm work in it would pass the dispatch budget (see the limits below), so either phase of the look-ahead can take several. The budget counts only sgemm's work: a submission also carries the panel's copies, row interchanges and triangular solves, which are small beside its update, so it can run somewhat longer than one standalone sgemm submission.
- **Look-ahead.** The first phase of a panel ends with the next panel's columns updated and copied to the host, and the host waits for it. The second, the rest of the update, runs while the host factors the next panel. On the Adreno the host's panel took about as long as the GPU's update.

For each panel:

- **LU:**
  1. **The host factors the panel** (rows k to n), with partial pivoting, recursively: each half of the panel's columns is factored and applied to the other half as a small triangular solve and product. The panel then stays in cache, where a column at a time sweeps all of it once per column. Except for the first, it does so while the GPU finishes the previous panel's update.
  2. **`srowperm.comp`** makes the panel's interchanges in the other columns, in one pass per range of columns: their net effect permutes at most 256 rows, which each workgroup moves through shared memory, 8 columns at a time. The next panel's columns are done in the first phase, which the host waits for; the columns left of the panel and right of the next one in the second. The last panel's are all done at once.
  3. **The block row,** U12 = L11⁻¹ A12, by forward substitution in place (`strsm.comp`): the next panel's columns in the first phase, the others in the second. Not as a product with L11's inverse, which can lose all accuracy where the substitution does not: with L11 = [[1, 0, 0], [−1, 1, 0], [−1, −1, 1]], which partial pivoting allows, and a column [2²³, 1, −2²⁴], the inverse rounds the last entry of U to 0 instead of 1.
  4. **The trailing update,** A22 += (−L21) U12: sgemm's `UPDATE` build, with −L21 copied from the host's panel to scratch, where its rows are adjacent. The next panel's columns first, then that panel to the host; the rest in the second phase.
- **Cholesky:**
  1. **The host factors the diagonal block,** L11, in the order of MTL5's host routine (`tag::subtract_sum`): each sum of products is formed, then subtracted, so a diagonal entry that should fail is not rounded to a positive one. Except for the first, it does so while the GPU finishes the previous panel's update.
  2. **The block column,** L21 = A21 L11⁻ᵀ, by forward substitution in place, as L11 L21ᵀ = A21ᵀ (`strsm.comp` on a transposed view). `saxpy2d.comp` then writes W = −L21 and L21ᵀ to scratch, where their elements are adjacent.
  3. **The trailing update,** A22 += W L21ᵀ, in up to 4 blocks of rows, each from A22's first column through its own diagonal block: 1 + 1/blocks times the work of the lower triangle, where the whole square would be twice. With L21ᵀ's columns adjacent, the update runs `sgemm.comp`. The first block, which always covers the next diagonal block, ends the first phase, and that block goes to the host; the others are the second.
  4. **The upper triangle** is overwritten by those blocks, so it is copied back at the end from the input's copy (`saxpy2d.comp`, above the diagonal, a plain load and store), and the factorization leaves it as it was, as the host's does.

**Speed** on the Adreno 623, `mtl5_bench`'s `accel` area, in device memory, GFLOP/s:

| | n = 1024 | 2048 | 4096 |
|---|---:|---:|---:|
| LU on the GPU | 12.5 | 23.5 | 36.0 |
| LU on the GPU, before batching and look-ahead | 7.1 | 17.4 | 31.1 |
| LU, MTL5's generic host routine | 5.2 | 4.3 | 3.9 |
| LU, OpenBLAS on the four Cortex-A78C cores | 25.3 | 33.3 | 41.0 |
| Cholesky on the GPU | 8.9 | 15.5 | 26.3 |
| Cholesky on the GPU, before batching and look-ahead | 4.1 | 12.3 | 20.6 |
| Cholesky, MTL5's generic host routine | 2.3 | 2.3 | 2.2 |
| Cholesky, OpenBLAS | 20.7 | 29.9 | 40.5 |

The GPU rows and OpenBLAS's come from one run (2026-12-05). An earlier run measured OpenBLAS's Cholesky at 32.2 / 40.8 / 50.7; the generic routines are from that run.

- **Where LU's time goes now:** the GPU is the bound from n = 2048 up. Timers around the host's waits, per factorization (2026-12-06, a random matrix):

  | n | LU | the host's panels | the host waits for a second phase | the host waits for a first phase |
  |---|---:|---:|---:|---:|
  | 1024 | 45 ms | 15 ms | 3 ms | 14 ms |
  | 2048 | 205 ms | 67 ms | 58 ms | 53 ms |
  | 4096 | 1180 ms | 253 ms | 645 ms | 191 ms |

  - **After each panel the host waits for the GPU:** its second phase, the trailing update, is still running. A faster panel would gain nothing from n = 2048 up, and at n = 1024 at most the 11 ms the panels add.
  - **The first phases,** which the host must wait for, are about a quarter of the run.
  - **An earlier count** (2026-12-05) put the panels on the critical path at n = 2048. It timed the panels but not the waits after them.
  - **Cholesky's host work is small,** so its time is the GPU's.
- **Against OpenBLAS the GPU does not win** at any order the 128 MiB buffers allow (n ≤ 5792), though LU comes within 12% at n = 4096. So with LAPACK linked, `lu_gpu_min_order` and `cholesky_gpu_min_order` default to the largest `std::size_t`, and the host factors. A program on a GPU that wins sets them to the order where it does. `mtl5_bench` sets them to 0, so its device rows time the GPU in a LAPACK build too.
- **Without LAPACK the GPU always factors.** Below n = 512 the two are within a few milliseconds of each other, and a matrix of one panel (n ≤ 128) is factored on the host in any case; the GPU path's fixed cost shows most in Cholesky at n = 128, 1.4 ms against the host's 0.4. From n = 512 the GPU is faster, and at n = 2048 and 4096 4 to 10 times faster.
- **What batching and look-ahead took:** the panels' reads from uncached memory, about 0.35 ms per submission, and the host's panel and the GPU's update one after the other. Moving U12's substitution for the columns past the next panel into the second phase gained little: the GPU was then the bound.
- **What it took, at n = 2048:** the first version ran LU at 11 GFLOP/s and Cholesky at 4. The read-write binding of `C` halved the update's speed (above); a column-at-a-time panel spent 260 ms on the host where the recursive one spends about 100; a sequential swap shader took 5 ms per panel; and a Cholesky update by many blocks of rows took two submissions and a masked add per block. `strsm.comp` first solved one column per invocation, reading the solved elements back through `B`'s read-write binding, which halved both factorizations again; it now gives each row an invocation, which keeps its row of 16 columns in registers, and adds the products in the same order.
- **A matrix the shaders cannot bind,** a matrix whose range is larger than `maxStorageBufferRange`, is found before the GPU changes it, and the host routine factors it, as it did before this backend factored. `mtl5_vulkan_inject_fault(3)` stands in for one, for tests.
- **Near the edge of definiteness, blocked differs from unblocked.** Within a panel the host forms each sum and then subtracts it, as MTL5's host routine does, but across panels each panel's update is subtracted in turn. A matrix whose last pivot is within rounding of 0 can then pass on the GPU where the unblocked host routine rejects it, or the reverse, as with LAPACK's blocked `spotrf`. Such a matrix is singular at `float` precision either way.
- **The panel width** is 128, the fastest overall: with 64, LU at n = 4096 ran at 16 GFLOP/s, and with 96 at 22, where Cholesky was within the run-to-run spread. `mtl5_vulkan_set_factor_block` changes it, for tests, up to 128, the most `srowperm.comp` allows.

### Limits

- **Operand size.** Each binding covers the operand's own range, from its offset rounded down to `minStorageBufferOffsetAlignment`, and the shader's offset is made relative to it (#1104). So an operand larger than the device's `maxStorageBufferRange` cannot be used, 128 MiB on the Adreno 623, a 5792 × 5792 `float` matrix, and such a call throws `std::runtime_error`; but a small operand at an offset in a larger buffer can. Each submission of a blocked `mult` binds only its block's rows. Before #1104 the whole buffer was bound, and a small matrix in a 200 MB buffer was refused.
- **32-bit indices.** Sizes and offsets are passed to the shaders as 32-bit integers, which that limit already bounds.
- **Long GPU jobs.** A GPU driver resets a job that runs too long: on the Adreno 623 under the `msm` driver, one dispatch of about a second loses the device (n = 1792 `sgemm` took 0.91 s and passed, n = 2048 at 1.4 s did not). So `sgemm` splits a product into submissions that aim at 4 GFLOP each, about 70 ms there when the tiles fill the GPU, and 0.15 to 0.25 s for a single tile. The smallest submission, one row of tiles and one step of k, can exceed that: for a product more than about 31 million columns wide, which the buffer limit below allows only for k = 1 (128 MiB holds 33.5 million floats). The device must still accept that many workgroups (`maxComputeWorkGroupCount`); a product that needs more is refused with `std::runtime_error`.
  - **The work is counted as the shader does it.** Every invocation of a 64 × 128 tile runs all its steps of the inner index, even past the edge of `C`, so a row of tiles costs 2 · 64 · (w rounded up to 128) FLOPs per step, where w is the width of the product the shader writes: C's columns, or C's rows when it writes Cᵀ (a column-major C, or the transposed form above). A 1 × k times k × 1 product is one workgroup running k steps, about 0.6 µs each on the Adreno: k = 2²² (4,194,304) would be one job of about 2.5 s.
  - **Blocks of rows** in whole tiles, as many as fit the budget, shared out evenly so the last block is not a sliver.
  - **Parts of the inner index** when one row of tiles is already over the budget: k is split into the fewest equal parts that fit. Each part after the first runs the shader built with `ACCUMULATE`, which starts each sum from the value in `C`, so the products are added in the same order and the result has the same bits as from one submission. The common case keeps its `writeonly` `C`, which was about 5% faster.
  - `mtl5_vulkan_set_dispatch_budget` changes the budget and `mtl5_vulkan_sgemm_submissions` counts the submissions, for tests.
  - **A long row in the row norms, softmax and reductions** (#1170). Their shaders give a row to one workgroup, which on the Adreno costs about 30 ns an element for the layer norm: a row of 2^25 took about a second, and lost the device in 3 to 8 of 10 test runs. A row longer than 64 * 1024 now runs the `_split` shaders, a workgroup per block of 64 * 1024 and each pass its own dispatch: 86 ms for that layer norm, 47 for the softmax, 8.5 for the row sum. Their passes read the input through a read-only binding, which on the Adreno was several times faster than a read-write one. `mtl5_vulkan_set_row_block` sets the block and `mtl5_vulkan_row_split_runs` counts the split runs, for tests.
- **Allocations.** Each container is one Vulkan memory allocation. The device caps how many may be live (`maxMemoryAllocationCount`), and the backend keeps the last one for its staging transfers. When a heap runs out, the next compatible memory type is tried. Running out raises `std::bad_alloc`; a backend that cannot run raises `std::runtime_error` with Vulkan's message.
- **Alignment.** The host addresses shared memory through `vkMapMemory`, whose pointer Vulkan aligns to at least 64 bytes, so shared memory holds types aligned to 64 bytes or less. Device memory has no such limit.

### When the GPU fails

- **Memory that runs out** raises `std::bad_alloc`: Vulkan's out-of-memory results, the allocation count, or a heap too small. The backend keeps working.
- **Any other failed Vulkan call** raises `std::runtime_error` from the MTL5 call that made it, with Vulkan's message. The backend keeps working, unless the device was lost.
- **A lost device** disables the backend: later calls raise `std::runtime_error`, and so does host access to shared memory, whose contents Vulkan no longer guarantees. Pointers taken before the loss must not be used. Containers can still be destroyed, since Vulkan treats a lost device's resources as no longer in use.
- **Waiting for submitted work.** Every call without a stream is synchronous: when it returns, the GPU no longer touches its buffers. If waiting for the work fails, other than by losing the device, the wait is retried, and then the whole device is waited for. If either wait succeeds, the call returns normally.
  - **The fence is polled first** (#1222), for up to 2 ms, before the blocking `vkWaitForFences`. On the Adreno 623 under Turnip, the blocking wait returned about 0.8 ms after a short submission finished, and was bimodal: a tiny product took 0.09 ms at the 10th percentile and 0.94 at the 90th. That is longer than a small product's GPU time: 128 × 1024 × 128 waited 1.76 ms for 0.94 ms of work. Polling returns within microseconds of the fence, and with the host busy the GPU also ran the product faster. The poll keeps one core busy for up to 2 ms of each synchronous wait, then blocks as before. `mtl5_vulkan_set_fence_poll(microseconds)` changes it, 0 to block at once, and returns the previous value. If neither does, the process aborts with a message rather than hand the caller shared memory the GPU might still write; this is the one failure a caller cannot catch. A factorization, which lets some submissions run while the host works, waits for all of them before it returns, on failure too.
- **A borrowed result.** A result in a memory space that does not allocate (caller-owned buffers) works as any other: when it overlaps an operand, the product goes through a temporary in Vulkan device memory and is copied back.

### Profiling

`runtime::vulkan_profile` (in `vulkan_runtime.hpp`) times where a call's time goes. Profiling is off by default, and costs nothing then.

- **Turning it on:** `start()` clears the totals and turns it on, `stop()` turns it off, and `read()` returns the totals in milliseconds. The C functions under it are `mtl5_vulkan_profile` and `mtl5_vulkan_profile_read`.
- **The GPU's time in each dispatch,** from two timestamps, totalled by shader and by phase:
  - The first timestamp is written when the commands before the dispatch are done. A full barrier separates them, so that is when the dispatch can start. The second is written when it is done.
  - The time the GPU waits for the host is in no dispatch.
  - The phases: `call`, a dispatch of its own (`mult`); and in a factorization, `lead` (the first panel's copy to the host), `first` (each panel's first phase, which the host waits for), `second` (the rest of the update, while the host factors the next panel) and `tail` (Cholesky's restoring of the upper triangle).
- **The host's time in a factorization:** its panels, its waits after each first phase and after each panel, its other waits, and the whole factorization in the backend.
- **The cost:** on the Adreno 623 the factorizations ran within their run-to-run spread with it on.
- **A device whose compute queue writes no timestamps** cannot turn it on: `supported()` is false there, and `start()` throws `std::runtime_error`.
- **`examples/vulkan/vulkan_profile.cpp`** factors random matrices and prints the tables. It is built with `-DMTL5_WITH_VULKAN=ON -DMTL5_BUILD_EXAMPLES=ON` as `example_vulkan_profile`. Its arguments: `[lu|cholesky|both] [n ...]`.

LU on the Adreno 623 (2026-12-06), ms per factorization:

| | n = 2048 | n = 4096 |
|---|---:|---:|
| **first phases, GPU** | **35** | **138** |
| `srowperm.comp` (the interchanges) | 16 | 68 |
| `sgemm`, the next panel's columns | 11 | 43 |
| `saxpy2d.comp` (the panel copies, -L21) | 6 | 22 |
| `strsm.comp` | 3 | 5 |
| **the host's wait after a first phase** | **59** | **191** |
| **second phases, GPU** | **100** | **828** |
| `sgemm` | 85 | 762 |
| `strsm.comp` | 15 | 66 |
| **the host's panels** | **72** | **221** |
| **the host's wait after a panel** | **52** | **665** |
| **the call, with the C++ side's copy of the input** | **219** | **1183** |

- **The second phase is the bound,** as the host's waits showed: its GPU time exceeds the panel's, and the host waits for the difference.
- **The interchanges were half the first phase.** `srowperm.comp` took 1 to 2 ms per panel. It moved the panel's rows in all n columns, where only the next panel's columns are needed before the host can go on. It now does those first and the rest in the second phase (below).
- **The host waits about 1.5 ms longer per panel** than the first phase's dispatches take: 24 ms in all at n = 2048, 53 at 4096. That is the submission, the wait, and whatever the GPU does between dispatches.
- **Cholesky at n = 4096:** its first phases take 179 ms on the GPU, 85 of them in `strsm.comp`, and the host waits 232 ms for them. Its second phases take 446 ms, all `sgemm`.

With the interchanges split between the phases and the faster `sgemm.comp` (2026-12-07), LU at n = 4096:

| | before | after |
|---|---:|---:|
| **first phases, GPU** | **138** | **71** |
| `srowperm.comp` | 68 | 3.5 |
| **the host's wait after a first phase** | **191** | **131** |
| **second phases, GPU** | **828** | **858** |
| `sgemm` | 762 | 727 |
| `srowperm.comp` | – | 65 |
| `strsm.comp` | 66 | 66 |
| **the host's wait after a panel** | **665** | **699** |
| **the call** | **1177 to 1196** | **1146 to 1167** |

- **The call is about 3% faster** at n = 4096, alternating runs of each build. At n = 2048 the two were within their run-to-run spread.
- **The split alone gained nothing:** the interchanges' 65 ms moved into the second phase, which is the bound. The gain is `sgemm.comp`'s, and the split makes a faster second phase count in full: the host now waits 131 ms for first phases where it waited 191.
- **`srowperm.comp` moves about 4 GB/s:** 31 panels of 256 rows by 4096 columns, read and written, in 65 ms. Workgroups of 16 columns ran 4 times slower (16 KiB of shared memory each), and of 4 columns 1.4 times slower.

**A faster `strsm.comp`** (2026-12-09, issue 1088). The substitution now reads L eight elements of a row at a time, ahead of the steps that use them, where it loaded one in every step; alternates the row it shares between two buffers, so a step needs one barrier, not two; and holds its 16 columns as four `vec4`s. The sums are formed in the same order. One panel's solve (kb = 128, w = 2048) in a standalone harness, ms:

| | Turnip | Qualcomm's driver |
|---|---:|---:|
| B laid out as for LU, before | 2.39 | 3.19 |
| B laid out as for LU, after | 1.80 | 2.10 |
| B laid out as for Cholesky (a transposed view), before | 2.68 | 4.02 |
| B laid out as for Cholesky, after | 2.36 | 2.86 |

In the factorizations at n = 4096, pinned to the four faster cores:

| | Turnip, before | after | Qualcomm's driver, before | after |
|---|---:|---:|---:|---:|
| `strsm.comp`, LU's second phases | 68 | 53 | 82 | 66 |
| `strsm.comp`, Cholesky's first phases | 85 | 76 | 129 | 98 |
| LU, the call | 1166 | 1111 to 1147 | 1235 | 1197 |
| Cholesky, the call | 802 | 807 to 823 | 865 | 833 |

- **The factorizations gain 0 to 4%.** `strsm.comp` was 8 to 19% of their GPU time, and LU's second phase runs while the host factors the next panel. Under Turnip Cholesky's call stayed within its run-to-run spread.
- **What did not help, on Turnip:**
  - **Fewer barriers alone.** A workgroup of 128 invocations is one wave there, so a barrier costs little: the same steps without any ran no faster.
  - **Blocks of 16 rows** solved by one invocation per column in shared memory, with three barriers per block: 35% slower, since most of the wave waits during each block.
  - **More rows or columns per invocation:** 8 or 32 columns per workgroup, or 2 to 8 rows per invocation, ran slower.
  - **Staging B through shared memory** for Cholesky's transposed view. On its own it halved the time to load and store B, but in the solve the 8.7 KB of shared memory made it slower.
- **Eight elements of L at a time, not 16:** the shader then needs 10 registers, not 16, and Turnip keeps more waves in flight. With 16 it was up to 2% faster under Qualcomm's driver but no faster than before for Cholesky under Turnip.
- **Loading and storing B is about half of what remains:** 0.8 to 1.3 ms of a panel's solve, at 2 to 4 GB/s, under both drivers.

## Streams

A `mtl::device::stream<mtl::runtime::vulkan>` (#1136) lets a sequence of operations wait once, at its end, as on CUDA, HIP and Metal:

```cpp
#include <mtl/mtl.hpp>
#include <mtl/interface/vulkan.hpp>

mtl::device::stream<mtl::runtime::vulkan> s;
mtl::mult(W, X, Y, s);                        // records and submits, returns at once
mtl::row_rms_norm(Y, gamma, Z, eps, s);       // runs after the mult
s.wait();                                     // one synchronization
```

- **The operations that take one** are those of `include/mtl/device/stream.hpp`: `mult` (gemm and gemv, dense or block-quantized), `row_softmax`, `row_layer_norm`, `row_rms_norm`, `epilogue`, `glu`, `bias_add`, `residual_add`, `residual_mul`, and `copy`.
- **A recorder that outlives the calls.** A stream records into command buffers as the factorizations' recorder does, with a full barrier after each dispatch or copy. Inside a stream's scope, the Vulkan layer (`src/mtl5_vulkan.cpp`) records each call's dispatches and copies into the stream's command buffers, and submits them, without waiting, as the call returns. A long operation is still split into submissions by the dispatch budget. `wait()` waits for every submission, and reports one that failed.
- **One queue for all.** The backend uses one queue, which every stream and every call without a stream share, and each command buffer ends with a full barrier. So the work on a stream runs in order, after the work submitted before it, on any stream. Waiting for a stream can therefore wait for another stream's earlier work. `native_handle()` gives the `VkQueue`. MTL5 submits to it under a lock of its own, so submit to it only while no MTL5 call runs.
- **Order and access.** Until `wait()` returns, the host must not touch the operations' operands, shared memory included, and every operand must outlive it. `ready()` says whether `wait()` would return at once. A stream is used by one thread at a time.
- **Temporaries.** A buffer freed during a stream's call, such as an operation's temporary or a staging buffer, is freed by `wait()`: the recorded work that uses it may not even have been submitted. `pending_frees()` counts them. A new buffer's zero fill runs at the call in shared memory, and on the stream in device memory.
- **Copies.** A copy from host memory into a buffer copies the host bytes into a staging buffer at the call, so the host memory is free when the call returns, then copies them on the stream. A copy between two buffers and a zero fill are recorded on the stream, even in shared memory, which earlier work on the stream may still use. A copy between two host-accessible spaces, such as host memory and shared memory, takes the host path: it waits for the stream, then copies at once. So does a copy to host memory.
- **Factorizations** called inside a stream's scope, which the stream overloads never do, wait for the stream first: they read their pivots, diagonal and status on the host.
- **Errors.** An error in recording throws at the call. A failed submission at the end of a call, or a failed wait, throws `std::runtime_error` from `wait()`, or from a later call that waits for the stream, such as a copy to the host.
- **What still waits.** The overloads without a stream wait, as before, and the factorizations and solves have no stream overloads. An operation whose operands take the host path, such as a product with a host-memory operand, waits for the stream first, then runs on the host before the call returns.
- **Tests.** `test_vulkan_stream.cpp` runs the shared cases of `tests/unit/device/stream_cases.hpp`. Vulkan has no stream capture: the test counts the commands recorded on the stream (`mtl5_vulkan_stream_commands`) and the submissions made outside any stream (`mtl5_vulkan_off_stream_submissions`). Its gate is a submission that waits on a timeline semaphore (`VK_KHR_timeline_semaphore`), which a thread signals from the host when the test opens it. A host-set `VkEvent` would not do: Vulkan forbids setting one that a pending command buffer waits on (VUID-vkSetEvent-event-09543). The backend enables the extension where the device offers it; without it the gated cases skip. A Vulkan-only case checks that the gate holds: a product behind it is still not done 200 ms on. The shared case that waits for one stream while another is held skips: the streams share one queue.

## Choosing the device

The backend uses one Vulkan device for the whole process.
- **By default** it takes the first discrete GPU, else the first integrated GPU, else the first other GPU, and only then a CPU implementation such as Mesa's lavapipe.
- **`MTL5_VULKAN_DEVICE=<i>`** names the device by its index in `vkEnumeratePhysicalDevices` order. `vulkaninfo --summary` lists them.
- **`runtime::vulkan::device_name()`** says which device was chosen. `runtime::vulkan::init_error()` says why none could be used.
- **`runtime::vulkan::max_buffer_bytes()`** is the largest operand range the shaders can bind (the device's `maxStorageBufferRange`, 128 MiB on the Adreno 623). gemm and gemv reject a larger operand, and the factorizations hand it to the host routine. `mtl5_bench` skips its device entries above it.

## Testing

`tests/unit/vulkan/` checks MTL5's host routines against the GPU's results for:
- **Allocations and copies,** including unaligned byte copies and copies through staging buffers.
- **Every orientation of `mult`,** at sizes across the shader's tile edges, and operands at offsets inside a larger buffer.
- **LU and Cholesky** in both orientations, in device and shared memory, across the panel edges (with 8-column panels, the default 128, and 5 and 13, which end inside `strsm.comp`'s blocks of 8), in device memory the host does not map, and against the host routines: the factor, the pivots, the untouched upper triangle, and the solves. The GPU path is also called directly, so a factorization that always fell back to the host would fail. Singular, NaN and indefinite matrices return the host's code and factor.
- **The factorizations' submissions:** how many a factorization makes (`mtl5_vulkan_submissions`), so the batching cannot quietly come undone; factorizations with many submissions in flight at once (a dispatch budget of one FLOP); and a submission that fails after 0 to 30 that succeed (`mtl5_vulkan_inject_fault_after(4, skips)`), which reports a Vulkan error and leaves the backend working.
- **The edge cases:** empty dimensions and aliasing.
- **Long rows** (`test_vulkan_row_split.cpp`, #1170): the row norms, softmax and reductions with a block of 256, so short rows take many blocks, against the host's, in both orientations, in and out of place, with the causal mask, the layer norm's rescan, a dispatch budget that makes every pass its own submission, and a row of one block that keeps the one-workgroup shaders.
- **The paths that stay off the GPU:** the host path for `double`, and pinned operands.

A test skips itself on a machine without a Vulkan device, and fails instead when `MTL5_REQUIRE_VULKAN` is set.

- **Failures injected.** `mtl5_vulkan_inject_fault` makes the next memory allocation run out, the next fence reset fail with `VK_ERROR_UNKNOWN`, a factorization find its matrix unbindable, or a factorization's next submission fail; `mtl5_vulkan_inject_fault_after` lets that many calls at the site succeed first. The tests check that running out raises `std::bad_alloc`, that any other failure raises `std::runtime_error`, and that the backend keeps working after either.
- **Device memory without the mapping.** Device memory is mapped for copies where the device allows it, which on lavapipe and under Turnip on the Adreno is always. Qualcomm's own driver has no such type (below), so there those paths run without being forced. The tests turn that off with `mtl5_vulkan_set_device_mapping(0)`, so the staging-buffer and transfer-command paths a discrete GPU takes run too.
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

### On Qualcomm's own driver

A second board with the same chip runs Qualcomm's own GPU stack where the Arduino board runs Mesa's (issue 1088):
- **The board:** a Qualcomm IQ-8275 evaluation kit (QCS8275), with the same Adreno 623 and the same eight cores.
- **The software:** Qualcomm Linux 2.1, a Yocto image with kernel 6.18.
- **The driver:** Qualcomm's `kgsl` kernel driver and its proprietary Vulkan driver, 1.2.140 by its manifest (driver 0877.3, shader compiler E031.51.05.00).

What that driver reports, where it differs from Turnip:

| Property | Turnip (Arduino board) | Qualcomm's driver (IQ-8275) |
|---|---|---|
| Vulkan version of the device | 1.3 | 1.3.295, though its manifest says 1.2.140 |
| Subgroup size | 128 | 64 |
| Invocations per workgroup | 2048 | 1024 |
| int64 in shaders | yes | no |
| Queues for compute | 1 | 4 |
| Device-local memory the host cannot map | none | yes, the first type |
| Host-visible memory | coherent; coherent and cached; cached | coherent; coherent and cached; cached and not coherent |

- **Device memory goes where the host cannot map it.** Device memory prefers such a type, and this driver has one, so on this board copies to and from device memory take the staging buffers a discrete GPU takes, and the factorizations' panels move through their scratch, as designed. Shared memory and the scratch get the coherent, cached type, as under Turnip.
- **The shaders need nothing new.** None uses 64-bit integers, and none asks for more than 1024 invocations per workgroup.

**The tests pass.** On 2026-12-09 all 32 test cases (1431 assertions) passed on the Adreno 623 under Qualcomm's driver, built with gcc 13.3 and with clang 18 on the Arduino board (the image has no compiler) and run on the IQ-8275.

**Setting the board up.** Two things on the image got in the way; neither needs a change to MTL5:
- **The GPU device file.** `/dev/kgsl-3d0` is open only to the `render` group. Without it the driver's `vkCreateInstance` returns `VK_ERROR_INITIALIZATION_FAILED`, and the loader reports `VK_ERROR_INCOMPATIBLE_DRIVER`. Add the user to `render`.
- **A loader warning that can be ignored.** The image's loader (1.4.341) warns that the driver supports Vulkan 1.2 but only loader interface 4 (policy LDP_DRIVER_7). It still loads the driver for an application that asks for Vulkan 1.0, as MTL5 does. The driver itself prints its build details and "Unknown struct" lines for the loader's own structures when an instance and a device are created.

**Speed against Turnip.** `example_vulkan_profile both 1024 2048 4096` (one binary for both boards), pinned to the four faster cores with `taskset -c 0-3`, ms per factorization:

| | n = 1024 | 2048 | 4096 |
|---|---:|---:|---:|
| LU, Turnip | 54.8 | 215.1 | 1166 |
| LU, Qualcomm's driver | 60.7 | 242.4 | 1235 |
| Cholesky, Turnip | 44.1 | 159.8 | 802 |
| Cholesky, Qualcomm's driver | 43.6 | 182.4 | 865 |

- **Qualcomm's driver is up to 14% slower,** and the profile says where. At n = 4096:
  - `strsm.comp` takes about 1.5 times as long: 129 ms of Cholesky's first phases, against 85, and 82 ms of LU's second phases, against 68. A faster `strsm.comp` pays more on this driver: the one of 2026-12-09 ("The factorizations") took 98 and 66 ms.
  - `sgemm.comp` takes 5 to 9% longer: 799 ms of LU's second phases, against 733.
  - The copies and interchanges take about the same time.
  
  The GPU's clock is 877 MHz under both drivers.
- **Pin the process on this image.** Unpinned, its scheduler ran the host's panels on the slower Cortex-A55 cores: LU's panels took 169 ms at n = 2048, against 67 pinned and 72 on the Arduino board unpinned, and LU took 341 ms in all.

## Not done yet

- **Faster shaders:** `sgemm` past the 61 to 77 GFLOP/s that every variant without shared memory reached (bigger blocks per invocation and wider tiles cost waves; see "Speed of `sgemm`"), and `sgemv` tuned for each orientation.
- **A board session on the backends page:** `platform.sh --variants vulkan` runs the device benchmarks; the Arduino board's session follows once this code is on `main`.
- **Faster factorizations, on the GPU side,** since the GPU is LU's bound. The profile (above) sets the order:
  1. **A shorter first phase.** The host waits for it after every panel.
     - **Done: LU's interchanges** in the next panel's columns only, the rest in the second phase (2026-12-07, above). It pays only as the second phase gets faster.
     - **The 1.5 ms per panel** between the first phase's dispatches and the host's wait: find where it goes.
     - **Done: a faster `strsm.comp`** (2026-12-09, above): 76 of Cholesky's first phases at n = 4096 where it took 85, and 53 ms of LU's second phases where it took 66 to 68. Loading and storing B is about half of what remains.
     - **A kernel for the narrow update:** a 128-column product fills few of `sgemm`'s 64 × 128 tiles. 43 ms of LU's first phases at n = 4096.
     - **Barriers only where a dispatch reads what an earlier one wrote:** the recorder puts a full barrier after every dispatch, so independent steps cannot overlap.
  2. **A faster second phase.** Its trailing updates are most of the GPU's time from n = 2048 up.
     - **`sgemm`:** fewer registers gained 8% (2026-12-07, above), and every variant without shared memory stayed between 61 and 77 GFLOP/s. A real gain needs another design: shared-memory tiles laid out for the Adreno, or subgroup operations to share loads.
     - **The interchanges** at about 4 GB/s: a gather into scratch and a scatter back, each coalesced along the rows, in place of one pass through shared memory. 65 ms at n = 4096.
     - **`strsm.comp`** in the second phase, 53 ms at n = 4096 (66 before 2026-12-09).
  3. **No copy of the input** where the host fallback can do without one.

  Whether custom number types should reach the GPU overlaps with domain flow on the KPU (#251).
- **Not planned: a host panel on several cores.** Measured on the board on 2026-12-06 with MTL5's thread pool (`MTL5_NUM_THREADS`), splitting the panel's trailing rows across threads:
  - **Unpinned, it ran the panel 2 to 5 times slower.** The QCS8300 has four Cortex-A78C and four Cortex-A55 cores, and the A55s run this code about 7 times slower. An even split leaves the fast cores waiting for them.
  - **Pinned to the four A78Cs, it gained 4% at 2048 rows and 22% at 4096.** About 40% of the panel is the column-by-column work within its leaves, which stays serial.
  - **The panel is not the bound** from n = 2048 up (above).

  It is worth measuring again if the GPU side gets about twice as fast, which would put the panel back on the critical path.
- **The other Adreno targets:** Windows on Snapdragon X and Android are untested. Qualcomm's own Linux driver is tested on the same Adreno 623 ("On Qualcomm's own driver", above).
- **macOS through MoltenVK:** the backend enables Vulkan's portability extensions when the loader and device offer them, so MoltenVK's devices are listed and usable, but it has not been run there. Apple GPUs have [the Metal backend](metal-backend.md).
- **Streams on queues of their own,** so that waiting for one stream never waits for another's work, where the device has more than one compute queue.
