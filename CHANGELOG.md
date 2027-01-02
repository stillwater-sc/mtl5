# Changelog

All notable changes to MTL5 are documented in this file.
Format follows [Conventional Commits](https://www.conventionalcommits.org/).

## [Unreleased]

### Added

- **Tests of three inference nodes built from MTL5's own operations, on the host and every device backend** (issue 1226). `tests/unit/device/node_cases.hpp` builds a ViT-B/16 encoder block, and a Llama 3.2 1B decoder layer as a prefill followed by a decode step, from seeded weights and inputs. The decoder layer runs with `float` weights and with block-quantized Q8_0 and Q4_K ones. Each node runs in `float` in the backend's memory and is compared with the same node run on the host in `double`; both round the attention caches to binary16, as `kv_append` does. The shapes keep the models' heads of 64, the query heads per KV head and the MLP and FFN ratios, at a size CI runs in seconds; the full shapes go to a benchmark. On the hosts (x86-64, the IQ8275's A78C, the M2) and the GPUs (lavapipe, the Adreno 623, the Orin Nano's, the M2's) the `float` nodes come within 1e-7 to 4.1e-5 of the `double` ones, relative to the output's magnitude, against bounds of 1e-4 (ViT) and 1e-3 (LLM). A decode step at the wrong position misses by 0.02 to 0.04. The tests run as `op_test_nodes` and `<backend>_test_<backend>_nodes`.

- **A benchmark page for one small product as an application runs it** (`docs/benchmarks/small-gemm-e2e.md`). C(128 × 128) = A(128 × 1024) · B(1024 × 128) in `float`, in a fresh process with nothing warmed up: one product, and three different ones back to back. It covers every engine of the i7-12700K (OpenBLAS, MKL, MTL5), the Jetson Orin Nano (CPU, and the GPU through the CUDA backend) and the IQ8275 (CPU, the Adreno through the Vulkan backend, and the NPU through onnxruntime-qnn). The time includes the runtime's start, allocation, upload, compute and the drain of C. 20 processes per case. The harness and raw results are in `benchmarks/data/small-gemm-e2e/`. OpenBLAS on the CPU is the fastest engine on every machine: 0.19 ms for one product on the i7, 1.0 on the Jetson and 0.70 on the IQ8275. An accelerator's setup, 60 to 340 ms, dwarfs its 1 to 2 ms per product, so three products cost only 2 to 10% more than one there. An earlier, warmed-up version of the study found issues 1222 (the Vulkan `sgemm` runs this product on 2 workgroups), 1223 (an upload on a Vulkan stream costs about 1 ms) and 1224 (MTL5 on 4 of the IQ8275's A78C cores is no faster than on 2). The page gives each engine's time, throughput X, utilization U (time over one second) and efficiency E (X over the engine's peak), in one table for one product and one for three; `peaks.txt` in the data records each peak and its source, including an FMA-shader measurement of the Adreno 623 (420 GFLOP/s fp32).

- **The GEMM study in `ppe/` can read a machine profile** (stillwater-sc/ppe issue 7). `ppe_gemm --machine profile.json` takes the FMA unit count, the vector width and the clock of the core it runs on from a file that `tool_topology --profile-json` writes, in place of the hardcoded Alder Lake P-core model. The study still depends on nothing: without `--machine` the built-in model and the results are unchanged.

### Changed

- **The Vulkan `sgemm` splits a product of few tiles along its inner index, and a synchronous wait polls its fence before it blocks** (issue 1222). A 128 × 1024 × 128 product is two of `sgemm.comp`'s 64 × 128 tiles, so it ran on two workgroups, each over all of k. Below 4 tiles, the product now runs as `sgemm.comp` built with `SPLIT`, slices of k at least 64 steps long in one dispatch, and a new `sgemm_sum.comp` adds the slices in order, through a scratch block the context keeps. Its GPU time on the Adreno 623 halves, 0.94 to 0.51 ms. The wall time gained little on its own: Turnip's blocking fence wait returned about 0.8 ms late. So every synchronous wait now polls `vkGetFenceStatus` for up to 2 ms before `vkWaitForFences`, at the cost of a busy core for that time. Together: 0.67 to 1.0 ms a call, against 1.8 to 2.3 before, 2 to 3.4 times faster, still short of the 4 times the issue asked. A product on a stream, or one that accumulates, is staged or is split by the dispatch budget, runs whole. The sums are added in another order, so a split result can differ from the whole one in the last bits. `mtl5_vulkan_set_split_k`, `mtl5_vulkan_set_split_min_steps` and `mtl5_vulkan_set_fence_poll` change the settings, and `mtl5_vulkan_sgemm_split_runs` counts the split products.
- **A lazy matrix product assigned to a `dense2D` now splits across the thread pool at the size its work calls for** (issue 424). The element-wise sweeps sized their chunks as if every element cost one operation, but an element of `mat::expr::mat_mat_times_expr` is an inner product of length K. So a 200 × 200 lazy product, 40000 elements, ran serially. A new trait, `traits::elem_work`, gives the cost of one element. It is 1 for ordinary expressions and containers, and K for a lazy product, including one inside a sum, scaling or negation. The four `dense2D` sweeps (construction, `=`, `+=`, `-=`) pass it to `detail::parallel_ewise_2d`. Results stay bit-identical: the grain changes only where the chunks start. `mat_mat_times_expr` gains `inner_dim()`.
- **The blocked GEMM keeps its packed panels from one call to the next** (issue 1210).
  - **The cause:** `gemm_blocked` allocated its packed-A and packed-B buffers on every call, as value-initialized vectors. The calling thread zeroed them before the threads started, about 3 MB at 1024 × 1024 doubles on 8 threads. The packers write every element the micro-kernel reads, so the zeros were never used.
  - **The change:** a new `detail::gemm_workspace` keeps per-thread, grow-only, aligned slots. Both nests take their panels from the calling thread's workspace, and the threaded one hands the pointers to its workers. New storage is zeroed once, when it is allocated. Only when A, B and C are all built-in arithmetic types: a number type's operators run while the panels are held, and one that started a GEMM on the same thread would be handed the same slots, so other types keep a vector per call.
  - **The cost:** a thread that has multiplied keeps its panels until it exits, or until `gemm_workspace::local().release()`. That is a few MB at the sizes below.
  - **i7-12700K, `mtl::mult` on `dense2D<double>`, median of 8 interleaved rounds, GFLOP/s:**

    | | main | this change |
    |---|---:|---:|
    | 1024, 8 threads | 497.4 | 509.7 (+2.5%) |
    | 1024, 8 threads, 30 warm-up calls | 499.1 | 510.9 (+2.4%) |
    | 2048, 8 threads | 492.0 | 494.5 (+0.5%) |
    | 1024, 1 thread | 70.8 | 71.5 (+1.0%) |

    The gain is the same with 30 warm-up calls as with 3, so it comes from the per-call zeroing, not from the first calls of a process.
  - **Tests:** `test_gemm_workspace.cpp` checks the workspace's contract, that a second identical GEMM allocates nothing more, and that only built-in arithmetic types use it. Its poison tests fill the slots through a large GEMM with NaN inputs, or the largest 8-bit operands, then multiply ragged shapes on the reused slots and compare them bit for bit with fresh slots, serial and threaded, for float, double and the quad kernel. The quad kernel's k tail is the padding that multiplies real data; a packer that skipped writing it fails the quad case.

- **The threaded native-fast GEMM scales C by `beta` inside its threads** (issue 412).
  - **The cause:** `gemm_blocked` zeroed C, or scaled it by `beta`, in one pass on the calling thread before the threads started. At 2048 × 2048 doubles on the i7-12700K that pass took 1.45 ms. It is 0.6% of a one-thread call, but at eight threads it is about 4% of the call.
  - **The change:** each ic-block scales its own C block at its first `pc` step, just before its first micro-kernel call. Every element is still scaled once, with the same operation, so the result is unchanged and is the same for any thread grid. With `k == 0`, where no block runs, C is still scaled in one pass.
  - **i7-12700K, `mtl::mult` on `dense2D<double>`, eight P-cores, interleaved runs of main and this change:**

    | n | 1 thread | 8 threads | speedup over 1 thread |
    |---:|---:|---:|---:|
    | 1024 | 30.40 → 30.26 ms | 4.463 → 4.306 ms | 6.81× → 7.03× |
    | 2048 | 248.1 → 247.5 ms | 35.84 → 34.65 ms | 6.92× → 7.14× |

  - **What the time went to:** per-thread timers in the parallel region (scratch only, not in the library) found the work balanced to 0.3% and both team barriers under 0.5% of the call. On the Jetson Orin Nano and both Ryzen NUCs the threaded call also ran within 1% of two independent one-thread processes running at once.
  - **Tests:** `test_gemm_mt.cpp` now sets `MTL5_NUM_THREADS=4` before the pool's first use. The pool is one thread when that variable is unset, so every threaded comparison in the file had been comparing the serial nest with itself. A new case checks that the pool has workers. Two more check that `beta == 0` overwrites a NaN or infinite C in every block, and that `beta` touches nothing past column `n` of a wider `ldc`, serial and threaded.
  - **The four-library scaling session, re-taken on 2026-12-31** after the panel reuse and the unmeasured warm-up size of issue 1210 (two clean sessions, at main 715adffe and d145f167; the second is committed to `benchmarks/data/gemm_scaling_*.csv` with sidecars). At eight P-cores and N = 1024 native-fast reaches 7.20× (7.16× in the first session), against 7.19–7.21× for BLIS, OpenBLAS and MKL (6.75× on 2026-12-30); at N = 2048, 7.23× against 7.12–7.37×. The i7-12700K page has the tables and retracts the "worst scaler" finding at N = 1024.
  - **The four-library scaling session, re-taken on 2026-12-30** (`benchmarks/run_scaling.sh`, three sessions, the middle one committed to `benchmarks/data/gemm_scaling_*.csv` with sidecars). At eight P-cores native-fast reaches 7.20× at N = 2048, against 7.11–7.33× for BLIS, MKL and OpenBLAS (6.84× against 7.17–7.39× in August). At N = 1024 it reaches 6.75× against 7.19–7.27×; that gap is issue 1210. The i7-12700K page has the tables.

- **CUDA and HIP: the row norms, softmax and reductions split a long row across blocks of threads** (issue 1174, after Metal in the same issue and Vulkan in issue 1170).
  - **The cause:** the kernels of `device_kernel_source.hpp` give a row to one block of 128 threads. On the Jetson Orin Nano a layer norm of one row of 2^25 took 386 ms that way, a softmax 601 ms.
  - **The change:** a matrix of fewer than 64 rows, with rows longer than 16 * 1024 elements, runs new `_split` kernels, in float and double, shared by CUDA and HIP. Each block of 16 * 1024 is its own block of threads, then one per row combines the blocks' results, each stage its own launch. The layer norm's rescan of a row that overflows or underflows runs on the device, as on Vulkan and Metal. The host side is `include/mtl/interface/device_row_split.hpp`. Other matrices keep the one-block kernels, and their results are unchanged. A split row's sums run in a different order, so its results may change in the last bits.
  - **The block and the row count:** from 64 rows on, the rows alone fill the Orin, and splitting was slower: 256 rows of 2^18 took 13.0 ms for the RMS norm unsplit, 19.6 split. A block of 8 * 1024, Metal's, was faster for one row of 2^16 but slower for rows of 2^14, which 16 * 1024 leaves unsplit. The one loss seen at the defaults is 32 rows of 2^16 in the RMS norm, 1.27 to 1.42 ms. HIP takes the same values: no AMD GPU has run the kernels, and CI's HIP lane compiles and loads them.
  - **Jetson Orin Nano, CUDA, before → after:**

    | rows × elements | layer norm | RMS norm | softmax | row sum |
    |---|---:|---:|---:|---:|
    | 1 × 2^16 | 0.69 → 0.36 ms | 0.57 → 0.35 ms | 1.20 → 0.51 ms | 0.14 → 0.09 ms |
    | 1 × 2^20 | 13.4 → 1.00 ms | 11.1 → 0.88 ms | 18.9 → 0.95 ms | 1.96 → 0.22 ms |
    | 1 × 2^22 | 47.7 → 3.37 ms | 39.4 → 2.85 ms | 75.6 → 2.71 ms | 7.62 → 0.62 ms |
    | 1 × 2^25 | 386 → 13.6 ms | 320 → 11.2 ms | 601 → 10.3 ms | 61.6 → 2.45 ms |
    | 8 × 2^16 | 1.42 → 0.57 ms | 1.19 → 0.56 ms | 2.23 → 0.81 ms | 0.22 → 0.11 ms |
    | 32 × 2^16 | 1.55 → 1.45 ms | 1.27 → 1.42 ms | 2.36 → 1.78 ms | 0.32 → 0.35 ms |

    Rows of 2^14, and 64 or more rows, are unchanged.
  - **For tests:** `mtl::interface::cuda::set_row_block` and `mtl::interface::hip::set_row_block` set the block, and `row_split_runs` counts the operations that ran split. `tests/unit/cuda/test_cuda_row_split.cpp` and `tests/unit/hip/test_hip_row_split.cpp` run the shared cases of `tests/unit/device/row_split_cases.hpp`, which gain a double case and a case for the row count; CI's CUDA and HIP lanes build them.

- **Metal: the row norms, softmax and reductions split a long row across threadgroups** (issue 1174, as issue 1170 did for Vulkan).
  - **The cause:** `srownorm`, `srowsoftmax` and `srowreduce` give a row to one threadgroup of 64 threads. On the M2 a layer norm of 2^25 took 640 ms that way, and 64 rows of 2^16 took 1.7 ms.
  - **The change:** a row longer than 8 * 1024 elements runs new `_split` kernels in `src/mtl5_metal.mm`. Each block of 8 * 1024 is its own threadgroup, then one threadgroup per row combines the blocks' results, each pass a dispatch of one compute encoder. The layer norm's rescan of a row that overflows or underflows runs on the device, as on Vulkan: a second round of its passes does work only for the rows that need it. Shorter rows keep the one-threadgroup kernels, and their results are unchanged. A split row's sums run in a different order, so its results may change in the last bits.
  - **The block:** on the M2, 8 * 1024 was faster than 16, 32 and 64 * 1024 for one row of 2^14 to 2^25, and for 8 to 512 rows of 2^14 to 2^16. It was up to 0.3 ms slower for 128 or 256 rows of 2^14, which fill the GPU unsplit. 4 * 1024 was faster only for rows of 2^25. Vulkan keeps 64 * 1024, measured on the Adreno.
  - **M2, one row, before → after:**

    | elements | layer norm | RMS norm | softmax | row sum |
    |---|---:|---:|---:|---:|
    | 2^16 | 1.31 → 0.45 ms | 0.91 → 0.39 ms | 1.61 → 0.46 ms | 0.43 → 0.26 ms |
    | 2^20 | 16.4 → 0.60 ms | 9.83 → 0.51 ms | 20.9 → 0.55 ms | 4.27 → 0.26 ms |
    | 2^22 | 77.6 → 1.79 ms | 46.0 → 1.29 ms | 86.3 → 1.28 ms | 19.8 → 0.46 ms |
    | 2^24 | 327 → 6.99 ms | 182 → 4.16 ms | 339 → 3.32 ms | 65.6 → 0.98 ms |
    | 2^25 | 640 → 10.9 ms | 360 → 7.85 ms | 688 → 6.24 ms | 159 → 1.70 ms |

    4096 rows of 2^12, which stay unsplit, are unchanged (layer norm 2.66 → 2.58 ms).
  - **For tests:** `mtl5_metal_set_row_block` sets the block, and `mtl5_metal_row_split_runs` counts the operations that ran split. The split cases moved from `test_vulkan_row_split.cpp` into `tests/unit/device/row_split_cases.hpp`, which `tests/unit/metal/test_metal_row_split.cpp` and the Vulkan test both include; CI's Metal lane builds the new test.

- **Vulkan: a faster `sblockgemv.comp`, and a one-column block product runs it** (issue 1162, a follow-up of issue 1139).
  - **The shader:** 32 invocations now decode a unit of 32 weights together, one weight each, two units at a time per workgroup of 64. They read neighbouring bytes, and the unit's scale bytes are one address for all of them. Before, each invocation decoded a whole unit alone, a unit's length away from its neighbours. Each weight is still decoded and multiplied as before; only the order of the sum changes.
  - **The route:** `mtl5_vulkan_sblock_gemm` with one column of `Y` calls `mtl5_vulkan_sblock_gemv`, when `W`, `X` and `Y` each fit one binding and the inner index is at most 2^21. One workgroup sums a row in one dispatch: a Q4_K row of 2^21 took 60 ms on the Adreno, so 2^25, which fits a binding, would near the second after which its driver loses the device. The gemm splits a longer inner index into parts. `mtl5_vulkan_sblockgemv_submissions` counts the shader's dispatches, for tests.
  - **Adreno 623, best of 15, `mult(W, X, Y)` with one column:**

    | scheme | 2048 before | 2048 after | 4096 before | 4096 after |
    |---|---:|---:|---:|---:|
    | Q4_K | 13.3 ms | 6.5 ms | 51.2 ms | 24.4 ms |
    | Q6_K | 12.2 ms | 4.8 ms | 46.8 ms | 16.0 ms |
    | Q8_0 | 11.1 ms | 3.3 ms | 40.7 ms | 10.9 ms |
    | Q4_0 | 11.4 ms | 4.6 ms | 43.9 ms | 15.3 ms |
    | F16 | 11.8 ms | 4.2 ms | 45.6 ms | 13.1 ms |

    The table's speed-ups at 2048 run from 2.0 (Q4_K) to 3.4 (Q8_0); BF16, MXINT8 and MXFP4 gained 2.9 to 3.1, Q5_0 2.3. The vector product `mult(W, x, y)`, already on `sblockgemv.comp`, went from 14.0 to 6.8 ms for Q4_K at 2048 and from 5.7 to 3.2 for Q8_0; the schemes gained 1.1 times (MXFP4, 3.9 to 3.6 ms) to 3.6 (F16, 15.3 to 4.2).
  - **Still slow:** Q4_K reads its weights at about 0.4 GB/s, against about 12 GB/s for the dense f32 `sgemv.comp`; the per-weight decode of its scales is the likely cost. Four weights per invocation, to share that decode, ran slower for most schemes.

- **Host: a one-column or one-row `dense2D` product runs as a gemv** (issue 1161, a follow-up of issue 1139).
  - **The cause:** with one column, the generic gemm's i-k-j loop updates one element of C at every k, a chain of loads and stores. At n = 8192 on the Arduino Ventuno, `accel/gemm_col` took 287 ms against 19.9 for `mult(A, x, y)`.
  - **The change:** `mult(A, B, C)` on host `dense2D`s computes one column of C as `C = A b`, and one row as `Cᵀ = Bᵀ aᵀ`, through the matrix-vector kernels, over the operands' own storage. Without BLAS or the native-fast GEMM, the sums run in the generic gemm's order, so the bits are unchanged where the compiler does not contract. A BLAS build calls `?gemv` and the native-fast build its SIMD gemv, which sum in their own order. One row takes the route only for built-in arithmetic types, since the gemv swaps the factors of each term.
  - **x86 desktop, n = 4096, `float`:** one column 27 to 109 ms before, depending on the orientations, and 2.7 to 2.8 after, the gemv's time; one row 4.6 to 6.8 ms before, 2.7 to 2.8 after.

- **Vulkan: a product with a few columns or rows runs `sgemmfew.comp`, not the gemm's full tile** (issue 1160, a follow-up of issue 1139).
  - **The shader:** `sgemmfew.comp` computes `C = A B` for a `B` of up to 8 columns, reading `A` once and keeping a sum per column. By rows, a workgroup computes 4 rows of `C`; its `TRANSPOSED` variant, for an `A` with adjacent columns, computes 64. A few rows run as `Cᵀ = Bᵀ Aᵀ`.
  - **Where it runs:** `mtl5_vulkan_sgemm` routes a product whose fewer dimension is 2 to 8, in every orientation, when each operand fits one binding, as for sgemv. `mtl5_vulkan_set_few_columns` changes the bound, for tests; `mtl5_vulkan_sgemmfew_submissions` counts the dispatches.
  - **Adreno 623, at 2048, 2 to 8 columns:** 3.4 to 7.2 ms by rows and 3.5 to 3.9 for a column-major `A`, against 14.4 to 15.1 for the gemm; a few rows, 3.5 to 4.0 against 7.5. At 4096, 9.5 to 26.6 ms against 56 to 58. At 12 columns the two are about even, and at 768 the gemm won by rows, so the bound is 8.
  - **A long inner index:** past 2^19, `sgemmfew.comp` and `sgemv.comp` run by rows, not `TRANSPOSED`, whose invocations each sum half of it for one row: with 2 rows and k = 2^24 that would be one dispatch of about 3 s on the Adreno, past its driver's limit of about one. By rows it takes 212 ms. This also covers the one-column products of issue 1159.
  - **Profiling:** the GPU profile counts it as a 17th kernel, `sgemmfew`.

- **Vulkan: a transposed gemv that reads by rows, so every one-column or one-row product runs sgemv** (issue 1159, a follow-up of issue 1139).
  - **The variant:** `sgemv.comp` gains a `TRANSPOSED` variant for an `A` whose rows are its stored columns. A workgroup computes 64 consecutive elements of `y`, one per invocation, in two slices of the inner index, so neighbouring invocations read neighbouring elements of a stored row. The default variant would read such an `A` a stored row's length apart.
  - **Where it runs:** `mtl5_vulkan_sgemv` runs the variant for `trans_a`, which covers `mult(A, x, y)` with a column-major `A`. `mtl5_vulkan_sgemm` now routes the two layouts that issue 1139 left on the gemm: A b with `A` column-major, and a^T B with `B` row-major. The binding checks stay.
  - **Adreno 623, best of 15, at 2048:**

    | product | before | after |
    |---|---|---|
    | `mult(A, x, y)`, `A` column-major | 27.3 ms | 0.89 ms |
    | A b, `A` column-major (was the gemm) | 14.5 ms | 0.89 ms |
    | a^T B, `B` row-major (was the gemm) | 7.8 ms | 0.84 ms |

    The by-rows layouts are unchanged: 1.31 and 1.66 ms.
  - **Profiling:** the GPU profile counts the variant as kernel 2, `sgemv`, so `vulkan_profile::kernels` is unchanged.
  - **Tests:** the shader-choice test now expects sgemv alone for all 8 orientations. Its shapes include partial and multiple groups of 64 rows (70, 129, 200), and the column-major gemv cases add 64 x 500 and 65 x 1.

- **Vulkan: a one-column or one-row `mult(A, B, C)` runs `sgemv.comp`, not the gemm shaders** (issue 1139). The gemm shaders compute C in 64 x 128 tiles, so with n = 1 each workgroup did a whole tile's work to keep one column. This is the decoder's one-token product, which ran at 0.2 to 0.5 GFLOP/s on the Adreno 623.
  - **Which products:** `mtl5_vulkan_sgemm` hands the product to `mtl5_vulkan_sgemv` when sgemv reads the matrix by rows: one column with `A` row-major (C = A b), or one row with `B` column-major (C = a^T B). A column-major C is computed as C^T, which keeps the same rule. This holds only when the matrix and both vectors each fit one binding (`maxStorageBufferRange`, 128 MiB on the Adreno 623). sgemv binds each one whole, so a larger product, such as one with an 8192 x 8192 float matrix there, stays on the gemm, which binds a block of rows and a part of the inner index at a time.
  - **Which stay on the gemm:** the two transposed cases, because sgemv reading by columns was slower than the gemm on the Adreno (27 ms against 14 at 2048). Issue 1159, below, gives sgemv a transposed variant and routes them too. The quantized `block_matrix` product also stays on `sblockgemm.comp`, because `sblockgemv.comp` is no faster for one column there (Q4_K at 2048: 14.3 ms against 13.6). Issue 1162, above, makes it faster and routes that product too.
  - **Adreno 623 timings** (best of 15, before and after):

    | product | d = 768 | d = 2048 |
    |---|---|---|
    | A b, A row-major | 2.51 → 0.44 ms | 13.7 → 1.33 ms |
    | a^T B, B column-major | 3.65 → 0.58 ms | 11.4 → 1.81 ms |

    `mtl5_bench`'s `accel/gemm_col` at 4096: 55.4 → 5.9 ms, the same as `gemv`.
  - **Two columns** still take the full tile: 14.4 ms at 2048. Separate gemvs would win up to about ten columns, but only when B's columns are contiguous, so this PR leaves it.
  - **Tests and benchmarks:** `mtl5_vulkan_sgemv_submissions()` counts sgemv submissions, so a test checks which shader each orientation runs. `mtl5_bench` has a new `accel/gemm_col` kernel (C = A B with B and C n x 1) on every backend, and the backends page has a section for it.

### Added

- **`bench_all --warmup-sizes` runs the suite once, unmeasured, before the measured sizes** (issue 1210).
  - **Why:** the first size a fresh `bench_all` process measures pays for the process's start. On the i7-12700K, native-fast GEMM at N = 1024 on 8 threads read 470–484 GFLOP/s in four `run_scaling.sh` sessions, the first size each process measures, against about 500 once warmed up.
  - **What it does:** the suite runs at the warm-up sizes into a reporter that is thrown away, then at the measured sizes exactly as before. The sidecar records `warmup_sizes`. The fixed-shape suites (`gemm-rect`, `ewise`, `eig-small`, `null-vector`) refuse it.
  - **The scaling scripts use it:** `run_scaling.sh` (`SCALE_WARMUP`) and `run_scaling.ps1` (`-Warmup`) warm up at the first of their sizes by default; `none` turns it off. Other harnesses are unchanged.
  - **First session with it, i7-12700K, N = 1024, 8 threads:** native-fast 491.4 GFLOP/s (6.86×), against 483.9 (6.82×) the same morning without it. One session; the vendor libraries read 7.10–7.34×, so the rest of the gap is still open in issue 1210.

- **AOCL on Windows** (part of issue 1113).
  - **`tools/build_aocl.ps1`** builds AOCL-BLAS, AOCL-Utils and AOCL-LAPACK from AMD's GitHub sources at a release tag (6.0.0 by default), as `tools/build_aocl.sh` does on Linux, with Visual Studio's clang-cl and Ninja (AOCL-BLAS's CMake build supports only clang-cl on Windows). OpenMP threads come from Visual Studio's LLVM `libomp`, since both libraries default to a standalone LLVM's. The DLLs are copied to `<prefix>\bin`.
  - **`benchmarks/run_sweeps.ps1` has an `aocl` variant**, the vendor build on a Ryzen, next to `openblas` and `mkl`.
  - **`benchmarks/run_sweeps.sh` has one too**, for Linux and WSL: `BENCH_VARIANTS` selects the variants (the default set is unchanged; `aocl` runs only when named), `AOCL_ROOT` locates AOCL (default `$HOME/aocl/install`), and `OPENBLAS_ROOT` points the `openblas` variant at a given install in place of the system's.
  - **Tested** on a Ryzen 9 8945HS: configure reports AOCL-BLAS with per-thread control, and all 346 unit tests pass with MSVC.
  - **Measured** against OpenBLAS on the Ryzen 9, single-threaded, at ed5a2ac (`benchmarks/data/ryzen-9-8945hs-aocl/`, a section of the Ryzen 9 page). AOCL is faster for GEMM up to N = 945, the triangular solves, LU and Cholesky (about 1.2 times); OpenBLAS for QR (1.5 to 2.1 times), the symmetric eigensolver and the level-2 updates.
  - **Measured under Linux too**, in WSL 2 on the same Ryzen 9 (`benchmarks/data/ryzen-9-8945hs-wsl-aocl/`), with OpenBLAS 0.3.34 and AOCL 6.0.0 built from source: the AOCL/OpenBLAS ratios move by at most 0.12 from Windows, and no kernel's leader changes. Cholesky is 1.2 times faster under Linux with both libraries.

- **AMD's AOCL as a BLAS/LAPACK backend** (part of issue 1113; the Ryzen measurement and the downstream vendor build stay open).
  - **No code of its own.** CMake 3.27 or later finds AOCL with `BLA_VENDOR=AOCL` or `AOCL_mt`: AOCL-BLAS (`libblis`, `libblis-mt`) and AOCL-LAPACK (`libflame`). AOCL-BLAS exports BLIS's per-thread thread control, so MTL5 treats it as BLIS 1.x and caps it to one thread inside MTL5 regions (#640). It also exports `?gemmt`, which passes MTL5's probe.
  - **The configure log names it:** `BLAS/LAPACK vendor: blis (AOCL-BLAS, per-thread control: capped in MTL5 regions)`, found by a symbol only AOCL-BLAS exports. `mtl::interface::blas_vendor()` returns `"aocl"` for it, so a benchmark sidecar or a downstream result names the library it measured; its thread handling is BLIS's.
  - **`tools/build_aocl.sh`** builds AOCL-BLAS (for every Zen generation, OpenMP threads, CBLAS), AOCL-Utils and AOCL-LAPACK from AMD's GitHub sources at a release tag, 6.0.0 by default. `libflame.so` finds its `libaoclutils.so` only through `LD_LIBRARY_PATH`.
  - **The per-thread probe links BLAS alone.** It runs at configure time, and linked LAPACK too: AOCL-LAPACK then could not load its `libaoclutils.so`, so under clang (whose link keeps `libflame`, where gcc's `--as-needed` drops it) MTL5 reported AOCL's control as process-wide and left it uncapped.
  - **CI:** a new lane builds AOCL 6.0.0 with that script, caches it, checks that CMake found AOCL and its per-thread control, and runs the unit tests, with gcc 13 and with clang 18 (which needs `libomp-18-dev`). Functional correctness only: it publishes no performance numbers.
  - **Tested** on the i7-12700K against AOCL 6.0.0: all 362 unit tests and 15 regression tests pass, with `MTL5_NUM_THREADS=4` and `BLIS_NUM_THREADS=4`, and the LAPACK calls bind to `libflame` and the BLAS calls to `libblis-mt`. The build options page has the configure lines; the Windows path is documented but untested.
- **`mtl::device::stream<R>`: device operations that enqueue and return, waited for once, on the CUDA and HIP backends** (the first of issue 1136's three backend PRs, for branes-ai/synapse#100's one wait per decode step).
  - **The overloads** take a stream as their last argument (`include/mtl/device/stream.hpp`): `mult` (gemm and gemv, dense or block-quantized), `row_softmax`, `row_layer_norm`, `row_rms_norm`, `epilogue`, `glu`, `bias_add`, `residual_add`, `residual_mul` and `copy`. Operations on one stream run in order, and `wait()` waits for them all. `ready()` says whether it would return at once. `native_handle()` gives the CUDA or HIP stream.
  - **Errors:** an error in enqueueing throws at the call. One in the work, a kernel's or the device's, throws `std::runtime_error` from `wait()`, or from a later call, since CUDA and HIP report an earlier asynchronous error at the next call that checks. On HIP, a kernel's memory fault aborts the process instead before HIP 7.0, and from 7.0 on while core dumps are enabled.
  - **Temporaries:** an operation's device temporaries, such as the one a product takes when its result shares storage with an operand, come from a stream-ordered memory pool of the stream's own and are freed on the stream, so freeing them never makes waiting for one stream wait for another's work. Without a pool, and in shared memory, `wait()` frees them, and waits for the whole device in doing so.
  - **Runtimes:** an operand in another runtime's memory than the stream's does not compile.
  - **The overloads without a stream** wait as before, and the factorizations and solves have no stream overloads.
  - **How:** each overload opens a per-thread scope for the call. Inside it the backend launches its kernels on the stream, uses the stream's own cuBLAS or rocBLAS handle, enqueues zero fills and copies, skips its device synchronization, and defers frees. A call whose operands take the host path, such as a product with a pinned operand, waits for the stream first. A host operand of a copy is in use until `wait()`. The streams are blocking with respect to the default stream, so a waiting call after stream work is ordered after it, unless the program uses a per-thread default stream.
  - **Tests:** `tests/unit/device/stream_cases.hpp`, shared by `test_{cuda,hip}_stream.cpp`. They check that each overload gives the waiting result, that a chain of dependent operations runs in order, each call returning while a gate on the stream holds its work, and that an alias temporary waits for `wait()`. Capturing the stream into a graph shows that MTL5's kernels, the vendor gemm and copies go on it, not on the default stream. A host-path product waits for the stream's earlier work. `test_{cuda,hip}_stream_error.cpp` checks that a fault in the work, held behind a host function until the call returns, throws from `wait()` and not from the call; it is a separate executable because the fault leaves the CUDA or HIP context unusable. HIP compiles in CI but has not run on an AMD GPU.
- **`mtl::device::stream<runtime::vulkan>`: device streams on Vulkan** (the last of issue 1136's three backend PRs, after CUDA and HIP, and Metal).
  - **A stream is a recorder that outlives the calls.** Inside a stream's scope the Vulkan layer records each call's dispatches and copies into the stream's command buffers, with a full barrier after each, and submits them without waiting as the call returns; `wait()` waits for every submission and reports one that failed. The overloads are those of `include/mtl/device/stream.hpp`. The operations that already record several dispatches and wait once (the long-row operations and `mult`'s batched products) record into the stream instead.
  - **One queue.** The backend has one queue, which all streams share, so a stream's work runs after the work submitted before it on any stream, and waiting for a stream can wait for another's. `native_handle()` gives the `VkQueue`.
  - **Temporaries** freed during a stream's call, staging buffers included, are freed by `wait()`, since the recorded work may not have been submitted yet; `pending_frees()` counts them.
  - **Copies:** an upload is staged at the call and copied on the stream. A copy between two buffers and a zero fill are recorded on the stream, in shared memory too. A copy to the host, and a factorization, wait for the stream first.
  - **Tests:** `test_vulkan_stream.cpp` runs the shared stream cases, plus a temporary's deferred free and a factorization in a stream's scope. Vulkan has no stream capture, so the test counts the commands recorded on the stream and the submissions made outside any, and its gate is a timeline semaphore the host signals (the backend enables `VK_KHR_timeline_semaphore` where the device offers it; without it the gated cases skip). The case that waits for one stream while another is held skips. On lavapipe, seven mutants each fail a test: waiting at the end of each call, copies or dispatches that ignore the stream, no wait before a host read, frees not deferred, a factorization that does not wait, and uploads waited for rather than staged.
- **`mtl::device::stream<runtime::metal>`: device streams on Metal** (the second of issue 1136's three backend PRs, after CUDA and HIP).
  - **A stream is a command queue of its own.** Inside a stream's scope the Metal layer commits each operation's command buffers to that queue without waiting; command buffers on one queue run in commit order, and `wait()` waits for the last and reports any that failed. The overloads are those of `include/mtl/device/stream.hpp`, as on CUDA and HIP. `native_handle()` gives the `MTLCommandQueue`.
  - **Temporaries** need no deferring: a command buffer retains the buffers it uses, so `pending_frees()` is 0 and no wait depends on another stream.
  - **Copies:** an upload from host memory into device memory is staged at the call and blitted on the stream, so the host memory is free when the call returns. A copy between a device-memory buffer and another buffer, and a zero fill, are blits on the stream. A copy between two host-accessible spaces (host or shared memory, two shared buffers included), a copy to the host, and an unaligned transfer wait for the stream first.
  - **Tests:** `test_metal_stream.cpp` runs the shared stream cases. Metal has no stream capture, so the test counts command buffers committed to the stream and to the shared queue, and its gate is an `MTLSharedEvent` a thread signals. The shared cases now take the stream in their hooks, and each backend names the memory space that takes the host path (pinned on CUDA and HIP, host memory on Metal) and whether its uploads enqueue. On the Apple M2, four mutants each fail a test: waiting in the scope, work on the shared queue, no wait before a host read, and uploads waited for rather than staged.
- **`self_attention(Q, K, V, head_dim, scale, O)`: the bidirectional multi-head attention of vision encoders, on the host and on the CUDA, HIP, Metal and Vulkan backends** (the last of issue 1148's three operations, for the vision encoder of branes-ai/synapse).
  - **What it computes:** `O(i, head h) = sum_j p_j V_j` with `p = softmax_j(scale · q_i · K_j)`, over every row `j` of `K` and `V`: no causal mask and no cache. Query head `h` attends to KV head `h / (n_heads / n_kv)`. A vision encoder has one KV head a query head and `scale = 1 / sqrt(head_dim)`. `Q` may have other rows than `K` and `V`.
  - **Numbers:** they follow llama.cpp's vision encoders without flash attention, as synapse computes them. Float products and nothing rounded to binary16, unlike `causal_attention`. On the host the dot products, the softmax sum and the weighted sums of `V` accumulate in double for float.
  - **Checks:** `K` and `V` of one shape with at least one row, `head_dim` dividing both column counts, `n_kv` dividing `n_heads`, and `O` of `Q`'s shape, or `std::invalid_argument`. These go through a temporary: an `O` over `Q`'s, `K`'s or `V`'s storage, an `O` that shows no storage, and an operand that shows none.
  - **On the GPU:** `dense2D<float>` operands in any orientation, `head_dim` at most 256. Each backend's causal attention kernel became one templated body with two entry points: `mtl5_self_attention` on CUDA and HIP, `sself_attention` on Metal, and `sattention.comp` built with `SELF` on Vulkan, which the profile counts as kernel 21. The causal kernels read the same elements as before. In both, each weighted sum of `V` now adds a partial sum for every 128 positions, and the softmax's sum and the totals of those partial sums use Kahan's compensation. Summed one position at a time in float, a long sum near 1 lost every term below half its ulp. A score whose products cancel is a float dot product on the device, and the header says it falls outside the device's bound.
  - **Tests:** `tests/unit/operation/test_self_attention.cpp` covers the host, against a long double reference. `tests/unit/device/self_attention_cases.hpp` is shared by `test_{cuda,hip,metal,vulkan}_self_attention.cpp`. They cover a ViT-B layer (257 positions, 12 heads of 64), grouped heads, `head_dim` 1, 129 and 256, one key, mixed orientations, shared memory, an `O` over each operand, and the refusals. They also cover long sums whose small terms plain float sums drop: 65537 keys in the weighted sum, 524416 in the softmax's sum, and 2^20 + 1 across the partial sums' total.
  - **Benchmarks:** `elementwise/self_attention/{f64,f32}` in `mtl5_bench`, a ViT-B layer of 128 to 1024 positions.
- **`add_rows(X, T, Y)`: the learned position embeddings of vision encoders, on the host and on the CUDA, HIP, Metal and Vulkan backends** (the second of issue 1148's three operations, for the vision encoder of branes-ai/synapse).
  - **What it computes:** `Y(i, :) = X(i, :) + T(i, :)` for every row `i` of `X`. The table `T` has at least `X`'s rows, as synapse's tables do (`max_batch` rows). It is any matrix, or a block-quantized `block_matrix_view` or `block_matrix`, each row decoded as `decode_row` decodes it.
  - **Checks:** `T` too short or of other columns, or `Y` not `X`'s shape, throws `std::invalid_argument` before anything is written. `Y` may be `X`, or a dense `T`, and the sum then runs in place, on the host and on every backend (Metal and Vulkan through their in-place kernels, below). A `Y` that is both `X` and `T` runs in place on the host, CUDA and HIP, and through a temporary on Metal and Vulkan. These go through a temporary everywhere:
    - any other `Y` over `X`'s or `T`'s storage, including a block table's encoded bytes;
    - a `Y` that shows no storage, such as a writable adapter;
    - an expression `X` or `T`.
  - **On the GPU:**
    - A dense table: `X`, `T` and `Y` `dense2D` of one value type, float everywhere and also double on CUDA and HIP. The kernels are `mtl5_{s,d}add_rows`, Metal's `saddrows` and `src/vulkan/saddrows.comp`.
    - A block table: a `block_matrix` with `X` and `Y` `dense2D<float>`, in any scheme the block gemm decodes. The kernels are `mtl5_block_add_rows`, Metal's `sblockaddrows`, and Vulkan's `sblockgather.comp` built with `ADD_ROWS`, which reuses the row gather's decoder. Each weight is decoded as `gather_rows` decodes it.
    - Metal and Vulkan assume that separate buffer arguments do not alias. So a `Y` that is `X` or the table runs an in-place variant, `saddrows_inplace` or `sblockaddrows_inplace`, which reads and writes through the one buffer, as the in-place softmax does. CUDA and HIP make no such assumption, and their one kernel runs every in-place case.
    - The Vulkan profile counts the two kernels, either variant, as kernels 19 and 20.
  - **Tests:** `tests/unit/operation/test_add_rows.cpp` covers the host. `tests/unit/device/add_rows_cases.hpp` is shared by `test_{cuda,hip,metal,vulkan}_add_rows.cpp`. They cover every orientation, a 4096 × 1152 case (Gemma 3's patch grid), `Y` = `X`, a `Y` over the table's or `X`'s own buffer (a block table's bytes too), a `Y` that shows no storage, and all nine block schemes.
- **`pixel_shuffle(X, grid_w, s, Y)`: the patch merge of vision encoders, on the host and on the CUDA, HIP, Metal and Vulkan backends** (the first of issue 1148's three operations, for the vision encoder of branes-ai/synapse).
  - **What it computes:** `X` holds a `grid_w` × `grid_h` grid of patches, one row each (patch `(x, y)` at row `x + grid_w * y`). `Y` gets one row per `s` × `s` block, of `s² n` columns: row `bx + (grid_w / s) * by` holds patch `(bx s + dx, by s + dy)` at columns `(dy s + dx) n`. This is llama.cpp's `build_patch_merge_permute`, as synapse's `pixel_shuffle` computes it.
  - **Checks:** `grid_w` and `grid_h` must be multiples of `s ≥ 1`, and `Y` must be `(grid_w / s)(grid_h / s)` × `s² n`. Both throw `std::invalid_argument` before anything is written. A `Y` over `X`'s storage is filled through a temporary.
  - **On the GPU:** `X` and `Y` are `dense2D` of one value type in a backend's memory: float everywhere, and also double on CUDA and HIP. There is one thread per element of `Y`, in `Y`'s storage order, and the values are copied bit for bit. The kernels are `mtl5_{s,d}pixel_shuffle` (NVRTC/hipRTC), `spixelshuffle` (Metal) and `src/vulkan/spixelshuffle.comp`. The Vulkan profile counts the last as an 18th kernel.
  - **Tests:** `tests/unit/operation/test_pixel_shuffle.cpp` covers the host. `tests/unit/device/pixel_shuffle_cases.hpp` is shared by `test_{cuda,hip,metal,vulkan}_pixel_shuffle.cpp`, which check the device result against the host's in every orientation, with a `Y` over `X`'s own buffer.
    - Ran on the Jetson Orin (CUDA), the M2 (Metal) and lavapipe (Vulkan).
    - HIP was not run on a GPU.
- **Q4_0, Q5_0, F16 and BF16 weights in the GPU block gemv, gemm and row gather** (issue 1138, for the decoder of branes-ai/synapse#100, which ships GGUF weights in these formats).
  - **`ggml::q4_0`** (18-byte blocks of 32, `x = d (q - 8)`) and **`ggml::q5_0`** (22-byte blocks of 32, the fifth bits in a 32-bit `qh`, `x = d (q - 16)`) follow ggml's `block_q4_0` and `block_q5_0` and its `dequantize_row_*`. **`ggml::f16`** and **`ggml::bf16`** are block schemes of one element, two bytes each, as GGUF stores F16 and BF16 tensors; `ggml::bf16_to_float` widens bfloat16 bits.
  - **`device_block_scheme_v`** numbers them 5 to 8, so `mult(W, x, y)`, `mult(W, X, Y)` and `gather_rows(W, tokens, Y)` for a `block_matrix` in these schemes run in each backend's kernels (`sblockgemv.comp`, `sblockgemm.comp` and `sblockgather.comp`, the MSL kernels of the same names, and `mtl5_block_gemv`, `mtl5_block_gemm` and `mtl5_block_gather` on CUDA and HIP). An F16 or BF16 matrix has any column count: the gemv ends a row in a shorter unit of weights, and the gemm guards its last step of the inner index.
  - Tests: known blocks for each scheme from ggml's own formulas, and the new schemes in the shared device cases of the block gemv, gemm and gather, against `block_matrix_view`'s host decode on every backend. `mtl5_bench` has new entries: `blas2/block_gemv` for q4_0, q5_0, f16 and bf16, and `blas3/block_gemm` for q4_0 and f16.
- **A binary16 KV cache and causal grouped-query attention over it, on the host and on every GPU backend** (issue 1137, the last of its three PRs, for the decoder of branes-ai/synapse#100).
  - **`kv_append(K, V, Kc, Vc, pos0)`** (`operation/attention.hpp`) stores row `i` of `K` and `V`, rounded to binary16 (nearest, ties to even), as row `pos0 + i` of the caches: `dense2D<std::uint16_t>` holding the raw bits, as llama.cpp's default F16 cache does, one row per position of `n_kv_heads * head_dim`.
  - **`causal_attention(Q, Kc, Vc, head_dim, pos0, scale, O)`** gives row `i` of `Q`, at position `pos0 + i`, the softmax-weighted sum of `V` over the cache rows `0 .. pos0 + i`, query head `h` on KV head `h / (n_heads / n_kv_heads)`. One call serves a decode step or a masked prefill. The numbers follow ggml's CPU path as branes-ai/synapse ports it: `q` and the probabilities rounded to binary16, the softmax sum in double for `float`.
  - **`ggml::float_to_fp16(float)`** (`mat/ggml_schemes.hpp`) is the inverse of `fp16_to_float`, checked against `_Float16` on all 2^32 floats.
  - **On the GPU**, when every operand is in one backend's memory (`float` matrices, row-major caches): `skvappend.comp` and `sattention.comp`, the MSL `skvappend` and `sattention`, and `mtl5_kv_append` and `mtl5_attention` on CUDA and HIP, with `head_dim` up to 256. Each converts to and from binary16 in integer arithmetic, so Vulkan needs no 16-bit storage feature. The outputs differ from the host's by up to about 2^-11 of `sum_t p_t |V_t|`, when a probability rounds to the neighbouring binary16. The dispatch trace counts `kv_append_<backend>` and `attention_<backend>`; Vulkan's profiler has sixteen kernels.
  - Tests: `tests/unit/operation/test_attention.cpp` (against a copy of synapse's cache and attention for decode and prefill, causality, both orientations, one-based, O over Q, the checks), and the shared device cases `tests/unit/device/attention_cases.hpp` for each backend (`test_<backend>_attention.cpp`, new CI targets): caches equal to the host's bit for bit, outputs within 2e-3. `mtl5_bench` has a new entry, `elementwise/attention` (a decode step in Llama 3 8B's shape).
- **Rotary position embedding, on the host and on every GPU backend** (issue 1137, the second of its three PRs, for the decoder of branes-ai/synapse#100).
  - **`rope(X, head_dim, pos0, theta_scale[, freq_factors][, mode][, scaling])`** (`operation/rope.hpp`) rotates every head of every row of `X` in place; row `i` is at position `pos0 + i`, so one call serves a decode step or a prefill. Pair `k` turns by `theta_k = (pos0 + i) theta_scale^k / freq_factors(k)`, the power built by repeated multiplication as ggml builds it.
  - **`rope_mode::normal`** pairs `(x[2k], x[2k + 1])`, as GGUF stores Llama's Q and K; **`rope_mode::neox`** pairs `(x[k], x[k + head_dim / 2])`, as in Qwen2. **`rope_scaling`** carries YaRN's `freq_scale`, `ext_factor`, `attn_factor` and correction dimensions, applied operation for operation as ggml's `rope_yarn`; the default is plain RoPE. `rope_theta_scale(base, head_dim)` and `rope_yarn_corr_dims(...)` compute the parameters in float, as ggml does.
  - **On the host** the arithmetic is in `X`'s value type, and for `float` it matches branes-ai/synapse's port of ggml's CPU kernel. `head_dim` must be even, nonzero and divide the column count, the factors must number `head_dim / 2`, and the last position must fit in `std::size_t` (`std::invalid_argument`).
  - **On the GPU**, when `X` and the factors are in one backend's memory: `float` everywhere and `double` on CUDA and HIP, through one kernel per backend (`srope.comp`, the MSL `srope`, `mtl5_srope` and `mtl5_drope`), each building the angle as the host does. The Vulkan shader computes its own `sin` and `cos`, because GLSL's are specified only on [-π, π]. It reduces by π/2 in seven parts below 2^20 and by Payne and Hanek's method above, and stays within 1.6e-7 of them at any angle. The Metal library now also selects the precise math functions on the macOS 15 and iOS 18 SDKs, where safe math mode alone left `sin`, `cos`, `log` and `erfc` fast. The dispatch trace counts `rope_metal`, `rope_cuda`, `rope_hip` and `rope_vulkan`; Vulkan's profiler has a fourteenth kernel, `srope`.
  - Tests: `tests/unit/operation/test_rope.cpp` (against a copy of synapse's kernel and against the angle formula in double, both layouts, factors, YaRN, prefill rows, both orientations, one-based, the checks), and the shared device cases `tests/unit/device/rope_cases.hpp`, instantiated for each backend (`test_<backend>_rope.cpp`, new CI targets), within a bound of a few ulps of the largest angle, and at angles from 2^20 to 3e9 within a few float ulps. `mtl5_bench` has a new entry, `elementwise/rope` (f32 and f64).
- **Element-wise multiply, attention temperature and a quantized row gather, on the host and on every GPU backend** (issue 1137, the first of its three PRs, for the decoder of branes-ai/synapse#100).
  - **`residual_mul(C, R)`** computes `C = C .* R`, and **`glu(C, act, R)`** computes `C = act(C) .* R`: a gated linear unit's gate, as in SwiGLU (`glu(gate, activation::silu, up)`). Both are the epilogue with the residual multiplied instead of added: `epilogue(C, b, act, R, residual_op::mul)` computes `C = act(C + b) .* R`. `residual_op::add`, the default, keeps the old behaviour.
  - **`attention_temperature(X, pos0, scale, floor_len)`** multiplies row `i` of `X` by `1 + scale * log(floor((pos0 + i) / floor_len) + 1)`: the per-position query temperature of Llama 4's attention (`attn_temperature_tuning`), as synapse computes it. `floor_len == 0`, or a last position `pos0 + rows - 1` past `std::size_t`, throws `std::invalid_argument`. In the epilogue it is applied last, after the residual. Each path instantiates only its own functions: an activation needs no `log`, and the temperature no `exp` or `erfc`.
  - **`gather_rows(W, tokens, Y)`** (`operation/gather_rows.hpp`) writes row `tokens[i]` of a block-quantized table `W` (mxint8, mxfp4, q8_0, q4_k or q6_k), decoded, into `Y(i, :)`: an embedding lookup from a GGUF table. `W` is a `block_matrix_view` or a `block_matrix`; `tokens` is a host `std::span<const std::uint32_t>`. `Y` must have `tokens.size()` rows and `W`'s columns (`std::invalid_argument`), and every token must be a row of `W` (`std::out_of_range`), both checked before anything is written. `Y` may be one-based, of either orientation, and of any value type on the host. A `Y` over a view's own bytes is filled through a temporary, and tokens over `Y`'s storage are copied before the first row is written.
  - **On the GPU,** `residual_mul`, `glu` and `attention_temperature` run in each backend's epilogue kernel (`sepilogue.comp`, the MSL `sepilogue`, `mtl5_sepilogue` and `mtl5_depilogue`). `gather_rows` runs when `W` and a `dense2D<float>` `Y` are in one backend's memory, through a new kernel per backend (`sblockgather.comp`, the MSL `sblockgather`, and `mtl5_block_gather` for NVRTC and hipRTC), which decodes each weight as that backend's block gemm does. The token ids are copied to the device for each call.
  - **The dispatch trace** counts `block_gather_metal`, `block_gather_cuda`, `block_gather_hip` and `block_gather_vulkan`. Vulkan's profiler has a thirteenth kernel, `sblockgather`.
  - Tests: `tests/unit/operation/test_epilogue.cpp` (the multiplied residual and `glu`, one-based and over a custom number type; the temperature against synapse's formula, one-based; the activations over a type with no `log`, the temperature over one with no `exp`), `tests/unit/operation/test_gather_rows.cpp`, and the shared device cases `tests/unit/device/epilogue_cases.hpp` and `tests/unit/device/block_gather_cases.hpp`, instantiated for each backend (`test_<backend>_block_gather.cpp`, new CI targets).

### Fixed

- **`schur` keeps Q orthogonal in posits, and converges in 16-bit floating-point types** (issue 1231). `eigen` and, for the second part, `eigenvalue` share the code.
  - **Orthogonality:** `lanv2` normalized the rotation of a 2×2 block by a length that can be as small as eps, where a posit has few bits. In `posit<64,2>` ‖QᵀQ − I‖ reached 38,200 eps. Each pair is now scaled by an exact power of two to [1, 2) first, in place of `dlanv2`'s rescaling near underflow and overflow, and the worst is 41 eps.
  - **Convergence:** in a type whose range is not much wider than 1/eps, rounding can keep a subdiagonal entry above eps times its diagonal neighbours for ever, and the iteration threw. Where it would give up, it now also deflates an entry below eps max |h_ij|, which is backward stable, whatever `tol` the caller gave. Half precision and its Hilbert matrices are the example.
  - **Built-in types:** the results of `schur` and `eigenvalue` are bit-identical to before for `float`, `double` and `long double`, on 12,000 random, graded, cyclic, Hilbert, near-defective and scaled matrices each.
  - **Tests:** `test_schur_rounded_types.cpp` runs `lanv2`, `schur` and `eigenvalue` on two stand-ins, a type with tapered precision and one with half's range, and checks the last deflation test on its own.
- **A posit solve that breaks down to NaR is no longer reported as converged.**
  - **The cause:** a posit's NaR is equal to itself and less than every number, so it passed the residual test `r <= tol`. With a NaR in `b`, all ten Krylov solvers returned 0, converged, without a step. With one from the preconditioner most of them did, with a NaR in `x`. `power_iteration` set `converged`. IEEE-like types, LNS and takum, whose NaN is unordered, were not affected.
  - **The change:** `basic_iteration` ends with `non_finite` (6) on a NaR, as it does on a NaN. So does `gmres` for a NaR in `M^-1 r0`. A new `detail::is_nan_value` also compares with `numeric_limits<T>::quiet_NaN()`; for the built-in types it is `a != a`, as before.
  - **Norms:** `infinity_norm` of a posit vector, and the matrix norms that take a maximum, dropped a NaR. They return it now.
  - **Tests:** `test_nar_residual.cpp` runs every solver on `nar_shim`, a double with a posit's NaR, and requires the error code and the iteration count that an unordered NaN gives.
- **Vulkan: a product of a few columns by `A`'s rows with an inner index below 128 runs the gemm, not `sgemmfew.comp`** (issue 1197).
  - **The cause:** the #1104 test's tall product, 4,194,305 × 4 times 4 × 4, lost the Adreno 623 intermittently. Since #1160 it ran `sgemmfew.comp`, not the gemm the test was written for, in one dispatch of about 1.5 s: that shader's default variant computes 4 rows a workgroup whatever `k` is, at about 1.45 µs each from k = 4 to 64. The Adreno's driver loses the device after about a second.
  - **The change:** `mtl5_vulkan_sgemm` runs the gemm when the default variant would see `k` below 128 and the gemm's workgroups across fit the device. The gemm was faster there, at 2 to 8 columns (50 ms against 97-101 at k = 64 with a 64 MiB `A`), and the two tied at 128. The gemm keeps each submission within the dispatch budget: the test's product is 2 submissions of 53 ms. From 128 on, the longest `sgemmfew` dispatch one binding allows took 107 ms. The `TRANSPOSED` variant, 64 rows a workgroup, runs at any `k`. `mtl5_vulkan_set_few_min_inner` changes the bound, for tests and measurements.
  - **And by rows, `sgemmfew` keeps to the dispatch budget:** where the gemm cannot run a product (2 rows times a column-major `B` of 65535 × 128 + 1 columns needs 65536 of its tiles across), a short `k` still runs `sgemmfew`, whose rows now go in blocks, each its own dispatch. A workgroup counts as 2 × 64 × (k + 650) FLOPs, which gives about 70 ms a block on the Adreno at the default budget; that product took about 3 s in one dispatch and lost the device.
  - **Tests:** the #1104 test checks that its product ran on the gemm, which it did not before; a new test checks the route on each side of 128, the wide product, and the blocks under small budgets; the #1160 test sets the bound to 0, so it still covers `sgemmfew.comp` at every `k`.

- **`pixel_shuffle` goes through a temporary for a result that shows no storage** (issue 1190).
  - **The cause:** its host path took an `X` with no visible storage (an expression) as possibly overlapping `Y`, but not a `Y` with none, such as a writable adapter over `X`'s elements. The copy then wrote `Y`'s rows over patches of `X` not yet read.
  - **The change:** `pixel_shuffle_may_alias` takes either side showing no storage as overlapping, as `add_rows` and `self_attention` do. The check `detail::shows_storage` moves to `detail/same_object.hpp`, replacing the copies in `add_rows.hpp` and `self_attention.hpp`. The GPU dispatch takes only `dense2D` results, so it cannot reach such a `Y`.

- **Benchmarks: the vendor builds' level-1 rows time MTL5's SIMD loops, not its scalar fallback** (issue 1203).
  - **The cause:** since #773 a BLAS build runs `dot`, `axpy`, `nrm2` and `scal` through MTL5's own loops, but `run_sweeps.sh`, `run_sweeps.ps1`, `platform.sh` and `platform.ps1` built the vendor variants without Highway. Their sidecars say `simd_backend=scalar`, and their level-1 rows timed the scalar loop, the same in every vendor build.
  - **The change:** the vendor variants (`openblas`, `blis`, `mkl`, `aocl`, and the platform harness's `blas`) get each script's `native-fast` SIMD flags, Highway and the arch flags, without `MTL5_NATIVE_FAST_GEMM`, so levels 2 and 3 still call the vendor.
  - **The published pages:** `cpu_page.py` notes under `dot` the machines whose `blas` session was scalar; that is all five on `unified-memory-cpus.md` until they are measured again.

- **Windows: a BLAS or LAPACK given by its path no longer breaks configure** (part of issue 1113). A library given as `-DBLAS_LIBRARIES=C:\...\x.lib`, as `benchmarks/run_sweeps.ps1` gives every vendor, kept its backslashes, and the configure probes (since `gemmt`'s, #660) write it into a generated CMakeLists.txt, where `\U` is a syntax error (seen with CMake 4.4). `BLAS_LIBRARIES` and `LAPACK_LIBRARIES` now take forward slashes on Windows, after FindLAPACK too, which sets `BLAS_LIBRARIES` from the cache again.

- **mtl5_bench capability card:** even-count medians now average the two middle values; cards written before this fix overstate them (issue 1011).
- **Vulkan: a long row no longer loses the Adreno's device in the row norms, softmax and reductions** (issue 1170).
  - **The cause:** `srownorm.comp`, `srowsoftmax.comp` and `srowreduce.comp` give a row to one workgroup of 64 invocations, in one dispatch. On the Adreno 623 the layer norm costs about 30 ns an element that way, so a row of 2^25, which fits one binding, took about a second. The `msm` driver loses the device after about a second, and `vulkan_test_vulkan_row_norm`'s row of 2^25 failed in 3 to 8 of 10 runs.
  - **The change:** a row longer than 64 * 1024 elements runs new `_split` shaders. Each block of 64 * 1024 is its own workgroup, then one workgroup per row combines the blocks' results, and each pass is its own dispatch. The layer norm's rescan of a row that overflows or underflows also runs on the device: a second round of its passes does work only for the rows that need it. Shorter rows keep the one-workgroup shaders, and their results are unchanged. A long row's sums run in a different order, so its results may change in the last bits.
  - **Read-only bindings:** every split pass reads its input through a read-only binding, Y's own elements in place, and writes Y through another. On the Adreno 623, reading through a read-write binding was several times slower: 370 ms for a softmax of 2^25 against 47.
  - **Adreno 623, one row:**

    | elements | layer norm | RMS norm | softmax | row sum |
    |---|---:|---:|---:|---:|
    | 2^20 | 31.7 → 3.7 ms | 18.3 → 2.5 ms | 26.1 → 2.4 ms | 7.6 → 0.5 ms |
    | 2^22 | 126.6 → 11.2 ms | 72.6 → 6.8 ms | 105.1 → 6.1 ms | 30.5 → 1.1 ms |
    | 2^24 | 506.6 → 43.7 ms | 288.4 → 26.4 ms | 420.8 → 24.0 ms | 121.3 → 4.2 ms |
    | 2^25 | about 1 s → 86.0 ms | about 580 → 50.9 ms | about 840 → 47.1 ms | about 240 → 8.5 ms |

  - **For tests:** `mtl5_vulkan_set_row_block` sets the block, and `mtl5_vulkan_row_split_runs` counts the operations that ran split. `tests/unit/vulkan/test_vulkan_row_split.cpp` compares every split operation with the host's, in both orientations, in and out of place, with the causal mask, the rescan, and many submissions.

- **`convert`, `project_onto` and `embed_into` take one-based (`f_index`) matrices** (issue 1143).
  - **`convert(src, dst)`** read `src` and wrote `dst` from index 0, which for `f_index` is `to_internal(0) = SIZE_MAX`. With a one-based matrix on either side it threw `std::out_of_range` with bounds checking on, and was undefined behaviour without it. Each side is now addressed from its own index base, by position, as in issue 1142, so a one-based matrix converts into a zero-based one and back. A view of one (`trans(A)`) works too. The out-of-place `convert<T>(src)` still returns a zero-based `dense2D<T>`.
  - **`project_onto` and `embed_into`** (`operation/projection.hpp`): the matrix overloads, scaled and unscaled, took only `dense2D<Source>` with the default parameters. A one-based or column-major source found no overload. They now take any host `dense2D<Source, P>` and return a `dense2D<Target>` with `P`'s orientation and index base, owning its elements. A default `dense2D<Source>` still gives `dense2D<Target>`.
  - Tests: `tests/unit/operation/test_convert_projection_one_based.cpp`, in both orientations. It covers `convert` across bases, the out-of-place `convert<float>`, a `trans(A)` source, and the four `project_onto` and `embed_into` overloads, checking the result's type, base and values (the scaled `int8` projection saturates). Without the fix, the `convert` cases throw and the projection cases do not compile.
- **Assigning a matrix expression works when either side is one-based (`f_index`)** (issue 1142). `dense2D`'s expression constructor, `operator=`, `+=` and `-=` read the expression and wrote the matrix from index 0, which for `f_index` is `to_internal(0) = SIZE_MAX`. So `dense2D<double> C = 2.0 * A` with a one-based `A`, or `D = 2.0 * Z` with a one-based `D`, threw `std::out_of_range` with bounds checking on and was undefined behaviour without it.
  - **Each side is addressed from its own base**, by position: the (r, c)-th element counted from 0 is read from the expression at its operands' base (`detail::index_base_of`) and written to the matrix at its own. So an expression can go into a matrix of the other base.
  - **The aliased path** (`A = A + trans(A)`, issue 824) and its temporary copy back by position too. The alias test compares storage, not indices, so the base does not hide an alias.
  - **`fused_assign`, `fused_plus_assign` and `evaluate`** (`operation/fuse.hpp`, `operation/lazy.hpp`) had the same loops and take both bases as well. `evaluate` still returns a zero-based `dense2D`.
  - Vector expressions are not affected: `dense_vector` has no index base.
  - Tests: `tests/unit/mat/test_expr_assign_one_based.cpp`, in both orientations. It covers the constructor, `=`, `+=` and `-=` across bases, `2.0 * trans(A)`, the aliased `A = A + trans(A)`, `+=` and `-=`, and the fused and `evaluate` paths. Every case fails without the fix.
- **`mult` and `A * x` take one-based (`f_index`) dense operands** (issue 1133). Every gemm and gemv kernel addressed its operands from index 0, which for `f_index` is `to_internal(0) = SIZE_MAX`. A one-based `A`, `B` or `C`, or a view of one (`trans`, `upper`, `lower`, `strict_upper`, `hermitian`, `banded`), threw `std::out_of_range` with bounds checking on and was undefined behaviour without it.
  - **A one-based dense2D** goes into `mult(A, B, C)` and `mult(A, x, y)` as a zero-based, non-owning view of its elements, before any dispatch. So the generic, threaded, BLAS, SIMD and device paths all take it. The view shares the operand's storage, so a `C` over `A` still goes through a temporary.
  - **A view of one** is read through an adaptor that shifts its indices by the base, on the generic path.
  - **An expression over one** (`2.0 * A`, `A + A`, `-A`) has its operands' base. The gemm's dense copy of an expression operand reads it from that base. `mat_mat_times_expr` counts its inner index from it. An elementwise expression over operands of different bases does not compile: it reads both at the same indices.
  - **The gemv evaluates an expression operand into a dense copy first**, as the gemm does (issue 886). `storage_overlaps` cannot see the storage behind an expression, so `mult(A + A, x, y)` with a `y` over `A`'s storage wrote `y` while still reading `A`: `[6, 20]` for `[6, 14]`. This held for zero-based operands too.
  - **The gemv's BLAS gate requires one element type**, as the gemm's does. With BLAS linked, a `float` matrix with `double` vectors reached `?gemv`, which has no such overload, and did not compile. It now takes the generic kernel.
  - **`A * x`**, its own loop, reads `A` from its index base.
  - **The quantized gemm** (`operation/block_mult.hpp`) takes a one-based `X` too, dense or a view; it already took a one-based `Y`.
  - **`detail::index_base_of<M>()`** moved from `operation/row_reduce.hpp` to `detail/index.hpp`, so `A * x` can use it. It now honours a type's own `index_base`. `map_view` declares 0, since its indices are positions in its maps: `row_sum` of a `mapped` one-based matrix read one past each map.
  - **`mapped`** checks a map entry against the matrix's own indices: 1 to n for a one-based matrix. It rejected n and accepted 0.
  - Tests: `tests/unit/operation/test_mult_one_based.cpp` covers:
    - the issue's table one operand at a time and all at once, in float, double and int32;
    - both orientations, and sizes past the small-matrix paths;
    - the views above, expressions, `A * B`, `A * x` and `mult(A, A, A)`;
    - `mapped` over a one-based matrix.

    `test_block_gemm.cpp` adds a one-based `X` and a transposed one. `compile_fail/mult_mixed_index_base_expression.cpp` checks the refusal. Every new case fails without the fix.

## [5.30.0] - 2026-12-21

Features since 5.29.0, so it is a minor release. The main one is the device operations a transformer stage needs on a GPU (for branes-ai/embodied-ai-workloads#6), each on the host and on the CUDA, HIP, Metal and Vulkan backends:
- quantized gemv and gemm with GGML's Q8_0, Q4_K and Q6_K formats in-tree, decoded inside the kernel (issue 1124);
- batched and strided gemm (issue 1119);
- row reductions, row-wise softmax with a causal mask, and layer and RMS norm (issues 1123, 1120, 1121);
- bias add, GELU, SiLU and residual add on a gemm's result (issue 1122).

Also:
- the symmetric eigensolver and the SVD on CUDA (issue 1087);
- the Vulkan backend on Qualcomm's own driver, and a faster `strsm.comp` for the Vulkan factorizations (issue 1088);
- MTL5 on a C++ library without threads, for microcontrollers (issue 1114).
- `MTL_TREE_DUMP`, which prints an expression-template tree for debugging (#1118).

The fixes: the iterative solvers, the GPU backends and the sweep 1096 follow-ups (issues 1103, 1104, 1105), and `mtl5_bench`'s Vulkan buffer limit.

One source incompatibility (issue 1103): the smoothers `sor`, `backward_sor`, `symmetric_sor`, `gauss_seidel`, `backward_gauss_seidel`, `symmetric_gauss_seidel` and `jacobi`, and the `ssor` preconditioner, no longer take a temporary matrix, since they keep a reference to it. A call such as `sor(A + B)` used within one full expression compiled before and no longer does: keep the matrix in a named variable, or use the coordinate2D forms, which keep a copy. By the version policy a breaking change is a MINOR release; MAJOR stays at 5.

### Added

- **`MTL_TREE_DUMP(expr, os)` prints an expression-template tree** (#1118, by @avikde). `mtl/debug/expr_tree.hpp` turns each node type of a matrix expression into a readable name and walks the tree through the operand accessors, drawing it with ASCII connectors: `2.0 * A + B - C` prints its `-`, `+` and `*` nodes down to the `dense2D` leaves. Under `NDEBUG` the macro expands to nothing, and neither the expression nor the stream is evaluated. `examples/expression_concepts.cpp` prints its nested tree with it.
- **Quantized gemv and gemm on the GPU: GGML's Q8_0, Q4_K and Q6_K, and the MX schemes, decoded inside the kernel, on the CUDA, HIP, Metal and Vulkan backends** (issue 1124, for branes-ai/embodied-ai-workloads#6). `mult(W, x, y)` and `mult(W, X, Y)` with a block-quantized `W` read its weights in their encoded form: they are never expanded into floats in memory.
  - **GGML's formats in-tree.** `mtl::ggml::q8_0`, `q4_k` and `q6_k` (`mtl/mat/ggml_schemes.hpp`) are BlockSchemes ported from ggml and pinned to the GGUF byte layout, each with `decode` and `decode_element`. `ggml::fp16_to_float` decodes binary16 exactly, subnormals included. This reverses #629's decision to leave GGML's formats with their consumer: a GPU kernel can only decode a layout it knows. The decoders match synapse's `dequantize` bit for bit over random blocks, NaN and infinite scales included. `THIRD_PARTY_NOTICES.md` carries ggml's MIT license.
  - **`mat::block_matrix<S, Space>`** (`mtl/mat/block_matrix.hpp`) owns a copy of a `block_matrix_view<S>`'s bytes in a memory space: the host's, or a GPU backend's device or shared memory. On the host, `view()` gives the bytes back as a view, and `mult(W, x, y)` (`mtl/operation/block_mult.hpp`) is the view's.
  - **On the GPU,** `W` and two `dense_vector<float>` in one backend's memory run there, in one kernel per backend: `sblockgemv.comp` on Vulkan, the MSL kernel `sblockgemv` on Metal, and `mtl5_block_gemv` in the CUDA C++ source that NVRTC and hipRTC compile. One workgroup takes a row, 32 weights at a time, so a row of a few large Q4_K blocks keeps its threads busy. The kernels decode mxint8, mxfp4, q8_0, q4_k and q6_k (`device_block_scheme_v`, `mtl/detail/device_block_schemes.hpp`), building the binary16 and E8M0 scales from their bits. A `y` over `x`'s storage goes through a temporary, and a `y` of the wrong size is refused with `std::invalid_argument`.
  - **The gemm,** `mult(W, X, Y)`, computes `Y = W X` for a `block_matrix_view` or a `block_matrix` `W` (m x k) and matrices `X` (k x n) and `Y` (m x n) of either orientation: a prefill's activations, tokens x features row-major, are `X` column-major. On the host `W` is decoded 64 rows at a time into a tile that `mult` multiplies by `X`, so the product runs at the dense gemm's rate, in the common type of float and `X`'s elements. On a GPU, with `X` and `Y` `dense2D<float>` in the backend's memory, a workgroup of 256 threads (128 on Vulkan, the most it guarantees) computes a 32 x 32 tile of `Y`, decoding the tile's weights into shared memory 32 steps of k at a time: `sblockgemm.comp` on Vulkan, the MSL kernel `sblockgemm` on Metal, and `mtl5_block_gemm` for NVRTC and hipRTC. On Vulkan a long product is split into submissions within the dispatch budget, as `sgemm.comp`'s are, each part continuing the sums in `Y`. A `Y` over `X`'s storage, or over the encoded bytes on the host, is computed through a temporary, an `X` that is not a `dense2D` (an expression such as `Y + Y`) is evaluated once before the tiles, and mismatched sizes are refused with `std::invalid_argument`.
  - **The dispatch trace** counts `block_gemv_{metal,cuda,hip,vulkan}` and `block_gemm_{metal,cuda,hip,vulkan}`. Vulkan's profiler has an eleventh and a twelfth kernel, `sblockgemv` and `sblockgemm`.
  - **Benchmark:** `mtl5_bench` measures `blas2/block_gemv` and `blas3/block_gemm` (an n x n `W` times 64 tokens) on the host, with Q4_K and Q8_0 weights, their bytes the encoded size.
  - **Tests.** `test_ggml_schemes` checks each GGML decoder on a hand-built block, `decode_element` against `decode` bit for bit, `fp16_to_float` on its special values, and `block_matrix` on the host. One set of device cases, `tests/unit/device/block_gemv_cases.hpp`, runs on each backend: every scheme, rows of 3 blocks and of more units than a workgroup has threads, shared memory, `y` over `x`, an empty `W` and a wrong size. A result is checked against the host's decode summed in double, to within `1e-5` of the sum of the products' magnitudes. `test_block_gemm` checks the host gemm across the tile edge, in both orientations, in double, through `block_matrix`, with `Y` over `X`, on empty shapes and against wrong sizes; `tests/unit/device/block_gemm_cases.hpp` runs the device gemm on each backend in every scheme and three orientation mixes, with a shared `W` and device operands, `Y` over `X`, and empty shapes, and on Vulkan a product split into 72 submissions gives the one-submission result bit for bit.
- **Batched and strided gemm, on the host and on the CUDA, HIP, Metal and Vulkan backends** (issue 1119, for branes-ai/embodied-ai-workloads#6). One call computes `C_i = alpha op(A_i) op(B_i) + beta C_i` for every i, as attention does once per head (`mtl/operation/mult_batched.hpp`).
  - **Two forms.** `mult_strided_batched(alpha, A, B, beta, C, batch[, op_a, op_b])` takes operands that hold their batch stacked along their rows, the layout of a `[batch, rows, cols]` tensor. `mult_batched(alpha, A, B, beta, C[, op_a, op_b])` takes ranges of matrices (a `std::vector`, a `std::span`, ...) of one shape each. Each form has an `alpha = 1`, `beta = 0` overload without the flags.
  - **Transposes are flags,** `gemm_op::none` or `gemm_op::trans`, rather than `trans()` views: a device matrix has no host element access, which `trans()` needs, and the flags map straight onto the libraries' transpose arguments.
  - **Conventions.** As in BLAS, `beta == 0` does not read `C` and `alpha == 0` (or an empty inner dimension) does not read `A` or `B`. Every input is read as it was before the call, even when a result shares its storage: such an input is copied first. Two results over one storage are refused with `std::invalid_argument` where the storage can be seen (a result type that exposes none is seen only as the same object), as are mismatched shapes and a row count that `batch` does not divide. A const or read-only result does not compile, nor does a range that returns device matrices by value: the device call keeps their handles.
  - **On the GPU,** operands all in one backend's memory run there in one library call: `cublas?gemmStridedBatched` and `cublas?gemmBatched` on CUDA, the rocBLAS equivalents on HIP (float and double), and on Metal one `MPSMatrixMultiplication` per product, all encoded into one command buffer and submitted once (float, any orientation). On the host each product goes through `mult`, so dense operands keep its BLAS and native kernels. On Vulkan each product runs through MTL5's own `sgemm.comp`, with its split of a long inner index, and all of them are recorded into as few submissions as the dispatch budget allows: straight into `C_i` for `alpha = 1, beta = 0`, through the shader's update build for `beta = 1`, and otherwise into one scratch block that `saxpy2d.comp` scales into `C_i` (float, any orientation). `saxpy2d.comp` no longer reads `X` when `alpha = 0`, so `C = beta C` keeps an infinity in `C`.
  - **The dispatch trace** counts `gemm_strided_batched_{metal,cuda,hip,vulkan}` and `gemm_batched_{metal,cuda,hip,vulkan}`.
  - **Benchmark:** `mtl5_bench` measures `blas3/gemm_strided_batched`, attention's scores `Q_i K_i^T / 8` with `d_head = 64`, in f64 and f32.
  - **Tests.** `test_mult_batched` checks every transpose combination against a per-product reference, alpha and beta, what `beta == 0` and `alpha == 0` leave unread, column-major and one-based operands, results over inputs, and the refusals. One set of device cases, `tests/unit/device/mult_batched_cases.hpp`, runs on CUDA, HIP and Metal.
- **Bias add, GELU, SiLU and residual add on a gemm's result, on the host and on every GPU backend** (issue 1122, for branes-ai/embodied-ai-workloads#6). `epilogue(C, b, act, R)` computes `C = act(C + b) + R` in one pass over `C`, the bias broadcast over the rows, as a transformer's layers apply them after a gemm; `epilogue(C, b, act)` leaves out the residual (`mtl/operation/epilogue.hpp`). Each part is also its own call: `bias_add(C, b)`, `gelu(C)` (the erf form) or `gelu(C, gelu_approximation::tanh)`, `silu(C)` and `residual_add(C, R)`. `act` is one of `activation::identity`, `gelu`, `gelu_tanh` and `silu`.
  - **Accuracy:** every activation is computed as `x s(x)`, with `s` the normal CDF from `erfc` or a sigmoid taken as `e^z / (1 + e^z)` below 0 (GELU's tanh form is a sigmoid, since `1 + tanh(u) = 2 / (1 + e^-2u)`). Far below zero the result keeps its relative accuracy, where `1 + erf` or `1 + tanh` would cancel it to 0, and `-inf` maps to the limit 0 rather than to NaN.
  - **On the GPU,** when `C`, `R` and `b` are in one backend's memory: `float` everywhere and `double` on CUDA and HIP, through one kernel per backend (a Vulkan shader `sepilogue.comp`, an MSL kernel, and the CUDA C++ source that NVRTC and hipRTC compile). GLSL and MSL have no `erf`, so their kernels use a float `erfc` with a fractional error below 1.2e-7. A `b` or an `R` over `C`'s storage, `C` itself included, is copied first. Folding the epilogue into the gemm kernel itself is left for later. The issue's f16 input waits for an f16 element type.
  - **The dispatch trace** counts `epilogue_metal`, `epilogue_cuda`, `epilogue_hip` and `epilogue_vulkan`. Vulkan's profiler has a tenth kernel, `sepilogue`.
  - **Benchmark:** `mtl5_bench` measures `elementwise/epilogue` (bias, GELU and residual) in f64 and f32.
  - **Tests.** `test_epilogue` checks each activation against its formula, the fused pass against the parts in turn, special values and the accuracy at -10, operands over the result's storage, and float, column-major and one-based operands. One set of device cases, `tests/unit/device/epilogue_cases.hpp`, runs on each backend.
- **Layer norm and RMS norm over each row, on the host and on every GPU backend** (issue 1121, for branes-ai/embodied-ai-workloads#6). `row_layer_norm(X, gamma, beta, Y, eps)` sets each row of `Y` to `(x - mean) / sqrt(var + eps) * gamma + beta`, with the row's population variance, and `row_rms_norm(X, gamma, Y, eps)` to `x / sqrt(mean(x^2) + eps) * gamma` (`mtl/operation/row_norm.hpp`). `gamma` and `beta` are vectors of the row length, and `Y` may be `X`.
  - **Accuracy:** the variance is the mean of `(x - mean)^2`, a second pass over the row, which does not cancel as the mean of squares minus the squared mean does. On the host and on each GPU thread the sums are taken in blocks of 1024 terms, as the softmax's are, so a long float row keeps its small terms. A row whose sum or sum of squares overflows, though its norm does not (a float row of `1e19`s), is summed again scaled by a power of two near its largest magnitude, as `two_norm` is (#690); so is a row whose squares underflow (a float row of `1e-30`s), or whose `q/n + eps` overflows. An ordinary row is never rescanned, so its result is the unscaled formula's. The layer norm's deviations are taken from the row's first element and then from their mean, so a constant row's are exactly 0 and it normalizes to `beta`, even where its float mean rounds off its value; the deviation pass also sums the deviations, which correct the mean and the sum of squares for what that rounding lost (the corrected two-pass algorithm). The norms take ordered element types: a complex matrix is refused at compile time.
  - **`row_softmax` with a 16-bit size type** no longer loops forever on a row wider than 64,512 columns: its block loop's next start wrapped the counter. The norms' block loop is written the same way.
  - **On the GPU,** when the matrices are `dense2D`s and `gamma` and `beta` `dense_vector`s in one backend's memory: `float` everywhere and `double` on CUDA and HIP. One kernel serves both norms: a Vulkan shader `srownorm.comp`, an MSL kernel, and the CUDA C++ source that NVRTC and hipRTC compile, each with an in-place variant on Vulkan and Metal, as the softmax has. Vulkan's fourth buffer binding, until now the result again, can now carry a fourth operand, `beta`. The issue's f16 input waits for an f16 element type.
  - **The dispatch trace** counts `row_norm_metal`, `row_norm_cuda`, `row_norm_hip` and `row_norm_vulkan`. Vulkan's profiler has a ninth kernel, `srownorm`.
  - **Benchmark:** `mtl5_bench` measures `elementwise/row_layer_norm` and `elementwise/row_rms_norm` in f64 and f32.
  - **Tests.** `test_row_norm` checks the host operation against the formulas, in place, over shared storage, on a row with a large offset, and on a float row longer than 2^24. One set of device cases, `tests/unit/device/row_norm_cases.hpp`, runs on each backend: sizes off the workgroup size, mixed orientations, shared memory, 70,000 rows, in place, a long row whose small squares a single float sum would lose, rows whose sums overflow or whose squares underflow, a constant row with a large mean, and wrong sizes.
- **Row-wise softmax on the host and on every GPU backend** (issue 1120, for branes-ai/embodied-ai-workloads#6). `row_softmax(X, Y)` sets each row of `Y` to the softmax of that row of `X`, with the row's maximum subtracted first so that no exponential overflows (`mtl/operation/row_softmax.hpp`). `Y` may be `X`, for the softmax in place.
  - **A causal mask:** `row_softmax(X, Y, causal{offset})` spreads row `i` over its columns `j <= i + offset` and sets the rest of the row to 0, as a decoder's attention needs. `causal{}` is the square lower-triangular mask; a block of queries after `offset` earlier positions passes that count.
  - **Special values follow the formula:** a NaN in a row's kept columns makes the row NaN, a -inf has probability 0, and a row that is all -inf, or has a +inf, is NaN.
  - **On the GPU,** when `X` and `Y` are `dense2D`s in one backend's memory: `float` everywhere and `double` on CUDA and HIP, through the same kernel mechanism as the row reductions (a Vulkan shader `srowsoftmax.comp`, an MSL kernel, and the CUDA C++ source that NVRTC and hipRTC compile). One workgroup takes a row in three passes: its maximum, the sum of the exponentials, then the scaled exponentials. A fused one-pass kernel can replace them later without changing the API. The softmax in place has kernels of its own on Vulkan and Metal, over one buffer, since both assume that two buffer arguments do not alias. The issue's f16 input waits for an f16 element type, as the row reductions' does.
  - **The dispatch trace** counts `row_softmax_metal`, `row_softmax_cuda`, `row_softmax_hip` and `row_softmax_vulkan`. Vulkan's profiler has an eighth kernel, `srowsoftmax`, and `examples/vulkan/vulkan_profile.cpp` now names the seventh and eighth, which it was missing.
  - **Benchmark:** `mtl5_bench` measures `elementwise/row_softmax` in f64 and f32.
  - **Tests.** `test_row_softmax` checks the host operation against the formula. One set of device cases, `tests/unit/device/row_softmax_cases.hpp`, runs on each backend: sizes off the workgroup size, mixed orientations, shared memory, 70,000 rows, masks, in place, special values and empty matrices.

- **Row reductions on the host and on every GPU backend** (issue 1123, for branes-ai/embodied-ai-workloads#6). `row_max(A, r)`, `row_sum(A, r)` and `row_sum_squares(A, r)` set `r[i]` to the maximum, the sum or the sum of squares of row `i` of `A` (`mtl/operation/row_reduce.hpp`). Softmax (issue 1120) and the layer and RMS norms (issue 1121) will be built on them.
  - **On the host,** for any `Matrix` and `Vector`. The row sums take an `Accumulator` (#585), as `sum` does. `row_max` keeps a NaN, as `max` does (#690), and refuses a matrix that has rows but no columns.
  - **On the GPU,** when `A` and `r` are a `dense2D` and a `dense_vector` in one backend's memory. These are MTL5's first kernels of its own on CUDA, HIP and Metal:
    - Vulkan: a new shader, `src/vulkan/srowreduce.comp`;
    - Metal: an MSL kernel compiled at first use;
    - CUDA and HIP: one CUDA C++ source, `interface/device_kernel_source.hpp`, compiled at first use by NVRTC and hipRTC.
  - **CUDA and HIP stay header-only** (the decision of 2026-12-20, over a compiled `.cu` library). `MTL5::cuda` now also links `CUDA::nvrtc`, and `MTL5::hip` links `hiprtc::hiprtc`. CUDA loads the kernels through `cudaGetDriverEntryPoint` (CUDA 12.0 or later), so nothing links the driver library. The CI lanes, which have no GPU, compile the kernels through NVRTC and hipRTC.
  - **`float` on every backend, and `double` on CUDA and HIP.** The issue's f16 input waits for an f16 element type, which MTL5 does not have.
  - **The dispatch trace** counts `row_reduce_metal`, `row_reduce_cuda`, `row_reduce_hip` and `row_reduce_vulkan`. Vulkan's profiler has a seventh kernel, `srowreduce`.
  - **Tests.** `test_row_reduce` checks the host operation. One set of device cases, `tests/unit/device/row_reduce_cases.hpp`, runs on each backend: sizes off the workgroup size, both orientations, device and shared memory, 70,000 rows, NaN and -inf, and rows without columns.

- **MTL5 builds for microcontrollers whose C++ library has no threads** (issue 1114, for branes-ai/embodied-ai-workloads#79). Found on the Arduino Ventuno Q's STM32H5F5 (Cortex-M33), whose Arduino Zephyr core builds sketches with `-fno-exceptions -fno-rtti` against a libstdc++ without gthreads and Zephyr's minimal C++ library. A sketch that includes `<mtl/mtl.hpp>` now builds and runs there (with the board's GCC 14.3), and LU matches the host to six digits. `docs/getting-started/microcontrollers.md` has the details.
  - **`MTL5_HAS_THREADS`** (`mtl/detail/threads.hpp`) is detected like `MTL5_HAS_EXCEPTIONS`: it is 0 for libstdc++ without gthreads, and you can override it.
  - **A serial `thread_pool` when it is 0.** It has the same interface and contract with a size of always 1, so every region runs on the caller and kernels give their one-thread results. `MTL5_SHARED_POOL` and `MTL5_POOL_SPIN` are an error in that mode.
  - **Allocation failures without exceptions** abort without naming `std::bad_alloc` or `std::bad_array_new_length`, which a minimal `<new>` lacks (`detail::throw_bad_alloc`, `detail::throw_bad_array_new_length`).
  - **The raw `throw`s** of `io/matrix_market.hpp`, `io/png.hpp`, `sparse/util/permutation.hpp`, `operation/sqrtm.hpp`, `operation/logm.hpp` and `operation/inv.hpp` go through `throw_or_abort`. With exceptions on, they throw what they threw before. All of `mtl.hpp` can now be included without exceptions with GCC and Clang 21 or later. Clang before 21 rejects hundreds of throws in templates when it parses them, so it can include only the kernels' headers.
  - **Tests.** `test_no_exceptions` has a serial variant. Two new tests are built with `-fno-exceptions -fno-rtti -Werror`, with the default and the serial pool. `test_firmware_kernels` checks the kernels that firmware runs, with GCC and Clang. `test_no_exceptions_all_headers` includes all of `mtl.hpp`, with GCC and Clang 21 or later. The new `parallel_test_serial_pool` pins the serial pool's contract.

- **The Vulkan backend on Qualcomm's own driver** (issue 1088). The Vulkan tests pass on a Qualcomm IQ-8275 evaluation kit: the same Adreno 623 as the Arduino board, under Qualcomm's `kgsl` and proprietary Vulkan driver instead of Mesa's Turnip. All 32 test cases passed, built with gcc and with clang. Recorded in `vulkan-backend.md`:
  - **What the driver reports:** its device memory is a type the host cannot map, so copies take the staging path; its subgroups are 64 wide.
  - **The board's setup:** the user needs the `render` group, and the loader's interface warning can be ignored.
  - **The speed:** up to 14% slower than Turnip, with `strsm.comp` about 1.5 times slower.
- **The symmetric eigensolver and the SVD on CUDA** (issue 1087, #1090). `eigenvalue_symmetric` and `eigen_symmetric` run on cuSOLVER's `syevd`, and the four forms of `svd` (full, thin, V only, the tuple) on `gesvd`, for `dense2D<float/double>` in CUDA device or shared memory.
  - **The results are host containers,** as the signatures fix, and `A` is not changed.
  - **The eigensolver reads `A`'s lower triangle,** as the LAPACK path does.
  - **A wide matrix** is transposed into scratch, since `gesvd` takes only `m >= n`, and its SVD is read with U and V exchanged.
  - **A NaN or infinite entry throws `std::invalid_argument`,** as on the host: `cublas<t>asum` finds it on the GPU, and the host decides when a large finite matrix makes the sum overflow.
  - **Tested on the Jetson Orin Nano** in `float` and `double`, both orientations and both memory kinds.
  - `eigen_symmetric`'s result is now a named aggregate, `detail::eigen_symmetric_result`, with the same two members.

- **The Adreno 623 on two Vulkan drivers** (issue 1088, #1095, #1098). `docs/benchmarks/adreno-vulkan-drivers.md` compares Mesa's Turnip (arduino-ventuno) and Qualcomm's driver (evk-iq8275) with one `mtl5_bench` binary.
  - **The CPUs are the same chip** and measure within 1–5%.
  - **Turnip's GPU gemm is about 1.4 times faster** (62–71 GFLOP/s against 46–49). The factorizations are within 3% on the two drivers.
  - **The GPU loses to 4 CPU cores everywhere,** by 2.1 times (LU at 4096) to 3.9 times (Cholesky).
- **The two Adreno boards' sessions in `benchmarks/data`** (issue 1088, #1099, #1100): two large Vulkan sessions each for evk-iq8275 and arduino-ventuno-q, one at `ec3258e` (the driver page's numbers) and one with #1097. The backends page now shows the Ventuno's GPU gemm at 62–72 GFLOP/s, up from about 17 in its earlier medium session.

### Changed

- **BREAKING: the smoothers and `ssor` reject a temporary matrix at compile time** (issue 1103, from sweep #1096; #1108). `sor`, `backward_sor`, `symmetric_sor`, `gauss_seidel`, `backward_gauss_seidel`, `symmetric_gauss_seidel`, `jacobi` and the `ssor` preconditioner keep a reference to their matrix, so a temporary left it dangling once the full expression ended; their rvalue constructors are deleted. A call such as `sor(A + B)` used within one full expression compiled in 5.29.0 and no longer does: keep the matrix in a named variable, or use the coordinate2D forms, which keep a copy.

### Fixed

- **Iterative solvers and preconditioners** (issue 1103, from sweep #1096; #1108).
  - **`bicgstab_ell` on badly scaled operators:**
    - **The fix:** an operator whose powers leave the floating-point range is now applied as `2^-ks K`, a power of two chosen from the first product, exactly, so the results are bit-identical to the unscaled run.
    - **What it fixes:** A or M scaled by 2^±600 no longer ends in error 3 or 6.
    - **The fallback:** while a scale is in use, a cycle that leaves the range, breaks down, or ends with a non-finite x or residual is discarded. The solve then continues unscaled from that cycle's start, so the scale never breaks a system the unscaled method solves.
  - **`bicgstab_ell` breakdowns:**
    - `rho = 0` is error 2, tested where it is divided by;
    - a zero `sigma` takes no part in the minimization, where x was NaN.
  - **Smoothers and preconditioners:**
    - **Temporaries rejected:** `sor`, `gauss_seidel`, `jacobi` and `ssor` delete their rvalue constructors (decision: option (a)), since they kept a reference to a matrix that a temporary would leave dangling. The coordinate2D forms, which keep a copy, still accept one.
    - **Square only:** the smoothers and `pc::diagonal` reject a non-square matrix.
    - **coordinate2D in one pass:** `pc::diagonal` and `block_diagonal` read a coordinate2D's triplets in one pass, checking each index. Setup at 128² was 263 times its 32² cost, and is now within the expected 16. `block_diagonal` counts its blocks without overflow.
  - **Multigrid:** `vcycle` and `wcycle` check their level and throw `std::out_of_range`.
  - **`minres`:** recalibrates its residual estimate after a false convergence, so it tests the true residual 3 times on the test system instead of 34.
  - **`basic_iteration`:** converts the norm of `r0` to its own real type.
- **GPU backends** (issue 1104, from sweep #1096; #1109).
  - **Metal Cholesky keeps the upper triangle** (decision: option (a), one contract for every backend). The blocked factorization's trailing update overwrote the strictly upper triangle. `mtl5_metal_spotrf` now copies it back from the device copy of A, one blit per row. This costs 3.6% at n = 6144 on an Apple M2, and 0.5% at 8192.
  - **Vulkan binds each operand's range.** A binding used to cover the whole buffer, so a small matrix at an offset in a buffer over `maxStorageBufferRange` (128 MiB on the Adreno 623) was refused by `mult` and gemv, and the factorizations handed it to the host. Each binding now starts at the operand's offset, rounded down to `minStorageBufferOffsetAlignment`, and the shader's offset is made relative to that start.
  - **Vulkan `mult` within the workgroup limit:** the whole product's y workgroup count was checked, so a product of more than 65535 rows of tiles was refused. Each block of rows is now capped at the limit.
  - **New tests:**
    - the Metal upper triangle, and the 128-wide blocks at n = 4160;
    - device gemv and gemm aliasing, on Metal, CUDA and HIP;
    - Vulkan operands past the limit, a tall product, LU with a general permutation, a split Cholesky update, and device loss (in its own executable).

- **The QA sweep's follow-ups** (issue 1105, from sweep #1096; #1106).
  - **Use-after-free in copy assignment:** an owning container copy-assigned a same-space view of its own buffer at another size freed the buffer before reading it. It now copies into the new buffer, then swaps; a copy that throws leaves the container unchanged.
  - **`logm` for complex class types:** close complex eigenvalues fell back to `log l2 - log l1` unless the type was a built-in float, losing about `eps / |l2 - l1|`. The branch is now gated on `has_atanh`, with a complex atanh built from the real `atanh` and `atan2`.
  - **KLU `solve_transpose`** takes the 1x1 fast path and one workspace for every block, as `solve()` does; `lu_numeric::solve_transpose` gains the workspace overload.
  - **The FMA and scalable-SVE build probes** share one CMake function, so a parent project's `CMAKE_CXX_FLAGS_<CONFIG>` is no longer unset under `add_subdirectory`, and the SVE probe sees each configuration's flags.
  - **Benchmark tooling:**
    - `track.sh` compares a session with the earlier one of its class that has a CPU run and a run in common (`track_sessions.py previous`), and fails when a comparison fails.
    - The backends page has one section per class, documents its rule for a size only one side ran, and names such sizes in the note.
    - `publish_platform.cmake` marks `DATA_ONLY` sessions (`data-only.txt`), counts only card sessions, and refuses a card publish of a session with no CPU run.
    - The instruction-count gate retries main's baseline download, and fails if it still fails.
  - **New checks in CI:**
    - `tools/check_example_output.py` reruns the 14 traced examples against their committed traces, and checks the multigrid and UKF examples' stated conclusions against their output.
    - `benchmarks/test_check_sidecars.sh` tests the sidecar check.
    - `simd::exp` is pinned bit for bit across backends.
  - **`sqrtm_cond` computes one Schur form** (#1111). Each column of its estimate went through `sqrtm_frechet`, which took three Schur forms: about 60 per estimate. It now factors `X = sqrtm(A)` once, solves each column with `sylvester_triangular`, and takes the derivative at `A^H` as `L(A, E^H)^H` from the same factor. A column whose basis change or solve overflows goes to `sylvester()`, which scales. The estimates are unchanged, and it is about 4 times faster at n = 10 to 40. `sylvester()` is not changed: moving its body broke the BLIS job's bit-for-bit `op_test_sylvester` in #1106.
  - **Left as they were:**
    - **Nested dissection:** measured on grids up to 1024², it grows as n log n.

- **`mtl5_bench` skips GPU entries larger than the Vulkan device's buffer limit** (issue 1088, #1097). `accel/gemv.n8192` failed in every GPU memory space on the Adreno 623: its 256 MiB matrix is larger than the device's `maxStorageBufferRange` of 128 MiB. Such entries are now listed as skipped, with the reason, which also keeps LU and Cholesky above the limit from being timed as GPU rows while the host routine runs them. New `runtime::vulkan::max_buffer_bytes()` (C: `mtl5_vulkan_max_buffer_bytes()`) reports the limit. CUDA, Metal and HIP report no limit. Verified on both Adreno drivers.
- **The device backends page says plainly whether a GPU is faster** (issue 1034, #1101). A note read "the GPU beats the host in device memory at no size measured" when the GPU lost at every size. The notes now read, for example, "against its own CPU, the GPU is slower at every size compared (n = 1024, 2048 and 4096), both with the data already in GPU memory and counting the copies to and from the GPU". The other forms are "faster from n = 1024 up", "faster only at" the sizes named, and "not faster" when a size ties. A size counts as compared only when both sides ran it and passed their checks.

### Performance

- **A faster `strsm.comp`** for the Vulkan LU and Cholesky (issue 1088, #1093). The substitution reads L eight elements of a row at a time, needs one barrier per step instead of two, and holds its columns as `vec4`s; each sum keeps its order.
  - **One panel's solve on the Adreno 623:** 12 to 25% less time under Mesa's Turnip and 29 to 34% less under Qualcomm's driver.
  - **At n = 4096:** the factorizations gain 0 to 4%, since `strsm.comp` was 8 to 19% of their GPU time.
  - **A new test section** uses panel widths that end inside the shader's blocks.

## [5.29.0] - 2026-12-08

Features since 5.28.0, so it is a minor release. The main one is a fourth GPU backend on the accelerator core: Vulkan compute, for the Adreno and other GPUs, and the first with MTL5's own shaders (issue 1022). It covers `mult` and the blocked LU and Cholesky, and has GPU timestamp profiling. On the Adreno 623, `sgemm` is about 3.7 times faster than the first version. Also:
- the device benchmarks on Vulkan, and Qualcomm's QNN and AI Hub as reference points for the board;
- the unified-memory CPUs compared with the i7-12700K (issue 1034);
- an explanation of why the Ryzen 9's OpenBLAS factorizations slow down on 8 threads (issue 1063).

The fixes: `normwise_backward_error` with NaN and extreme data (issue 1064), the intermittent ARM64 CI abort (issue 1016), `bench_all`'s row-major operands (issue 1026), and the benchmark preflight's CPU counts. No breaking changes. MAJOR stays at 5.

### Added

- **Why the Ryzen 9's OpenBLAS factorizations slow down on 8 threads** (issue 1063, #1083). On the Ryzen 9 8945HS, the `blas` build ran LU, Cholesky, QR, the symmetric eigensolver and the SVD slower on 8 threads than on 1 at the medium card's sizes.
  - **The cause:** the official OpenBLAS 0.3.34 Windows binary. At 8 threads, LU of order 512 takes 4.7 ms longer per call than at 1 thread. The gap fades with n: LU breaks even near 1024. MKL on the same machine scales at every size, and so does OpenBLAS on the i7. Thread placement is not the cause. Forcing the Haswell kernels speeds up LU and Cholesky but does not remove it.
  - **`benchmarks/bench_lapack_threads`** sweeps `getrf`, `potrf`, `geqrf`, `syev` and `gesdd`, with `dgemm` as the control, over n and the vendor's thread count. `run_lapack_threads.ps1` runs it against OpenBLAS and MKL on Windows, and `run_lapack_threads.sh` on Linux.
  - **The page:** `docs/benchmarks/lapack-thread-scaling.md`. `systems.md` and the generated CPU page point to it. The Ryzen 9 keeps OpenBLAS as its `blas` build.
- **A Qualcomm reference for the Vulkan backend's board** (issue 1022). `benchmarks/qualcomm/` runs a one-op MatMul through Qualcomm's QNN on the Arduino Ventuno Q, with onnxruntime's QNN provider. On the Hexagon NPU, in FP16, it reached 902 GFLOP/s at n = 1024 and 1621 at n = 4096. QNN's GPU backend does not start on the board's image, which has the upstream `msm` driver and Mesa rather than Qualcomm's KGSL driver. `run_aihub_matmul.py` runs the same models on Qualcomm AI Hub's hosted copy of the board, which has Qualcomm's own GPU stack: its NPU matched ours, and QNN on the GPU reached 6 to 12 GFLOP/s in FP32, against 64 to 77 for `sgemm.comp` under Mesa, with B an input or a weight.
- **Profiling for the Vulkan backend** (issue 1022). `runtime::vulkan_profile` times every dispatch on the GPU with timestamp queries, totalled by shader and by factorization phase, and the host's panels and waits in the factorizations. It is off by default and costs nothing then. On the Adreno 623 it ran within the run-to-run spread when on.
  - **The C functions** under it are `mtl5_vulkan_profile` and `mtl5_vulkan_profile_read`.
  - **`examples/vulkan/vulkan_profile.cpp`** prints a factorization's profile.
  - **What it found:** the second phase's `sgemm` bounds LU from n = 2048 up. In the first phase, which the host waits for, LU's row interchanges (`srowperm.comp`) take half the GPU's time, and Cholesky's `strsm.comp` about half. The order of the next steps in `docs/architecture/vulkan-backend.md` follows from it.
- **The Vulkan backend: Adreno and other GPUs through Vulkan compute** (issue 1022, first part). The fourth backend on the accelerator core, and the first whose kernels are MTL5's own.
  - **The decision:** Vulkan compute, not OpenCL, for the first target, an Arduino Ventuno Q board (Qualcomm QCS8300, Adreno 623, Mesa's Turnip driver). The board runs no Qualcomm OpenCL, and Vulkan carries to Windows on Snapdragon X and Android. Recorded in `docs/architecture/vulkan-backend.md`.
  - **`-DMTL5_WITH_VULKAN=ON`** builds `MTL5::vulkan`, a static library from `src/mtl5_vulkan.cpp`, with the GLSL shaders in `src/vulkan/` compiled to SPIR-V by glslc and embedded; linking it defines `MTL5_HAS_VULKAN`. Builds without it are unchanged.
  - **`runtime::vulkan`** in `include/mtl/interface/vulkan_runtime.hpp`: `device<runtime::vulkan>` and `shared<runtime::vulkan>` (host-visible, mapped), named by a buffer and a byte offset. On an integrated GPU shared memory is the GPU's own, so nothing is copied. `MTL5_VULKAN_DEVICE` picks the device.
  - **`mult` on the GPU** for `dense2D<float>` (and `dense_vector<float>`) operands all in Vulkan memory, in every orientation, through MTL5's `sgemm` and `sgemv` shaders. `double` takes the host path in shared memory. The factorizations followed (below).
  - **Tested on the Adreno 623** (gcc and clang), and in CI on Mesa's lavapipe, a CPU implementation of Vulkan, in a new `Linux x64 Vulkan (lavapipe)` lane: the first GPU backend whose tests run in full on hosted Linux runners.
- **LU and Cholesky on Vulkan memory** (issue 1022, second part). `lu_factor` and `cholesky_factor` on a `dense2D<float>` in Vulkan device or shared memory, which took the host path in shared memory and did not compile in device memory.
  - **Blocked and right-looking, in panels of 128 columns.** The host factors each panel, where the pivot searches and small steps are; the GPU does the rest with MTL5's shaders: the row interchanges as one permutation (`srowperm.comp`), the block row or column by forward substitution (`strsm.comp`), and the trailing update by sgemm (a new `UPDATE` build, `C += A B`). The substitution replaced a product with the diagonal block's inverse, which can lose all accuracy on a factor partial pivoting allows; found by CodeRabbit's review. (OpenBLAS's `getrf` loses it on the same matrix.) LU's panel is factored recursively, so it stays in the host's cache.
  - **A failure is the host's:** a zero or NaN pivot, or a diagonal entry that is not positive, has the host routine factor a copy of the input, so the code and the factor are the host's. So does a matrix too large for the shaders to bind (`maxStorageBufferRange`), found before the GPU changes it. The upper triangle is left as it was. Borrowed matrices and derived parameter bundles, which dispatch admits, are factored and solved too.
  - **Speed on the Adreno 623** in device memory, n = 1024 / 2048 / 4096: LU 7.1 / 17.4 / 31.1 GFLOP/s and Cholesky 4.1 / 12.3 / 20.6. MTL5's generic host routines run 2 to 5, and OpenBLAS on the board's CPU 25 to 51. So with LAPACK linked the host factors by default (`interface::vulkan::lu_gpu_min_order` and `cholesky_gpu_min_order`, which a program on a faster GPU lowers); without it the GPU always does.
  - **`lu_solve` and `cholesky_solve`** with an operand in device memory solve on the host, through copies: a triangular solve of one vector is a chain of dependent steps. In shared memory the host solves in place, as before.
  - **sgemm's builds that add to `C`** read it through a second, read-only binding of the same buffer, both decorated `Aliased` as SPIR-V requires: through one read-write binding, the Adreno ran them at 24 to 26 GFLOP/s, against 57 for the plain build. That also speeds the later parts of a product split along a long inner index.
  - **Tests:** both orientations, device and shared memory, across the panel edges and through the staging path, against the host's factor, pivots and solves, with the GPU path also called directly; singular, NaN and indefinite matrices. The `accel` benchmarks now time the factorizations in Vulkan memory.
- **The device benchmarks run on Vulkan** (issue 1022). `benchmarks/platform.sh --variants vulkan` builds `mtl5_bench` with `MTL5::vulkan` and the system BLAS/LAPACK and runs the `accel` area; `backends_page.py` reads its sessions. The factorizations run on the GPU in the device, shared and copy spaces: the benchmark sets Vulkan's `lu_gpu_min_order` and `cholesky_gpu_min_order` to 0, so a LAPACK build times the GPU there rather than the host under a GPU label.
- **The unified-memory machines against the i7-12700K** (issue 1034). Two comparisons, each against one reference machine:
  - **Their CPUs:** `docs/benchmarks/unified-memory-cpus.md`, written by `benchmarks/platform/cpu_page.py`. It compares the Ryzen 9 8945HS, Mac mini M2, Jetson Orin and Arduino Ventuno Q CPUs with the i7-12700K: the probes' peaks and bandwidth, a geometric-mean ratio per build, and a table per operation at 1 thread and all cores. The `bench-data` workflow checks it.
  - **Their GPUs:** the backends page gains the i7-12700K's CPU as a reference row in each table and a grey line in each chart, with a note giving the size from which each GPU beats it.
  - **`platform.sh --variants cpu`** measures that reference. It builds `mtl5_bench` with the `accel` area's host rows alone (`-DMTL5_BENCH_ACCEL_HOST=ON`, plus BLAS/LAPACK), so a machine with no GPU runtime runs the device benchmark's problems on its CPU.
  - **The data:**
    - **CPU sessions** on all five machines at cba61d3 (#1054). At all cores, the geometric-mean ratio to the i7 is 0.41 for the Ryzen 9 (blas), 0.76 for the Mac mini, 0.19 for the Jetson and 0.21 for the Ventuno. On one core, the Mac mini's native build reaches 0.92 of the i7.
    - **GPU sessions** at 00be001 (#1056): Metal, CUDA and Vulkan, plus the i7's `cpu` reference. In device memory, the Jetson's and Mac mini's GPUs beat the i7's CPU on gemm f32 from n = 1024; the Adreno's first shaders win at no size. In gemv, LU and Cholesky, no GPU beats the i7 at any size measured.

### Fixed

- **The benchmark preflight recorded the wrong CPU count for a pinned run** (#1083). Its thread-budget gate uses that count.
  - **On Windows,** `preflight.ps1` took `cpu_affinity` from `Environment.ProcessorCount`, which ignores the process's affinity under Windows PowerShell. A run pinned to 8 CPUs recorded 16. It now counts the live affinity mask.
  - **On Linux,** `preflight.sh` took it from GNU `nproc`, which honours `OMP_NUM_THREADS`. A run pinned to 1 CPU with `OMP_NUM_THREADS=8` recorded 8 and passed the thread-budget gate. It now counts with OpenMP's variables unset, and the preflight contract test checks it.
- **`normwise_backward_error` returned 0, the value for an exact solution, for a NaN or for data at the ends of double's range** (issue 1064). Its header calls it the termination metric for iterative refinement, so a 0 read as converged.
  - **A NaN or infinite entry** in A, x or b now gives NaN. `std::max(m, v)` returns `m` for a NaN `v`, so the norms had skipped it.
  - **Overflow and underflow:** ‖A‖∞ = 2e308 overflowed the denominator, and A x = 2⁻¹²⁰⁰ underflowed both terms. The data is now scaled by powers of two, which leaves the ratio unchanged, so that the dominant term is near 2⁵⁰⁰. No norm overflows, and any residual that eta can resolve stays a normal number. Ordinary data gives the same result as before, bit for bit.
  - **`lu_iterative_refine`** reduced its residual norms the same way: a NaN in b gave an all-NaN x reported with `rel_residual` 0. It now reports NaN. When no residual is finite, it measures the iterate it returns, not the last one.
- **The intermittent `op_test_sylvester` abort in CI was GCC 13 on one of the ARM runners' two CPU types** (issue 1016). The test throws the `std::overflow_error` it expects, but the program called `std::terminate`: the unwinder lost the return address one frame above the throw.
  - **Why it was intermittent:** GitHub's `ubuntu-24.04-arm` pool mixes Neoverse N2 (CPU part 0xd49) with a second CPU type (0xd84). A diagnostic workflow showed the abort deterministic on 0xd84, 1500 of 1500 runs, and absent on N2. Each CI job just landed on one or the other.
  - **What triggers it:** g++-13 code built for scalable SVE, under `-march=native`, the expanded feature list, or `-march=armv9-a`. Removing SVE, fixing the vector length (`-msve-vector-bits=128`, as the SVE2_128 lane does), or building with g++-14 or clang-18 gave 0 aborts on 0xd84. Pointer authentication, branch protection and the optimisation level made no difference.
  - **g++-14 is no way out there:** g++-14.2 with `-march=native` on 0xd84 emits `whilewr p15.d,wzr,wzr` for `test_ell_matrix.cpp`, which the assembler rejects.
  - **The fix:** the two `-march=native` ARM lanes build with g++-14 and `--param=vect-max-version-for-alias-checks=0`, which turns off the vectorizer's runtime alias checks that emit the `whilewr`. With it, g++-14 passed the whole suite (341 tests) on 0xd84. clang-18 has neither fault, but Highway treats scalable SVE2 as broken before Clang 22, so it cannot cover the scalable lane.
  - **The warning:** `MTL5_NATIVE_ARCH` now warns, with or without Highway, when GCC below 14 builds for scalable SVE. It names Clang, GCC 14 or later, or `-msve-vector-bits` as the way out.
  - **For users:** an application built with GCC 13 for scalable SVE may see a thrown exception terminate the program on such CPUs, whatever library it uses.

- **A large `mult` on Vulkan no longer loses the GPU** (issue 1022). The Adreno 623's driver resets a job that runs for about a second, so an `sgemm` of n = 2048 or more (1.4 s on its GPU) lost the device and disabled the backend. `sgemm` now splits C into row blocks within a FLOP budget (at least one tile of rows), each its own submission; the faster shaders below set the budget at 4 GFLOP and the tile at 64 rows. Found by the first Vulkan benchmark session on the board.

### Changed

- **The Vulkan LU and `sgemm` are faster** (issue 1022). LU at n = 4096 runs about 3% faster on the Adreno 623.
  - **`sgemm.comp`** keeps one offset and one step for an invocation's rows of `A` and columns of `B`, where it kept an offset for each: 16 fewer registers, and about 8% faster in a standalone product (75 to 77 GFLOP/s at n = 2048, from 69 to 72). The tuning that did not help is recorded in `docs/architecture/vulkan-backend.md`.
  - **LU's row interchanges** are made in the next panel's columns in the first phase, which the host waits for, and in the other columns in the second. That cut the first phase's GPU time at n = 4096 from 138 ms to 71. `srowperm.comp` takes a range of columns.
- **`mult` on Vulkan is about 3.7 times faster on the Adreno 623** (issue 1022, second part). `sgemm` on device memory went from 17.6 to 64 GFLOP/s at n = 1024, and from 17.4 to 66 at n = 2048.
  - **Register blocking:** each invocation keeps an 8 × 8 block of C in registers, and a workgroup of 128 invocations computes a 64 × 128 tile. The first shader computed 2 elements per invocation of a 16 × 16 tile.
  - **No shared memory where it isn't needed:** `sgemm.comp` reads A and B straight from their buffers, which on the Adreno was faster than staging them. It needs B's columns adjacent in memory. When A's rows are adjacent instead, the backend computes Cᵀ = Bᵀ Aᵀ, which has that form. The remaining orientations run a new `sgemm_staged.comp`, which stages B in shared memory along its adjacent dimension, at 44 to 51 GFLOP/s.
  - **Submissions:** the budget per submission rose from 1 to 4 GFLOP, about 70 ms on the Adreno, and the rows are shared out evenly over the blocks. At the old budget, the waits between submissions cost about 3 ms each.
  - **A narrow product no longer runs as one long job.** The budget now counts the work the shader does over whole tiles, not the product's FLOPs, and a long inner index is split into parts, each continuing the sums in C in the same order (a second build of each shader, with `ACCUMULATE`). A 1 × k times k × 1 product with k = 2²² (4,194,304) would have been one dispatch of about 2.5 s, past the Adreno's limit of about a second; it now runs as 18 submissions. The first shader had the same flaw from k of about 6 million. Found by CodeRabbit's review.
  - **Still behind the CPU:** the board's four Cortex-A78C cores reach 120 to 123 GFLOP/s with OpenBLAS. The GPU's measured multiply-add peak is about 300 GFLOP/s, so the shader reaches about a quarter of it. The variants measured on the way are listed in `docs/architecture/vulkan-backend.md`.
  - **Tests:** the tile tests move to the 64 × 128 tile's edges; new tests check which shader each of the eight orientations takes, and that a product split along k has the same bits as one submission; the submission-count tests follow the new budget.

- **LU and Cholesky on Vulkan are up to twice as fast on the Adreno 623** (issue 1022, second part). In device memory, n = 1024 / 2048 / 4096, LU went from 7.1 / 17.4 / 31.1 to 12.5 / 23.5 / 36.0 GFLOP/s, and Cholesky from 4.1 / 12.3 / 20.6 to 8.9 / 15.5 / 26.3.
  - **Panels through cached memory:** the GPU copies each panel to a mapped scratch buffer for the host, and back. The CPU read A's device memory, uncached on the Adreno, at about 230 MB/s. Device memory's allocation policy is unchanged.
  - **Usually one or two submissions per panel:** the factorizations record their dispatches, each followed by a barrier, into a few command buffers, where each was a submission and a wait of its own (about 0.35 ms each on the Adreno). A submission still ends where its sgemm work reaches the dispatch budget.
  - **Look-ahead:** the next panel's columns are updated first; the rest of the update runs while the host factors that panel. LU's panels took about as long on the host as its update on the GPU.
  - **Still behind OpenBLAS** on the board's CPU, LU by 12% at n = 4096, so with LAPACK linked the host still factors by default.
  - **Tests:** how many submissions a factorization makes (`mtl5_vulkan_submissions`); factorizations with many submissions in flight; and a submission that fails after others (`mtl5_vulkan_inject_fault_after`, fault site 4).

- **`bench_all` times Level 2 and 3 on row-major operands where MTL5's native-fast path needs them** (issue 1026). `ger`, `symv`, `trmm`, `trsm`, `symm`, `syrk` and `syr2k` built every operand column-major, which missed the SIMD kernels of #724: they take a row-major right-hand side (`trmm`, `trsm`), result (`symm`) or `A` (`symv`, `syrk`, `syr2k`), and `ger`'s own loop runs along rows. `mtl5_bench` and MTL5's default `dense2D` are row-major, so the two harnesses disagreed by an order of magnitude.
  - **Native-fast,** i7-12700K, one thread, n = 1025, before and after: `symm` 5.0 to 67.0 GFLOP/s, `trmm` 5.0 to 51.1, `trsm` 4.7 to 48.5, `ger` 1.5 to 8.7, `symv` 4.9 to 15.7. Against OpenBLAS that is 93%, 76% and 82% for `symm`, `trmm` and `trsm`, in line with `mtl5_bench`'s 92%, 81% and 77%.
  - **Plain `native` gains as well:** `ger` 1.3 to 7.6 GFLOP/s, `symv` 5.1 to 12.9, and `symm`, `trmm` and `trsm` about 5 to 14. The entry first said those three lost about 4 times (to 1.3 GFLOP/s). The republished sweep and a rerun of its `native` build (generic, `-O3`) both measure 13.5 to 14.1, so that measurement was wrong.
  - **The BLAS columns** measure the same calls: the BLAS, BLIS and MKL dispatch takes either layout for these (`symm` and `syr2k` need only matching operands). With OpenBLAS the Level 3 rows moved by 0 to 7% between the two builds.
  - **Unchanged:** `trmv` and `trsv`, whose blocked paths take either layout, and the LAPACK suites, which keep column-major operands.
  - **Sweeps published before this change** (`benchmarks/data/*/blas_sweep_*.csv`) timed the column-major path for these seven operations. The i7-12700K's are republished, measured at 7382907 with the same protocol: pinned to one P-core, one thread, five builds. At n = 1025, native-fast `symm`, `trmm` and `trsm` reach 90%, 69% and 68% of the fastest library, against 7% in the old sweep. The other machines' sweeps still hold the column-major timings.

## [5.28.0] - 2026-12-03

Features since 5.27.0, so it is a minor release: the accelerator core (issue 1017) and three GPU backends on it, Metal (issue 1021), CUDA (issue 1018) and HIP (issue 1019); benchmarks of those backends against the host, with a published comparison page and charts (issue 1034); faster Cholesky on Metal and in LAPACK (issue 1036) and faster row-major LU and QR through LAPACK (issue 1040); and conversion between host-accessible memory spaces (issue 1012). One breaking change: `memory_space::device` and `memory_space::unified` become `memory_space::device<R>` and `memory_space::shared<R>` (issue 1017). They had no allocator, so no stored data is affected. The CUDA and HIP backends are tested in CI to the point of loading, as hosted runners have no NVIDIA or AMD GPU; CUDA has passed on a Jetson Orin, and an AMD GPU run is still to come. MAJOR stays at 5.

### Added

- **Charts on the device backends page** (issue 1034). `backends_page.py` now draws a log-log chart above each table of `docs/benchmarks/backends.md`: GFLOP/s against n, one colour per machine, solid for the CPU, dashed for the GPU on device memory, dotted for the GPU with the copies, every line labelled. The charts are SVGs in `docs/img/benchmarks/backends/`, written with the standard library alone, and `--check` (the `bench-data` workflow) covers them as it covers the page.
- **The accelerator core: device memory kinds, runtimes and explicit transfers** (issue 1017, first part). The shared foundation of the backends tracked in #225; the design is `docs/design/accelerator-backend-architecture.md`.
  - **Memory kinds over a runtime, with no vendor names:** `memory_space::device<R>`, `shared<R>` and `pinned<R>`, where `R` is the programming model that allocates the memory. Each kind allocates where its runtime provides that kind, and only describes the caller's memory where it does not.
  - **`include/mtl/memory/runtime.hpp`:** the `DeviceRuntime` concept (`name`, a blocking `copy_bytes`, `supports<T>`), `runtime::none`, and `runtime::preferred`, the build's runtime and the kinds' default argument (`none` without an accelerator, so `device<>` does not compile there).
  - **`include/mtl/memory/copy.hpp`:** `copy(src, dst)`, `copy_to<Space>(x)` and `to_host(x)` for `dense_vector` and `dense2D`. Value type, orientation and index base must match at compile time and dimensions at run time (`std::length_error`); the value type must be trivially copyable; two different runtimes do not compile.
  - **Dispatch predicates** in `dispatch_traits.hpp`: `runtime_of_t`, `same_runtime_v`, `runtime_supports_v`.
  - **Tested on the host** against emulated runtimes (`tests/unit/detail/emulated_runtime.hpp`), with compile-fail tests for each rejected case.
  - **Handles that are not pointers** (second part): a memory space names its storage by `handle_type<T>`, `T*` unless its runtime declares `device_handle<T>` or `shared_handle<T>`, following `std::mdspan`'s `data_handle_type` contract. `contiguous_memory_block`, `dense_vector`, `dense2D` and `mtl::copy` work through it, so a Metal buffer, an OpenCL `cl_mem` or a Vulkan `VkBuffer` can back a container. Every pointer space keeps its types and layout; `buffer_emulated` tests the handle path on the host.
  - **Still to come under #1017:** the host execution-policy argument.
- **The Metal backend: Apple GPUs through Metal and MPS** (issue 1021, first part). The first backend on the accelerator core.
  - **`-DMTL5_WITH_METAL=ON`** (Apple only) builds `MTL5::metal` from `src/mtl5_metal.mm`, MTL5's one Objective-C++ file; linking it defines `MTL5_HAS_METAL`. Builds without it are unchanged.
  - **`runtime::metal`** in `include/mtl/interface/metal.hpp`: `device<runtime::metal>` is private storage and `shared<runtime::metal>` is shared storage, named by a buffer and a byte offset. `copy`, `copy_to` and `to_host` move data by blits.
  - **`mult` on MPS** for `dense2D<float>` (and `dense_vector<float>`) operands all in Metal memory, any mix of orientations, with aliasing handled through a temporary.
  - **No FP64:** `double` never reaches MPS; in shared memory it takes the host kernels.
  - **Tested on the GPU in CI:** a `macOS ARM64 Metal` lane on `macos-15` and `macos-26`. Documented in `docs/architecture/metal-backend.md`.
  - **LU and Cholesky on MPS** (second part): `lu_factor`, `lu_solve`, `cholesky_factor` and `cholesky_solve` for a `dense2D<float>` (and `dense_vector<float>`s) in Metal memory, in either orientation. Pivots follow the host's convention. When MPS reports a failure or a pivot the host would reject, the host routine factors a saved copy, so the return code and the factor are the host's.
- **Benchmarks of the device backends against the host** (issue 1034, first part).
  - **`benchmarks/platform.sh --variants cuda`, `metal` or `hip`** builds `mtl5_bench` with that backend, plus the system BLAS/LAPACK when found, and runs its new `accel` area. The area times gemm, gemv, LU and Cholesky in `f32` and `f64`, at several sizes per class, in four memory spaces: `host`, `device`, `shared`, and `copy` (copy in, compute, copy back).
  - **Checks:** every result is checked against a long-double reference, as the CPU entries are. A type the runtime lacks (`f64` on Metal) is listed as skipped.
  - **Sidecar:** records the runtime, the device and the toolkit version.
  - **`docs/benchmarks/backends.md`** is generated by `benchmarks/platform/backends_page.py` from each machine's newest device session. It has one table per operation and type, with the size from which the GPU beats the host. The `bench-data` workflow fails if the page is stale.
  - **`track.sh`** skips device-only sessions when it picks a previous session to compare with.
- **The HIP backend: AMD GPUs through rocBLAS and rocSOLVER** (issue 1019, first part). The third backend on the accelerator core, mirroring the CUDA backend.
  - **`-DMTL5_WITH_HIP=ON`** defines `MTL5::hip`, an interface target over ROCm's `hip::host`, `roc::rocblas` and `roc::rocsolver`; linking it defines `MTL5_HAS_HIP`. Header-only, built by the host compiler: hipcc is not needed.
  - **`runtime::hip`** in `include/mtl/interface/hip_runtime.hpp`: `device<runtime::hip>` (`hipMalloc`), `shared<runtime::hip>` (`hipMallocManaged`, the APU space) and `pinned<runtime::hip>` (`hipHostMalloc`).
  - **`mult`, `lu_factor`, `lu_solve`, `cholesky_factor` and `cholesky_solve` on the GPU** for `float` and `double`, through `interface/device_dispatch.hpp` with the shared host fallback.
  - **CI compiles, links and loads the tests** in a `Linux x64 HIP` lane; hosted runners have no AMD GPU, so the tests skip there. Documented in `docs/architecture/hip-backend.md`.
- **The CUDA backend: NVIDIA GPUs through cuBLAS and cuSOLVER** (issue 1018, first part). The second backend on the accelerator core.
  - **`-DMTL5_WITH_CUDA=ON`** defines `MTL5::cuda`, an interface target over the CUDA toolkit; linking it defines `MTL5_HAS_CUDA`. The backend is header-only C++ over the C APIs, so the host compiler builds it and nvcc is not needed.
  - **`runtime::cuda`** in `include/mtl/interface/cuda_runtime.hpp`: `device<runtime::cuda>` (`cudaMalloc`), `shared<runtime::cuda>` (`cudaMallocManaged`) and `pinned<runtime::cuda>` (`cudaMallocHost`), zero-filled, copied by `cudaMemcpy`.
  - **`mult`, `lu_factor`, `lu_solve`, `cholesky_factor` and `cholesky_solve` on the GPU** for `float` and `double` operands in CUDA memory, any mix of orientations, with the host fallback for failed factorizations that Metal uses.
  - **Backend-neutral dispatch:** the operations call `include/mtl/interface/device_dispatch.hpp`, which picks the backend that owns the operands, instead of naming Metal; the factorization fallback moved to `interface/device_fallback.hpp`.
  - **CI compiles, links and loads the tests** in a `Linux x64 CUDA` lane; hosted runners have no NVIDIA GPU, so the tests skip there. Documented in `docs/architecture/cuda-backend.md`.
- **`dense_vector` and `dense2D` convert between host-accessible memory spaces** (issue 1012). Before, `y = A * x` did not compile for `y` in unified (now shared) memory, because `A * x` is a host vector and a container assigned only from its own type or an expression.
  - **An explicit converting constructor and an `operator=`** from a container whose parameter bundle differs only in the memory space. Orientation, dimensions, storage, size type and (for `dense2D`) index base must match.
  - **Assignment follows expression assignment:** a target over an external buffer receives the elements, a source of another size throws, and two views of one buffer copy nothing. The constructor needs a space that allocates.
  - **A space without host access**, as source or target, stays a compile error; device data moves through `mtl::copy` (issue 1017).
  - **Documented in** `docs/architecture/memory-spaces.md`, "Mixing spaces".

### Changed

- **Breaking: `memory_space::device` and `memory_space::unified` are replaced by `memory_space::device<R>` and `memory_space::shared<R>`** (issue 1017). They had no allocator, so no stored data is affected. Code that named them as views of caller-owned memory names a runtime: `device<R>` or `shared<R>`. `unified` is renamed `shared`, the word SYCL, Kokkos, Metal and OpenCL use.
- **`cholesky_factor` on Metal memory factors blocks on the GPU, and runs on the host below an order when LAPACK is linked** (issue 1036). `MPSMatrixDecompositionCholesky` on the whole matrix ran at 5.9 GFLOP/s at n = 2048 on an Apple M2. The backend now uses it only for the diagonal blocks, with MPS's triangular solve and matrix multiply for the panels and the trailing update: 112 GFLOP/s at n = 2048 and 282 at 4096, without LAPACK. With `MTL5_WITH_LAPACK=ON`, a matrix of order below `interface::metal::cholesky_gpu_min_order` (6144, where the GPU overtook Accelerate's `spotrf` on the M2) is copied to the host, factored there and copied back. The dispatch trace counts the hand-off as `potrf_metal_host`. The Metal CI lane gains a LAPACK entry on macos-26.
- **`cholesky_factor` on a row-major matrix calls LAPACK in place** (issue 1036). The LAPACK path copied a row-major `A` into a column-major scratch element by element, called `potrf('L')` and copied it back. Read as a column-major buffer, row-major `A` is `A^T`, whose upper triangle holds `A`'s lower triangle, so `potrf('U')` on `A`'s own storage gives `L` with no copy; the strictly upper triangle is left as it was. On an Apple M2 with Accelerate, `f32` at n = 2048 goes from 97 to 583 GFLOP/s.
- **`lu_factor` and `qr_factor` move a row-major matrix to and from LAPACK's column-major scratch with a cache-blocked transpose** (issue 1040). Both copies went element by element through `A(i, j)`, walking one side with a stride of a full row, and at n = 2048 they cost about as much as `getrf` itself. They now go through `detail::transpose_copy`, in 32 x 32 tiles on the raw arrays, writing the destination contiguously; the opposite order inside a tile is up to five times slower at a power-of-two n, where its strided writes all land in the same cache sets. On an Apple M2 with Accelerate, `f32` at n = 2048: row-major `lu_factor` 38.0 -> 16.8 ms, `qr_factor` 79.3 -> 57.8 ms (column-major: 11.2 and 51.9 ms). The factor, the pivots and `tau` are bit for bit what they were, and a test checks that a row-major LU and QR equal the column-major ones, pivots exactly and values to rounding (Accelerate's `geqrf` differs in the last bit between the scratch buffer and the matrix's own storage).

### Fixed

- **A failed resize no longer leaves a container over freed storage** (review of #1014). `contiguous_memory_block::realloc` released the old buffer before allocating the new one. If the allocation threw, an owning `dense_vector` or `dense2D` kept its old dimensions over no storage, and a later assignment of that size wrote through a null pointer. It now allocates first, so a failed resize changes nothing.

## [5.27.0] - 2026-11-30

Features since 5.26.0, so it is a minor release: the complex Schur form, `sqrtm`/`logm` and the Fréchet derivatives that finish issue 650, SIMD on scalable SVE (issue 427), `simd::exp` (issue 654), and memory spaces in the storage layer (issue 223). The CSR/CSC renaming (issue 1006) keeps the old names as deprecated forwarders: existing calls still compile, with a warning, except in builds that treat deprecation warnings as errors. The range also carries new BLAS sweep data for the i7-12700K (#1008). MAJOR stays at 5.

### Added

- **Memory spaces in the dense storage layer** (issue 223, first of two PRs). This is the prerequisite for the distributed (#224) and GPU (#225) backends.
  - **`include/mtl/memory/memory_space.hpp`:** `memory_space::host` (MTL5's over-aligned allocation, unchanged), and `device` and `unified`, which are declared but have no allocator until #225. It also adds the `MemorySpace` and `AllocatingMemorySpace` concepts.
  - **`mat::parameters` and `vec::parameters` take a memory space** as their last argument, defaulting to host. `parameters<>`, `dense2D<double>` and `dense_vector<float>` are the same types as before.
  - **`contiguous_memory_block` allocates through its space.** An owning block in a space without an allocator is a compile error.
  - **Element access needs a host-accessible space:** `A(i, j)`, `v[i]` and the iterators of `dense2D` and `dense_vector` do not exist for device storage, so host code cannot read it by accident. `data()` remains, and `const_view` keeps the space.
  - **So does every member that writes elements on the host:** the filling constructors, an owning copy of a view, expression assignment, and `+=`, `-=`, `*=`, `/=`. Move assignment still compiles in every space.
  - **The dispatch key:** `interface::memory_space_t<M>`, `host_resident_v` and `in_memory_space_v`. The BLAS, SuiteSparse, SIMD and threading dispatch require host-resident data.
  - **Documented in** `docs/architecture/memory-spaces.md`.
- **Memory spaces in `compressed2D`** (issue 223, second of two PRs).
  - **The three CSR arrays live in the space `Parameters` names.** For host memory, the default, they are `std::vector` as before, so `compressed2D<double>` and the return types of `ref_major()`, `ref_minor()` and `ref_data()` are unchanged.
  - **Another host-accessible space with an allocator** gets `std::vector`s with `detail::space_allocator`, a standard allocator that takes raw bytes from the space (`include/mtl/memory/space_allocator.hpp`). The inserter, the products, `symmetric_permute` and the solvers run on such a matrix.
  - **`compressed2D::memory_space`**, so the dispatch traits key on where a sparse matrix lives.
  - **A `compressed2D` in device memory, or in a space without an allocator, is a compile error.**
  - **UMFPACK's `crs_to_ccs`** takes any array type, not only `std::vector`.
- **`mtl::simd::exp` on `batch<float>` and `batch<double>` lanes, and over an array** (issue 654). This replaces a scalar `std::exp` per element in kernels such as softmax.
  - **One algorithm on both backends:** Cephes' range reduction and polynomial, with `2^k` built from the exponent bits. The scalar build, the Highway AVX2 build and a baseline x86-64 build give the same results, bit for bit, on 1,074,578 inputs. A target without hardware FMA differs in the last bit.
  - **Accuracy:** below 1.5 ULP for `float` (1.003 measured) and below 2 ULP for `double` (1.66 measured). `+inf`, `-inf`, NaN, overflow and underflow give defined results, and subnormal results are not flushed.
  - **Speed:** 0.50 ns/element with Highway AVX2 on an i7-12700K, against 1.44 for glibc's `expf`. The scalar fallback is slower than `expf`: it is there for identical results, not speed.
  - **Lane-wise `min(a, b)` and `max(a, b)`** on every lane type, with `std::min` and `std::max`'s NaN rule on every backend.
  - **Documented in** `docs/algorithms/simd-exp.md`.
- **Fréchet derivatives, condition numbers, `normest1` and `expm_multiply`** (issue 650, phase 4).
  - **`expm_frechet(A, E)`, `logm_frechet(A, E)`, `sqrtm_frechet(A, E)`** return `{f(A), L_f(A, E)}`.
    - **`expm` and `logm`:** `f([A E; 0 A])` (Mathias 1996), with MTL5's own precision-aware `expm` and `logm` on the 2n × 2n matrix.
      - `E` is balanced against `A` by a power of two, so `L(A, 2^k E) = 2^k L(A, E)` exactly.
      - Al-Mohy & Higham's (2009) dedicated algorithm for `expm` would take fewer operations.
    - **`sqrtm`:** the Sylvester equation `X L + L X = E`.
  - **`expm_cond`, `logm_cond`, `sqrtm_cond`:** the 1-norm relative condition number (Higham 2008, §3.4).
    - `normest1` on the Kronecker form, one derivative per column.
    - The adjoint products are derivatives at `Aᴴ`, since `f(z̄) = conj f(z)` for these three.
  - **`normest1`:** Higham & Tisseur's (2000) block 1-norm estimator.
    - For a matrix, or for an operator given as two callables.
    - A fixed seed makes it reproducible.
  - **`expm_multiply(A, B, t)`:** `e^{tA} B` without forming `e^{tA}`. Al-Mohy & Higham (2011), Algorithm 3.2, for a dense or `compressed2D` `A`.
    - **Products** go through A's stored entries, O(nnz) each, and `A − μI` is never formed.
    - **θ_m** come from `tools/expm_multiply_theta.py`, for nine unit roundoffs.
      - **Self-checks:** `θ_1 = 2u` and `θ_2 = (6u)^{1/2}`.
      - **The double row matches the published table**, apart from θ₁: 2.22·10⁻¹⁶, where the table prints 2.29·10⁻¹⁶.
  - **Errors and the range limits** (from the review of #993):
    - **`expm_multiply`** throws `std::overflow_error` when `‖t(A − μI)‖₁` would need more than 2^50 steps. The step count is an `int64_t`, because `long` is 32 bits on Windows.
    - **`expm_multiply` applies the shift μ and the scale t entry by entry,** before the products. So a large diagonal does not absorb an off-diagonal entry, and a tiny `t` does not let a product overflow.
    - **`normest1`** returns infinity when a product overflows. Its matrix overload applies `Aᴴ` from the stored entries, without a dense copy.
    - **The condition estimates** are infinite when `f(A) = 0` and the derivative is not, as for `logm_cond(I)`.
    - **`sqrtm_frechet`** throws `std::runtime_error` when its Sylvester solve had to perturb a pivot.
    - **`expm_frechet` and `logm_frechet`** recompute with `E` unscaled when balancing `E` upward would overflow the derivative's block.
  - **Tested:**
    - **Derivatives:** against divided differences at a diagonal matrix, and central differences at nonnormal real and complex matrices.
    - **Condition estimates:** against the exact Kronecker 1-norm, within a factor 3, as a lower bound.
    - **`expm_multiply`:** against `expm(tA) B` for dense, sparse, complex, shifted and large-norm `A`.
  - **Benchmarked:** `mtl5_bench` has a `sparse/expm_multiply` entry: `e^{−20A} b` on the 2-D Laplacian, checked against the closed form, on the `normest1` path. `frechet.hpp` is mapped to `expm`'s entry, whose kernels it runs at 2n.
  - Docs: `docs/algorithms/frechet.md`, `docs/algorithms/expm-multiply.md`.

- **`sqrtm(A)` and `logm(A)`: the principal matrix square root and logarithm** (issue 650, phase 3). Both work on the Schur form, so a real `A` stays in real arithmetic and a real matrix with complex eigenvalues gets a real result. An eigenvalue on the closed negative real axis throws `std::domain_error`, for a real and a complex `A` alike. A result too large to represent throws `std::overflow_error`.
  - **`sqrtm`:**
    - **Real `A`:** Higham's (1987) real Schur method. Square roots of 1×1 blocks, a closed form for 2×2 blocks, and block Sylvester equations (`sylvester`'s block solver) for the rest.
    - **Complex `A`:** Björck & Hammarling's (1983) recurrence.
  - **`logm`:** Al-Mohy & Higham (2012), Algorithm 4.1, as SciPy implements it.
    - **Square roots:** of `T`, chosen by `α_p(T − I)` against θ_m, with the norms of the powers computed exactly.
    - **`T^{1/2^s} − I`:** the Briggs helper (Al-Mohy 2012) forms its diagonal.
    - **The Padé approximant:** in partial fractions, with Gauss–Legendre nodes computed by Newton's method in the element type.
    - **Recomputed from `T`:** the diagonal, the real 2×2 blocks and the first superdiagonal (Higham 2008, (11.28)).
  - **θ_m for `logm`** come from `tools/logm_theta.py` (mpmath), for nine unit roundoffs, as `expm`'s do.
    - **They follow the paper's stated definition**, and are below its Table 2.1, which does not: for m = 1, `c_3 = −1/12` exactly, so `θ_1 = (12u)^{1/2} = 3.65·10⁻⁸`, where the table prints 1.59·10⁻⁵. Smaller values are the safe direction.
    - **They are capped at 0.9**, where the paper's ρ(r_m(X)) < π needs it: for half and bfloat16 from m = 4 or 5, and for float from m = 12.
  - **Near the limits of the range** (from the review of #992): entries near the overflow or underflow threshold give a finite result wherever the exact one is finite.
    - **Scaling:** `sqrtm`'s 2×2 blocks and the complex square root and modulus are scaled by powers of 4. The Briggs helper divides by each factor in turn, and the superdiagonal formula orders its multiply and divide.
    - **Pivots:** `sqrtm`'s recurrence uses no eps-relative threshold, since its equations are never singular. A nonnormal block has exact small pivots, and only an underflowed pivot throws `std::runtime_error`.
    - **Schur overflow:** a Schur form that overflowed (an eigenvalue past the largest double, from finite entries) throws `std::overflow_error`.
  - **Generic in the element type:** `+ − × ÷`, comparisons, `abs` and `sqrt`. `logm`'s recomputed entries also need `log` (and `atan2` for complex or 2×2 blocks) by ADL; a type without them keeps the Padé values.
  - **Tested:**
    - `logm(expm(B)) = B` and `expm(logm(A)) = A`, real and complex, normal and nonnormal;
    - closed forms: rotations, Jordan blocks, close eigenvalues;
    - near the identity, against the series `log(I + E)`;
    - a spectrum from 10⁻⁶ to 10⁶;
    - `float`, `long double` and class-typed reals with and without `log`.
    - Switching off the Briggs helper and the recomputation fails 14 of the assertions.
  - Docs: `docs/algorithms/sqrtm.md`, `docs/algorithms/logm.md`.

- **`schur(A)` for a complex matrix: the complex Schur form** (issue 650, phase 2). For `A` of `std::complex<R>`, `schur` returns `Q` unitary and `T` upper triangular, `A = Q T Qᴴ`, with the eigenvalues on `T`'s diagonal. It was a `static_assert` before.
  - **The in-house path** reduces `A` to Hessenberg form and runs LAPACK `zlahqr`'s single-shift complex QR iteration (`detail/complex_qr.hpp`). It keeps zlahqr's Ahues & Kahan deflation, its Wilkinson and exceptional shifts, and its real subdiagonal.
  - **Generic in `R`:** it uses only `+ − × ÷`, comparisons, and `abs` and `sqrt` of `R`. Division, modulus and square root are computed from the real and imaginary parts, by Smith's algorithm for the division. The Hessenberg reduction takes `std::abs` of a `std::complex<R>`, which libc++ computes with `std::hypot`, so a user-defined `R` compiles with libstdc++ only.
  - **LAPACK:** `dense2D<std::complex<float/double>>` dispatch to `cgees`/`zgees`. A non-void `Accumulator` selects the in-house path. That path keeps the default accumulation, since `householder_reflector` takes no single accumulator type for a complex matrix.
  - **`sylvester(A, B, C)` takes complex `A` and `B`.** It reduces them to the complex Schur form, and transforms with `Qᴴ`. For real and complex input alike, it now throws `std::overflow_error` when the back-transformed `X` is out of range, although the Schur-basis `Y` was not. It used to return infinities.
  - **The LAPACK copy is scaled too:** `zgees` scales by the largest complex modulus, which overflows for finite entries such as (0.8 max, 0.8 max).
  - **Measured:** worst case 3.5 n·ε backward error and 4.4 n·ε loss of unitarity, over ten matrix families with n ≤ 16. This holds for `complex<float/double/long double>`, a class-typed `R` (libstdc++), and entries near 1e±200 and 1e300.
  - Docs: "The complex Schur form of a complex matrix" in `docs/algorithms/eigenvalues.md`.

- **SIMD on scalable SVE: vector-length-agnostic reductions and GEMM** (issue 427; #985 and #986). On SVE without `-msve-vector-bits` (`-march=armv9-a`, `-mcpu=neoverse-n2`, or `MTL5_NATIVE_ARCH` with `MTL5_NATIVE_SCALABLE_SVE=ON`), `simd::batch` has one lane, because a scalable vector has no compile-time length.
  - **Why not a fixed-length `batch` per vector length:** GCC 15 and Clang 21 accept `arm_sve_vector_bits(N)` only when the whole translation unit is built with `-msve-vector-bits=N`. A header-only library can therefore hold a fixed-length SVE register for one length at most.
  - **The reductions (#985):** `reduce_dot`, `reduce_sum_squares` and the row-major `gemv` have vector-length-agnostic versions in `simd/scalable.hpp`.
    - They hold Highway's sizeless vectors in locals and take `Lanes(d)` at run time.
    - Each loop ends with a predicated partial vector.
    - `MTL5_SIMD_NO_SCALABLE_KERNELS` turns them off.
  - **The GEMM:** `detail::gemm_blocked` takes a `Tile` and picks it at run time, on a scalable target, for a same-type float or double GEMM.
    - **The copies:** `vla_tile<T, W>` for the 128-, 256- and 512-bit lane counts, each with the tile `derive_blocking` gives at that width. The one whose W equals the machine's lane count runs, so a copy never runs at a length it does not assume.
    - **The micro-kernel:** `simd::scalable::gemm_microkernel` keeps the C tile in named locals, since arrays of sizeless vectors are ill-formed.
    - **Reporting:** `gemm_plan_for` reports that copy's plan, and `detail::gemm_blocking<T>()` and `gemm_runtime_blocking<T>()` its blocks.
    - **What stays scalar:** mixed precision, the integer kernels and other lengths keep `batch`'s scalar tile.
  - **Measured on Neoverse N2** (CI's `native-scalable` lane, 128-bit SVE, the median of six rotated rounds):
    - `reduce_dot` is 3.7x (f32) and 1.5x (f64) the scalar fallback, and the row-major `gemv` 2.7x and 1.5x;
    - both equal NEON at this width (0.97-0.99x).
    - VLA versions of `axpy`, `scal` and the col-major `gemv` measured 0.7-1.0x of the fallback, which GCC vectorizes itself with SVE, so they were dropped.
    - The 192^3 GEMM (#986's head): f32 is 3.4x the single-lane tile and 1.5x NEON; f64 equals the single-lane tile, which GCC vectorizes with SVE, and is 1.5x NEON.
  - **Tested** under QEMU at 128, 256 and 512 bits from one binary. `test_scalable_kernels` covers every length to 300 and GEMM shapes around the tile edges.
  - **CI:** the `native-scalable` lane runs the full suite on N2, and times `benchmarks/scalable_speedup.cpp` as three builds: VLA, scalar and NEON.
  - Docs: `docs/performance/arm64-simd-neon-sve.md`.

### Fixed

- **CG and MINRES compile with an exact accumulator such as Universal's `quire`.** The test for a preconditioner that is not positive definite (#949, in 5.26.0) took the accumulator's rounding unit from `numeric_limits<Acc>::epsilon()`. A quire's `epsilon()` is itself a quire, which a posit does not convert from, so `cg<quire<...>>` stopped compiling. mp-iterative's `cg_precision` caught it. An accumulator whose limits say `is_exact` now rounds no worse than the value type, as the header's comment already said, and so does one whose `epsilon()` does not convert.
- **Configure warns when a Highway build's x86 flags enable FMA but not Highway's AVX2 target.**
  - **The case:** `-march=x86-64-v3` has no AES or CLMUL, which Highway's SSE4 and AVX2 targets need, so `mtl::simd` compiled Highway's SSSE3 target with 4 float lanes instead of 8.
  - **The failure it caused:** GCC's FMA contraction fused some of that target's separate multiply-adds and not others, so `test_tail_body_agreement` (`axpy`) failed. Body and tail rounded differently.
  - **The fix it suggests:** add `-maes -mpclmul` if the target CPU has them, or define `HWY_DISABLE_PCLMUL_AES` if it does not. Either selects AVX2 and makes the test pass. `MTL5_NATIVE_ARCH` also works, but only on a host with AES and CLMUL. Each build configuration's own flags are checked. See "Highway on x86-64-v3" in `docs/getting-started/build-options.md`.
- **`sylvester_triangular_scaled` bounds each block's right-hand side** (issue 997).
  - **The cause:** the solve scaled only at a division by a pivot below 1, as reference `trsyl` does. A block's right-hand side, `C_kl` minus sums of products of `A`, `B` and the `X` already solved, could overflow first. `X` then came back infinite with `scale = 1`, although the exact `X` fits. Example: `A = [2 32; 0 4]`, `C = (−c, c)` with `c = 7·2^1019`, whose first row needs `−9c`. The back substitution inside a 2×2 block had the same gap.
  - **The fix:** before forming each block's right-hand side, the in-house solve bounds it in binary exponents, and scales `X` and `scale` by a power of two once the bound passes `max / 32`. Each block's back substitution is bounded the same way. This is the idea of LAPACK's `trsyl3`. A LAPACK `trsyl` result with an infinite entry, or with a scale that underflowed to 0, is solved again in-house.
  - **`sylvester_triangular`** retries with the scaled solve when its unscaled solve overflows, and returns `X` when dividing back fits. It no longer reports such an `X` as too large to represent.
  - **A saturating type** (no infinity, such as a posit) takes the guarded solve in `sylvester_triangular` too. A saturated product followed by a division could otherwise return a wrong finite `X`.
  - **A scale factor that would underflow** (in binary16, `2^-25` rounds to 0) throws `std::overflow_error` instead of returning `scale = 0` with a nonzero `X`.
  - **Ordinary input** keeps `scale = 1` and the same `X`, bit for bit.
- **`sylvester` no longer rejects a large finite `C` whose solution is representable** (issue 991).
  - **The cause:** the basis change `Q_Aᴴ C Q_B` can grow an entry by up to `√(m n)`, and so can `Y`, the triangular solve's products, and the back-transform `Q_A Y Q_Bᴴ`. A finite `C` was then reported as "C has a NaN or infinite entry", and a representable `X` as too large to represent.
  - **The fix:** `C` and `Y` are scaled by powers of two when the bound requires it, and `X` is scaled back. A triangular solve that overflows, in `Y` or in its products of the Schur forms with `Y`, is repeated for a right-hand side scaled by a bound from `m + n` and the largest Schur entry. Ordinary input gives the same `X` bit for bit.
  - **Each error now names its cause:** a non-finite `A`, `B` or `C` (checked in the caller's basis), a Schur form beyond the range although the input is finite, or an `X` that is out of range.
- **`run_scaling_297.sh` and `.ps1` follow the run contract** (issue 477). They were the last harnesses without it.
  - **`OUTDIR` is required** (`-OutDir` in the `.ps1`). The default was `benchmarks/data`, shared by every machine, and the script deletes its CSVs before writing, so a run on a second machine overwrote the first's committed results (the failure #439 fixed in `run_scaling.sh`).
  - **Preflight gates the session,** before the build and again before measuring, and a failure stops it. It ran with `--report-only` before, so a dirty tree or a competing build was recorded but not stopped. `ALLOW_DIRTY=1` (`-AllowDirty`) accepts a dirty tree and records it.
  - **Every sidecar records `thermal_after_c`,** the pinned cores and `harness_interleaved=0`. The `.ps1` wrote no sidecar of its own before: it now keeps the binary's and completes it as `run_scaling.ps1` does.
  - **Reading a CSV with no sidecar:** `docs/benchmarks/systems.md` reads it as pre-contract, with less to go on: the commit, the build and the machine state are unknown.

- **`MTL5_NATIVE_ARCH=ON` on scalable-SVE AArch64 uses NEON, not a one-lane batch** (issue 720; #983). With GCC, `-march=native` on Neoverse N2, V1 and V2, Graviton 3 and 4, and Grace enables SVE without a fixed vector length. Highway then picked its scalable `SVE2`/`SVE` target, and `mtl::simd::batch`, which has no compile-time lane count for it (#427), fell to one lane. The most tuned build had no SIMD, and was slower than the portable default.
  - **The fix:** with Highway on AArch64, CMake test-compiles the native flags. When they define `__ARM_FEATURE_SVE` without a fixed `__ARM_FEATURE_SVE_BITS`, it adds `HWY_DISABLED_TARGETS=HWY_ALL_SVE` (build interface only). Highway then takes the best NEON target the flags allow.
  - **On N2:** `NEON_BF16` with 4 f32 lanes, and all 321 tests pass in CI's `native` lane. Without AES the target would be `NEON_WITHOUT_AES`, as measured under qemu.
  - **`MTL5_NATIVE_SCALABLE_SVE=ON`** keeps the scalable target, with a configure warning. The new `native-scalable` CI lane uses it, and pins `size == 1` until #427.
  - **Flags that fix the vector length** (`-msve-vector-bits=N` in `MTL5_NATIVE_ARCH_FLAGS`) keep SVE and are left alone.
  - Docs: `MTL5_NATIVE_SCALABLE_SVE` in `docs/getting-started/build-options.md`; R4 in `docs/performance/arm64-simd-neon-sve.md`.

### Changed

- **CSR and CSC, not CRS and CCS** (issue 1006). The headers and docs named each compressed sparse format two ways. They now use the CSR/CSC names throughout, as SciPy, MKL, cuSPARSE and SuiteSparse do.
  - **Public functions renamed:** `sparse::util::crs_to_csc` to `csr_to_csc`, `sparse::util::csc_to_crs` to `csc_to_csr`, and UMFPACK's `interface::crs_to_ccs` to `interface::csr_to_csc`. The old names remain as `[[deprecated]]` forwarders.
  - **Internal names renamed:** `detail::mult_sparse_crs*`, `detail::is_transposed_crs_v`, and private helpers in `ilut`, KLU and CHOLMOD.
  - **Unchanged:** the benchmark kernel name `crs_dense` and its recorded data, the page slug `performance/ikj-gemm-and-crs-dense`, the example trace keys, and the session logs.

## [5.26.0] - 2026-11-28

Features since 5.25.0, so it is a minor release. Among them is `randsym_indefinite` (#970), which mtl5-python needs. MAJOR stays at 5.

### Added

- **The #885 campaign: every capability card from one commit, large cards on the x86 machines, and #778's run-time width checked** (issue 885; #980, #981).
  - **One commit, `b2d022726b3d`.** A medium pair ran on the five #737 machines and the Ryzen 7 8845HS, and a large pair on the i7-12700K, the Xeon E5-2420 v2 and the Ryzen 9 8945HS. Each pair's second session started after a cold boot. The i7-12700K's did not, because the campaign ran from it. Within ±5% between each pair: 733-843 of 816-858 entries.
  - **Large cards.** Memory was enough on all three x86 machines, the Xeon's 15 GB included. `publish_platform.cmake` now writes one page per class (#980): `medium` is the standard card, `cards/<machine>.md`. Another class gets `cards/<machine>-<class>.md`, linked after the card in the Systems table. Latest and earlier sessions count that class only.
  - **Windows Update** installed during three of the Windows sessions, as their sidecars' `background_activity` records. They are not on the cards, and the pairs were re-run.
  - **#778, with the run-time table in place:** within 3% on the Xeon (worst 1.9%) and the Ryzen 7 (1.000).
    - **The Ryzen 9 misses for f32:** 1.136 under clang-cl, 1.055 under MSVC. In some runs its f32 kernels at W = 8 slow by 12-16% while W = 6 does not, and other runs of the same binary are at 1.000.
    - **The Zen 4 entry stays 8.** The Ryzen 7 shares it, is at 1.000 in every run, and would lose about 10% at 6. CPUID can't tell the two parts apart. `docs/benchmarks/interleave-width.md` records this.
- **Every benchmark harness writes the full sidecar, and `check_sidecars.sh` checks its keys** (issue 930; #975). Ingested by mtl5-python at c9118b8, 152 of 290 committed runs were incomplete, and so excluded from every trend. Most came from harnesses that never wrote `clock_policy` or `bench_cpus`.
  - **`benchmarks/sidecar_keys.txt`** is mtl5-python's `REQUIRED_KEYS`: the 27 keys a run needs. `cxx_flags` and `cpu_vendor` may be empty.
  - **A key that doesn't apply still gets a value,** such as `pool_size=1`, `bench_cpus=unpinned` or `clock_policy=not applied`. There are no per-producer exemptions, because mtl5-python has none.
  - **Two halves.**
    - **The binary** writes the build and the machine's identity through `benchmarks/harness/sidecar.hpp` (`write_build_keys`). `bench_sparse`, `bench_klu` and `bench_superlu` now write a sidecar at all; the scoreboards' sidecars had been written by hand. `bench_column_sweep`, compiled without CMake, prints its half with `--sysinfo`.
    - **The harness** adds the run's keys through `benchmarks/sidecar.sh` and `sidecar.ps1`: benchmark, machine (`$BENCH_MACHINE`, which the profiles set from their file name), class, pinning, clock policy and the preflight record. Every `run_*.sh` and `.ps1` harness fails if a sidecar is still incomplete, or was not written at all.
  - **Other producers.**
    - `run_column_sweep` drops its own key dialect.
    - `run_scaling_297.sh` writes sidecars now.
    - `benchmarks/run_with_sidecar.sh` wraps any binary that has no script of its own.
    - `interleave_table.py` writes the sweep's own values for the four keys it used to drop.
    - `run_int_bench.sh` writes `bench_all`'s console banner as comments. mtl5-python's parser counted those lines as faults, so the int runs were incomplete with every key present.
  - **`check_sidecars.sh`** requires every key, non-empty unless `empty-ok`. It also rejects a key with two different values, and a line that is not `key=value`, a comment or blank. A derived report (`derived_by=`, the tracking comparisons) needs its provenance keys instead. The 154 sidecars that were already incomplete are grandfathered in `benchmarks/data/.sidecar-incomplete`. That list is a ratchet like `.sidecar-exempt`, and a line goes only when its sidecar is removed or completed from recorded evidence.
  - **Verified:** fresh sidecars from seven harnesses, among them the Windows column sweep on the Ryzen 9 NUC, are in the complete tier by mtl5-python's own `parse_sysinfo` and `REQUIRED_KEYS`. `run_nc_bench`, `run_vendor_nested` and three `.ps1` harnesses were not run, because they need several library builds, a vendor BLAS or a long session.
  - Docs: "Every sidecar carries every required key" in `benchmarks/README.md`.
- **`mtl5_bench` results carry a definition version and their sample spread** (issues 928 and 929; #973). Both are for mtl5-python's trend analysis (stillwater-sc/mtl5-python#121). The fields are additive, so the schema stays `mtl5-bench/1`.
  - **`version` (#928):** each registered entry has an integer definition version (`r.add(area, op, dtype, make, version)`, default 1), written beside `area`, `op`, `dtype` and `shape`.
    - Bump it when a run would no longer measure the same thing: the problem (also at the same shape string), the work model (`flops`, `bytes`) or what the check compares. A faster implementation does not bump it.
    - `blas2/symv/f64` (#745, its byte model) and `krylov/tfqmr+ilu0/f64` (#752, its matrix) start at 2. Every published session was measured after both changes.
    - `tracking/track_sessions.py` and `compare_sessions.py` report an entry whose version changed as not compared, a new series. A session from before #928 records no version and is compared as before.
  - **The spread (#929):** each timed result also has `p10_s`, `p25_s`, `p75_s`, `p90_s` and `max_s`, from the samples already sorted for the median.
    - The rule is `sorted[min(n − 1, floor(q·n))]`, so every value is a measured sample. `median_s` is unchanged, and `p10_s == min_s` below ten samples.
    - `mtl5_bench --samples` also writes the sorted samples (`samples_s`).
  - **`benchmarks/platform/check_results.py`** checks the fields. Every time must be a finite number and the quantiles must be in order. With `samples_s`, each quantile must equal the sample the rule picks.
    - CI runs it on the bench lane with `--samples`, and on every OS's platform smoke session.
    - Two review fixes: a NaN timing passed the order checks, since every comparison with NaN is false, and a non-numeric sample crashed the checker.
  - Tests: `test_check_results.py` (11) and `test_track_sessions.py` (16). Docs: "What each result records" in `benchmarks/README.md`.
- **`randsym_indefinite(n, kappa, mode, num_negative)`: a symmetric indefinite matrix with cond₂ = κ** (issue 961; #970). `randsym(n, kappa, mode)` draws its eigenvalues from `make_sigma` in [1/κ, 1], so it only ever built SPD matrices. There was no way to ask for a symmetric matrix with a given condition number, spectrum mode and number of negative eigenvalues, the usual specification for testing LDLᵀ, MINRES and `inertia` / `is_indefinite`. mtl5-python binds it (stillwater-sc/mtl5-python#165).
  - **What it builds:** `make_sigma`'s spectrum with `num_negative` of it negated. For n ≥ 2, cond₂(A) = κ, and the inertia is (n − `num_negative`, `num_negative`, 0). n = 1 gives [±1] whatever κ is, and n = 0 an empty matrix.
  - **Which eigenvalues are negated:** a random subset of positions, drawn from the engine after the spectrum, as LAPACK's `DLATMS` does with `RSIGN = 'T'`. The draw is a partial Fisher–Yates over the raw engine stream, so a seed negates the same positions with every standard library. A test pins seed 961's positions, {0, 4, 5}, so CI's eight platforms check it.
  - **`num_negative = 0`** draws nothing for the subset and gives `randsym`'s matrix for the same seed. `num_negative > n` throws.
  - **A new name, not a `randsym` overload:** `randsym(n, kappa, mode, num_negative)` would have the parameter types of the seeded `randsym(n, kappa, mode, std::uint64_t seed)`, since `std::size_t` is `std::uint64_t` on Linux and macOS.
  - **`randsym`'s mode form is unchanged.** Its documentation now says the result is SPD and points to `randsym_indefinite`.
  - Tests: `test_randsym.cpp` ([961]). Docs: `docs/generators/tier3-spectral-control.md`.
- **Wall-clock tracking of `main` on the benchmark machines, and the instruction-count gate on arm64** (issue 944, item 3; #962). This completes #944.
  - **`benchmarks/tracking/track.sh`** is run by hand when the lab machines are on. Their power is managed manually, so nothing schedules it.
    - It measures `origin/main` in a scratch worktree, on every machine in `benchmarks/tracking/hosts.txt` at once. Each machine runs under its own #737 profile, with pinned cores and its clock policy. Remote machines go through `remote_session.sh`.
    - It publishes each session's data into `benchmarks/data/<machine>/mtl5_bench/`, and compares the session with that machine's previous one.
    - `--pr` commits the results and opens a PR. `--only` runs a subset.
    - Every row of `hosts.txt` is checked before any session starts, and an interrupted run stops its sessions before removing its worktree.
  - **`publish_platform.cmake -DDATA_ONLY=ON`** copies a session into `benchmarks/data/` and stops there. The card pages stay on the paired sessions they were published from, since one session has no repeatability band.
  - **`benchmarks/tracking/track_sessions.py compare`** is the comparison across commits. Per run, it takes the median of the per-entry time ratios, the rule from `analyze_gate.py`, and marks the run slower or faster outside ±2%. It lists the entries outside ±10%, and the sidecar fields that changed besides the commit, such as the compiler, kernel or clock policy. It is a report and gates nothing. Each report's JSON carries a `.sysinfo` naming its two sessions.
  - **`track_sessions.py page`** writes [`docs/benchmarks/tracking.md`](docs/benchmarks/tracking.md), with the latest report and the history for each machine.
  - **The instruction-count gate on Linux arm64:** `native-arm64` and `native-fast-arm64` run on `ubuntu-24.04-arm`, so the NEON paths are gated as the x64 ones are. They target baseline armv8-a, since valgrind does not support SVE. Each configuration has its own baseline artifact.
  - **Per-configuration acceptances:** `benchmarks/regression/accepted.json`'s `max_ir` is now a map from configuration to count. A configuration that isn't listed is still gated, and a single bare number is refused. One number per kernel could not accept the same change in builds that count it differently.
  - **The first run, at f98777e:** the i7-12700K, Xeon E5-2420 v2, Jetson Orin and Ventuno Q were steady, with every run's median ratio between 0.994 and 1.002. Three entries moved on several machines:
    - `sparse_cholesky.factor` on a 3-D grid is about 30× faster (#868);
    - `minres+diag` is 43–55% slower on all four, with the same iteration count. This is #869's overflow-safe M-norm (#963);
    - the native SOR sweep on AArch64 alternates between two speeds, 1.7× apart, across commits (#964).
  - **The second run, at 57512adcb8fe** (session `20261127T143612Z`, #965), is published in the same data directories.
  - Tests: `test_track_sessions.py` (14) and `test_ir_gate.py` (16), both run in `bench-regression.yml`. Docs: `benchmarks/tracking/README.md`, `benchmarks/regression/README.md`.
- **`condest()`, transposed solves and a checked refactor for native KLU** (issue 946, its optional items, after #951's `rgrowth()` and `rcond()`).
  - **`klu_numeric::condest(A)` and `lu_numeric::condest(A)`** estimate the 1-norm condition number ‖A‖₁‖A⁻¹‖₁, as SuiteSparse's `klu_condest` does. They use Hager's method with Higham's refinements (ACM TOMS 1988, Algorithm 4.1), in at most 11 solves with A and Aᵀ. The estimate is a lower bound. It matched the exact κ₁ (formed column by column) on all four test matrices, among them a 16 × 16 Poisson grid and a 1-D Laplacian of order 200 with κ₁ = 2.0e4.
  - **`klu_numeric::solve_transpose(x, b)` and `lu_numeric::solve_transpose(x, b)`** solve Aᵀx = b. For KLU, Bᵀ is block lower triangular, so the blocks are solved first to last and the row scaling is undone. Both are what `condest` needs, and what an adjoint solve needs. x and b may alias.
  - **`native_klu_refactor(A, prev, {.min_rgrowth = g})`** throws `klu_growth_error` (a `std::runtime_error` that carries the measured growth) when the refactorization's `rgrowth()` is below g, or NaN. `prev` is left untouched, so a SPICE-style loop can catch the error and call `native_klu_factor` afresh. The default, 0, checks nothing, and the two-argument form is unchanged.
  - Tests: `test_native_klu.cpp` ([946]) and `test_shim_genericity.cpp`.
- **A benchmark regression gate on every PR** (issue 944, items 1 and 2). Until now nothing in CI compared a PR's performance with main's. Shared runners cannot time reliably (#454), so the gate counts instructions instead.
  - **`bench-regression.yml`** builds `mtl5_bench` twice, native and native-fast (Highway, the blocked GEMM). It runs 14 kernels from `benchmarks/regression/kernels.txt` once each under callgrind: GEMM, GEMV, dot, norm, axpy, LU, Cholesky, QR, SpMV, the sparse triangular solve, native KLU, CG and BiCGSTAB. Then it compares each count with main's latest baseline artifact. A rise of more than **2%** fails the PR, and the table goes to the job summary.
  - **`mtl5_bench --count ID`** runs one registry entry once, untimed, inside `mtl5_bench_counted_region()`, which is all that `callgrind --toggle-collect` counts. Setup, a warm-up run and the correctness check are outside it. Two counts of one binary are identical, and all 14 kernels take about 3 s under callgrind.
  - **Counts don't depend on the runner.** Valgrind passes the host's cache description through, and the blocked GEMM derives kc and mc from it. So `ir_gate.py` pins `MTL5_NUM_THREADS=1`, kc = 256, mc = 96 (through `MTL5_ENABLE_BLOCKING_OVERRIDE`, which the build must define) and `MTL5_NC_MODEL=m0_default`, and records the pins with the counts.
  - **Accepting an intended increase:** the PR commits the kernel, its new count (`max_ir`) and a reason in `benchmarks/regression/accepted.json`. The kernel passes up to that count and no further. Once main's baseline carries the count, the acceptance is reported as stale.
  - **`benchmarks/regression/ir_gate.py`** (`count`, `compare`) uses the Python standard library only, and its own tests run in the workflow (`test_ir_gate.py`: an equal count passes, a doubled one fails, plus acceptances, edges and parsing).
  - **Dispatch tests:** `include/mtl/detail/dispatch_trace.hpp` is a hook (`MTL5_DISPATCH_TRACE`, compiled out otherwise). With it, a test reads which kernel each `mult` took: BLAS, the blocked GEMM, the SIMD GEMV or the generic loop. `test_mult_dispatch.cpp` and `test_mult_dispatch_generic.cpp` check the paths on all eight platforms, with and without the native-fast path. With the blocked-GEMM branch disabled, the first test fails.
  - The wall-clock tracking on the benchmark machines, #944's item 3, followed in #962 (above). Docs: `benchmarks/regression/README.md`.
- **Error code 7: a preconditioner that is not positive definite** (issue 949). `minres` and `cg` require a symmetric (Hermitian) positive definite M. Both now stop with `basic_iteration::not_positive_definite` (7), at the first step where vᴴM⁻¹v is negative beyond the rounding of its dot product (n·ε·‖v‖‖M⁻¹v‖), with x as the last valid step left it.
  - **MINRES** used to take the absolute value of a negative vᵀM⁻¹v. On tridiag(1, [4, −3, 4, −3, …], 1) with M = `pc::diagonal` it ran 149 iterations and returned 2, the code of a γ = 0 breakdown, with 96% of the residual left. It now returns 7 before the first iteration.
  - **CG** failed only on ρ == 0 exactly. With an SPD A and M = diag(4, −3, 4, −3, …) it now returns 7 where it formerly reported convergence (0).
  - An SPD M is unaffected, including at 2^±600 for MINRES and 2^±300 for CG. (CG with M at 2^±600 fails with or without this change: its dot products are not range-scaled as MINRES's are, #671.)
  - The imaginary part of a complex vᴴM⁻¹v is not tested. An ill-conditioned HPD M can give one through the rounding of its solve, of order cond(M)·ε, so no tolerance independent of M separates the two.
  - The test is `itl/krylov/spd_check.hpp`. `examples/phase13_krylov_multigrid/krylov_comparison.cpp` Part 3 now shows 7. Tests: `test_minres.cpp` and `test_cg.cpp` ([949]).
- **Pivot growth and rcond for native KLU and sparse LU** (issue 946). `native_klu_refactor` keeps the earlier pivot sequence. A pivot that the new values make exactly zero throws. One they make tiny but not zero was accepted: `num_perturbed` stayed 0, and the solve could be wrong in every digit. Two checks, after SuiteSparse's `klu_rgrowth` and `klu_rcond`, let a caller detect this and factor afresh:
  - **`klu_numeric::rgrowth()`** is the reciprocal pivot growth: the minimum, over the columns of every diagonal block, of max |B(:, j)| / max |U(:, j)|, capped at 1. It costs O(nnz(B) + nnz(U)). The issue's 2 × 2 example (pivot on 2, refactored with 1e-20 in its place) gives about 1e-20 after the refactor, and more than 0.1 when factored afresh. On SuiteSparse's `adder_dcop_01` → `_02` circuit sequence, measured through mtl5-python, the block growth max |U| / max |B| was 1.7 for a fresh factorization and 4.4e35 for the refactor.
  - **`klu_numeric::rcond()`** is min |u_kk| / max |u_kk| over every block's U, in O(n). It is a cruder check.
  - **`lu_numeric::rgrowth(A)` and `lu_numeric::rcond()`** do the same for `sparse_lu_numeric` and `sparse_lu_refactor`.
  - A NaN in the values gives a NaN rather than a good-looking growth.
  - The refactors' comments now describe this failure.
  - Not done: `condest()` (Hager–Higham, which needs a transposed solve) and an opt-in growth threshold on `native_klu_refactor`.
  - Tests: `test_native_klu.cpp` ([946]) and `test_shim_genericity.cpp`.
- **Multilevel separators for nested dissection** (issue 922): `nested_dissection` takes a separator method, `nd_separator::multilevel` (the new default) or `nd_separator::level_structure` (the 5.25.0 behaviour). Write `nested_dissection{nd_separator::level_structure}`, or `nested_dissection{cutoff, balance, method}`. There is still no external dependency.
  - **The multilevel separator** (`multilevel_separator.hpp`) works in METIS's style:
    - It coarsens by heavy-edge matching in a random order, down to about 100 vertices.
    - On the coarsest graph it tries several breadth-first regions, holding 1 − `balance`, the midpoint, and 50% of the weight (30%, 40% and 50% at the default 0.7), and takes each region's boundary as a separator.
    - While uncoarsening, it refines the separator with vertex-separator Fiduccia–Mattheyses: a bounded hill-climb with rollback, under the `balance` bound.
    - Finally it thins the separator, so that every separator vertex touches both sides.
  - **The level-structure separator** is also refined, and the smaller of the two balanced separators is taken. On grids, the lopsided corner cuts of a level structure can be shorter than anything the coarse graphs suggest.
  - **Determinism:** the random choices use splitmix64 with a fixed seed, and every priority has a total order. The permutation is the same with every compiler and standard library, and a test pins its hash.
  - **Measured Cholesky nnz(L) relative to AMD, with the level structure's in parentheses:**
    - 2-D grids: 1.02 (1.04) at k = 64, 0.82 (0.84) at k = 256, 0.76 (0.78) at k = 512.
    - 3-D grids: 0.88 (0.95) at k = 12, 0.60 (0.64) at k = 32.
    - A 256² grid with 60 holes: 1.06 (1.13).
    - Random geometric graphs: 1.17 (2.05) in 2-D at n = 50 000, and 0.70 (1.44) in 3-D at n = 30 000.
  - **Measured flops relative to AMD:**
    - 0.50 (0.54) at k = 512 in 2-D;
    - 0.33 (0.36) at k = 32 in 3-D;
    - 0.44 (1.53) on the 3-D random geometric graph.
  - **Cost:** the multilevel ordering takes 10 to 40 times AMD's time:
    - 0.45 s against 0.01 s on a 256² grid;
    - 2.0 s against 0.06 s on a 512² grid;
    - 0.46 s against 0.03 s on the 3-D random geometric graph.
    
    The level structure takes 3 to 4 times AMD's time. Choose it when the ordering time matters more than the fill.
  - Tests: `test_nested_dissection.cpp`. Docs: `docs/algorithms/nested-dissection.md`.
- **Animated pedagogical examples, and Phases 1 and 2** (issue 933, first of three PRs). The pedagogical examples page now starts at Phase 1, and its examples have animations embedded beside them that replay the numbers MTL5 computes.
  - **Four new examples**, each with a program, a description on the page, and an animation:
    - 1A, Leontief's input-output economy (`examples/phase01_core_types/leontief_economy.cpp`): initializer lists, value semantics, row- and column-major storage, the production rounds x = d + Ad + A²d + ...
    - 1B, Kirchhoff's laws and the Wheatstone bridge (`kirchhoff_network.cpp`): stamping with `update_plus`, amending a finished matrix with a second inserter, the CRS arrays.
    - 2A, Dürer's magic square through views (`examples/phase02_views_permutations/durer_magic_square.cpp`): `trans`, `mapped` for scattered sub-matrices, `permutation_matrix` and `reorder`.
    - 2B, Cuthill-McKee bandwidth reduction (`bandwidth_reduction.cpp`): permutation vectors, `symmetric_permute`, `mapped(A, p, p)`, RCM. Bandwidth goes from 128 to 12 on a scrambled 12 × 12 grid.
  - **3A** (the heat equation) has its animation: both CG runs' iterates and true residuals, step by step.
  - **Traces.** With `--trace <file>`, an example writes what it computed as JSON (`examples/common/trace.hpp`). Without the flag its output is unchanged. The traces are committed in `docs-site/src/data/traces/`, and `tools/regen_example_traces.sh` rebuilds and rewrites them.
  - **The animations** are Astro components in `docs-site/src/components/examples/`, inline SVG with no new npm dependencies. Each has play, step and scrub controls. With reduced motion an animation rests on its final frame. Each works in both themes and has a text alternative with its trace's key numbers. `docs-site/tests/` checks what each animation draws against its trace (164 tests), and `examples/common/test_trace.cpp` (CTest) tests the trace writer.
  - The page moved from `docs/modernization/examples.md` to `docs/site/modernization/examples.mdx`, so that it can embed the components.
  - **3B to 5B** (the second PR) have their animations:
    - 3B: CG against BiCGSTAB at four values of ε (a selector). BiCGSTAB converges at every ε, while CG reaches its 500-step limit, with a residual of 2440 at ε = 0.01. The converged solution overshoots because the cell Péclet number exceeds 1.
    - 4A: the inserter filling the grid matrix, then GMRES(5), GMRES(20) and CG. GMRES(5) slows after its first restart.
    - 4B: what Jacobi and Gauss-Seidel sweeps do to a smooth and an oscillatory error mode. The SOR residual across ω has its smallest value at ω_opt = 1.884.
    - 5A: least-squares fits by degree. The normal equations stall between 3e-5 and 1.2e-4, and Cholesky fails from degree 15, while QR reaches 1.2e-10. The plot sets cond(V)² against the saturating eigenvalue estimate.
    - 5B: LU, Cholesky and QR one elimination step at a time, rebuilt from MTL5's factors, with textbook flop counts. Cholesky's pivot of −0.167 on the indefinite matrix stops it.
    - `convection_diffusion` and `smoother_convergence` print new sections (an ε sweep, an ω sweep, and the smoothing experiment). `least_squares_qr` and `solve_three_ways` print what they printed before.
  - **6A to 7B** (the third PR) complete the set:
    - 6A: the string's modes vibrating at √λ_k, on the analytic curve; the membrane's Kronecker modes; and a lopsided Laplacian's eigenvalues meeting at 2 when d = 1, then leaving the real axis as conjugate pairs.
    - 6B: the data turning onto its principal axes, then the rank-2 and rank-1 reconstructions. Their errors are σ₃ and √(σ₂² + σ₃²) (Eckart–Young).
    - 7A: one matvec row by row, and the memory that COO, CRS and ELL read for it, ELL's padding included.
    - 7B: the stored entries each view reads, and CG on the Hermitian view.
  - **`solve_three_ways` (5B) uses the test-matrix generators** (issue 937). Its hand-built matrices could not show the example's own claim against `inv(A) * b`: LU, Cholesky, QR and the inverse agreed to 1e-16 on them.
    - Part 1 solves `generators::lehmer(4)` (SPD, cond 12.2), and Part 2 `generators::wilkinson(4)`, Wilkinson's W₄⁺: symmetric tridiagonal with one negative eigenvalue, printed with `eigenvalue_symmetric`. Cholesky fails at step 2 with a pivot of −0.167. The issue suggested W₇⁺; W₄⁺ has the same inertia and keeps the 5B animation at 4 × 4.
    - A new Part 3 sweeps `generators::hilbert(n)` for n = 4 to 15. The three factorizations stay backward stable (at most 8.7e-16, about 4ε), while the inverse's backward error rises from 2.1e-13 to 6.4e-4. LU's forward error stays below cond(H)·ε wherever the SVD resolves cond(H). Cholesky fails from n = 13. The commentary is computed from the run, including the caveat that `condition_number` is unreliable past about 1e16.
    - Part 4, the preconditioner preview, builds its matrix with `generators::laplacian_1d`. The iteration counts are unchanged.
    - A second 5B figure, `HilbertSweep`, plots the backward and forward errors against n. Seven new tests pin its caption's claims.
  - **Fixed, `vibrating_string`:** Part 3 was titled for complex eigenvalues and its takeaway said such perturbations create complex pairs, but every eigenvalue it printed was real. It now says why: one asymmetric entry is not enough. It adds the lopsided-Laplacian sweep, whose eigenvalues become complex for d > 1. Its error columns no longer run into the column before. It also gives the corner entry's bound (issue 938): the eigenvalues are real exactly for −1 ≤ s ≤ 5/4, since det(B − λI) = μ⁴ − 3μ² + 1 + s with μ = λ − 2, and a sweep of s shows them leave the real axis between 1.25 and 1.3.

### Fixed

- **The CSR SOR and Gauss-Seidel sweeps no longer depend on code alignment** (issue 964; #979). On AArch64 the native SOR sweep ran at one of two speeds, about 1.7× apart, from commit to commit, including commits that never touched it.
  - **The cause:** the inner row loop, 40 bytes with a branch on every column index, was slow when it straddled a 64-byte boundary. `-falign-functions=64` alone put `main` in the slow mode (5.35 ms against 2.95 on the Ventuno Q).
  - **The change:** `sor<compressed2D>` and `gauss_seidel<compressed2D>` sum the off-diagonal terms in two loops around the diagonal's position, which is found once at construction. The terms and their order are the same. Without fused multiply-adds, the results are bit for bit the same. Where the compiler contracts to FMA (GCC's default GNU dialect on FMA hardware), they differ by rounding.
  - **Measured:** sor1.5 runs at 2.96-2.98 ms under all five alignment flags, against 2.94-5.36 before. It costs about 1% where the old form was fast, and nothing on the i7-12700K. `coordinate2D` and `ell_matrix` use the same sweep.
  - **Tests and gate:** `test_smoothers.cpp` checks both against the per-entry-test form. The check is bit for bit without `__FP_FAST_FMA`, and within 64 ulps with it. `smoother/gauss_seidel/f64` and `smoother/sor1.5/f64` join the instruction-count gate, which now has 17 kernels.
- **MINRES with a preconditioner scaled beyond about 2^±700** (issue 971; #977). The new Lanczos vector is formed before it is normalized, so for M scaled by s it scales as s^(−1/2), and its solve z_new = M⁻¹v_new as s^(−3/2). That solve left double's range first, while every other quantity of the step stayed in range out to about 2^±1000.
  - **What failed:** A = tridiag(−1, 4, −1), n = 50, M = diag(4s). From 2^750 up, a false breakdown (code 2) at the second iteration; from 2^−700 down, a non-finite step (code 6).
  - **The fix:** when the M-norm could not take its plain form, and the solve left the range (z_new non-finite, or zero or subnormal throughout while v_new is not), the solve is redone on v̂ = 2⁻ᵉv_new.
    - β̂ = 2⁻ᵉβ_new exactly, so the recurrences take β_new = 2ᵉβ̂, and v and z are normalized by β̂: the same vectors.
    - The code-7 flag of the discarded first M-norm is cleared.
    - The normal path runs nothing extra, and the 128² Poisson benchmark takes the same time.
  - **The result:** from 2^±300 to 2^±1000, MINRES takes the iterations of s = 1, with x within rounding. A preconditioner that is not positive definite, reached only at a later Lanczos step, still returns 7 at 2^±900, at the same step.
  - Tests: `test_minres.cpp`.
- **MINRES about 45% slower per iteration since #869** (issue 963; #968). #869 made MINRES form ‖v‖_{M⁻¹} = √(vᵀz) the overflow-safe way on every iteration: two norms, 2n divisions and a dot product. One dot product is enough except near the ends of the range.
  - **Found by:** the first wall-clock tracking run (#944). `minres+diag` was 1.43–1.55× slower under GCC and 1.85–1.93× under MSVC, on every machine and variant, with the same iteration count. A standalone timing with headers from three commits isolated it to #869.
  - **The fix:** `m_norm` takes the plain vᵀz when its real part is non-negative and |vᵀz| lies in [min/ε, max], and the scaled form otherwise. The #671 cases (2^±600, z = 2^1023·ones) are unchanged.
  - **Negative values still take the scaled form,** so the code-7 test (#949) gets finite norms. The plain norms can overflow where vᵀz does not (16 entries of v = 2⁻⁸ with M = diag(−2⁻¹⁰³¹)), and the infinite tolerance passed an indefinite M (#968 review).
  - **Measured:** 128² Poisson grid, `pc::diagonal`, an i7-12700K P-core, 233 iterations in all three. 30.3 ms on main before the fix, 21.7 ms after, 20.5 ms before #869.
  - **Gated from now on:** `krylov/minres+diag/f64` joins the instruction-count gate's kernels, which now number 15. The gate counted CG and BiCGSTAB, not MINRES, which is how the rise got through.
  - **Not addressed here:** MINRES broke down (code 2) at a preconditioner scaled by 2^900. That was fixed in #977 (above).
  - Tests: `test_minres.cpp`.
- **BiCG and BiCGSTAB with a preconditioner scaled beyond 2^±512** (issue 958; #967). The same exposure as CG's (issue 955): one product in the step scales as 1/s² while the rest scale as 1/s.
  - **What failed:** BiCG's p̃ᴴAp underflowed at 2^600, a false breakdown (code 3), and overflowed at 2^−600, so α = 0 and it ran to its limit. BiCGSTAB's ω denominator tᵀt gave code 4 at 2^600 and code 5 at 2^−600, after one iteration.
  - **The fix,** as in `cg`, when the product is not a normal number:
    - **`bicg`** redoes the step on p̂ = 2⁻ᵉp and p̃̂ = 2⁻ᶠp̃, each with its own exponent. x and r take 2⁻ᶠρ/d, and r̃ takes conj(2⁻ᵉρ/d).
    - **`bicgstab`** forms ω = 2⁻ᵉ(t̂ᵀs)/(t̂ᵀt̂).
    - **Unchanged:** a normal product takes the old path, bit for bit. A product still zero after rescaling is a true breakdown.
  - **The coefficient's quotient no longer leaves the range.** ρ/d can leave the range where 2ᵏρ/d does not: A = [2⁻²⁰⁰] with M⁻¹ = 2⁹⁰⁰ gave inf. `detail::scaled_quotient` divides the mantissas and applies one power of two. `cg` from #959 had the same quotient and uses it now too (#967 review).
  - **Shared helpers:** the exponent and the per-value scaling moved from `cg.hpp` into `itl/krylov/pow2_rescale.hpp`, which all three solvers use.
  - **The result:** at 2^±300, ±600 and ±900, BiCG (real and complex, nonsymmetric) and BiCGSTAB take the iterations of s = 1, to the same bits. In 12 of BiCG's 163 rescaled test steps the two exponents differ.
  - **Not changed:** QMR passes at every scale (#959's audit).
  - Tests: `test_bicg.cpp` and `test_bicgstab.cpp` ([958]), plus the 1×1 quotient cases in `test_cg.cpp`.
- **`mtl5_bench` builds under Visual Studio 2026** (#962). The native-fast and blas builds of `mtl5_bench.cpp` failed with C1128: the object file exceeded COFF's section limit. So on both Ryzen NUCs (MSVC 19.52) the platform benchmark ran only its native variant. CI's MSVC 19.44 is still under the limit. The target now builds with `/bigobj` under MSVC and clang-cl. Found by the first tracking run.
- **CG with a preconditioner scaled far from 1** (issue 955). For M scaled by s, ρ = rᵀM⁻¹r scales as 1/s, but pᵀAp scales as 1/s², so it left double's range beyond 2^±512.
  - **What failed:** at M = 4·2^600·I, pᵀAp underflowed to 0 and CG reported a false breakdown (code 2) after one iteration. At 4·2^-600·I it overflowed, α was 0, and CG ran to its limit (code 1).
  - **The fix:** when pᵀAp is not a normal number, `cg` redoes the step on p̂ = 2^-e p, where 2^e ≤ max|pᵢ|, and applies α p = (ρ/p̂ᵀAp̂)·2^-e·p̂. That is exact, since a power of two scales without rounding. The scaling is applied per value, through `pow2_scaling::scale`, so it stays exact when p has become subnormal (where 2^-e itself would overflow), and e is kept at 0 for a zero or infinite max|pᵢ|.
    - Where pᵀAp is normal nothing changes, bit for bit, and the normal step costs nothing extra.
    - A pᵀAp that is still 0 after rescaling is a true zero, as on an indefinite A (issue 866), and is still a breakdown.
  - **The result:** CG now converges in the same 17 iterations, to the same bits, from 2^±300 to 2^±900. Past about 2^±950, z = M⁻¹r itself reaches the subnormal range.
  - **Audited:** CGS, TFQMR, MINRES and GMRES pass at 2^±600. BiCG and BiCGSTAB failed there, and were fixed in #967 (above).
  - Tests: `test_cg.cpp` ([955]); #952's code-7 test now runs to 2^±600.
- **The UKF examples' conclusions now match their output** (issue 953). `ukf_comparison` and `bearing_only_ukf` concluded that Cholesky's square roots lose precision on an ill-conditioned P, and that LDLᵀ avoids them. Their own output showed the opposite.
  - **`ukf_comparison`.** Both filters complete every scenario, with final errors that agree to 2.2e-7. cond(P) never exceeds 6.8e3, because the process noise keeps P's eigenvalues up. On SPD matrices up to cond 1e15 both residuals stay at 1e-16.
    - The conclusion is now computed from the run. The "cond(P) > 1e8 → prefer LDLᵀ" rule is gone.
    - The indefinite test adds a shifted Hilbert matrix and a matrix of ones with a tiny diagonal. On the latter, unpivoted LDLᵀ's solve has a backward error of 1.8e-4. The test also adds a Bunch–Kaufman (`ldlt_bk`) column, which gets the inertia of every matrix right, with a backward error of 1e-16.
    - LDLᵀ's sigma points now refuse a D_k ≤ 0, as Cholesky does, instead of taking √|D_k|, which belongs to another covariance.
  - **`bearing_only_ukf`** ran one filter and tested its P with both factorizations, so its two columns could not differ. It now runs two filters, one per factorization, on one shared scenario, in float64 and float32. It also sweeps α = 1e-3 … 1.
    - The float32 trouble comes from the weights: W₀ = −986894 at α = 1e-3. The step-0 bias is already 2.2e-2 at cond(P) = 1, and the two float32 filters drift up to 1.9 apart.
    - At α = 1 the gap is 6.6e-5, and both filters end at the float64 error. In float64 the gap is 7.8e-8 at α = 1e-3 and 3.1e-13 at α = 1.
    - The program no longer says LDLᵀ "avoids sqrt": its sigma points take √D_k.
  - **Both programs** now wrap each sigma point's bearing relative to the central point's before the sums, so a set that straddles atan2's cut at ±π stays consistent.
  - **Notes and docs.** The stale "Future: Bunch–Kaufman (#46)" notes are gone. `docs/examples/ukf-cholesky-vs-ldlt.md` and both READMEs are rewritten around the measured results.
- **Phase 13 examples: a multigrid that scales, and preconditioners that fit their solvers** (issues 942 and 943).
  - **`multigrid_poisson`** promised a cost independent of problem size, but it hard-coded 3 levels with 100 forward Gauss–Seidel sweeps as the "effectively exact" coarse solve. At n = 1023 that stops converging. It also used a nonsymmetric V-cycle as CG's preconditioner.
    - The hierarchy now coarsens to 3 points, with a dense-LU coarse solve. A sweep from n = 63 to 4095 takes 5 V-cycles and 4 MG-PCG iterations at every size, while the original 3 levels need 76 V-cycles at n = 255 and fail from n = 1023.
    - It measures ‖B − Bᵀ‖ / ‖B‖ of the V-cycle preconditioner. Only symmetric Gauss–Seidel with the exact coarse solve gives 3.4e-16. Forward Gauss–Seidel with 100 sweeps gives 3.6e-3 and 8 PCG iterations, against 5.
    - It explains why f = 1 lets unpreconditioned CG finish in (n + 1) / 2 steps (f = 1 has no antisymmetric component), next to f = x, which takes n.
    - The level matrices come from `generators::laplacian_1d`.
  - **`krylov_comparison`** ran MINRES with `pc::diagonal` on a matrix with an indefinite diagonal, against MINRES's SPD-preconditioner contract. It never checked the return code, so the breakdown (code 2 after 149 iterations, 96% of the residual left) passed for slow convergence.
    - Every solve now prints its return code.
    - The MINRES section shows diag(A) breaking down and the SPD |diag(A)| converging.
    - The non-symmetric system is now a 2-D convection–diffusion with variable diffusion. Its diagonal is no longer constant, which had made Jacobi a no-op. Every solver runs with identity, Jacobi and ILU(0). CGS breaks down without ILU(0), as SciPy's CGS also diverges there.
    - MINRES is compared with CG and BiCGSTAB on the Helmholtz operator `laplacian_2d(30, 30) − 1.3 I`, which has 96 negative eigenvalues. CG's residual rises to 1.24‖b‖ on the way, while MINRES's never rises.

- **`gmres` with a preconditioner converges on the true residual** (issue 936, found by stillwater-sc/mtl5-python#150).
  - GMRES is left-preconditioned. It tested the preconditioned residual ‖M⁻¹(b − Ax)‖ against `rtol · ‖b‖`, so with a preconditioner it could return 0 short of the tolerance. On a non-symmetric 144-unknown system with 400 on the diagonal and the diagonal preconditioner, it stopped at a true relative residual of 3.5e-6 for `rtol = 1e-8`, and `relresid()` reported the preconditioned 8.7e-9.
  - Each cycle now opens and closes on the true residual b − Ax, as `cg` and `tfqmr` do, and the iteration object's residual is that norm. The closing test costs one product with A, which the next cycle reuses, so only a converged solve pays for it.
  - Within a cycle, the Arnoldi estimate is scaled by the cycle's opening ratio ‖b − Ax‖ / ‖M⁻¹(b − Ax)‖, so a cycle that follows a false convergence does not open below the tolerance and stall at one step per restart. Without a preconditioner the ratio is 1, and nothing changes.
  - A singular M that maps an unconverged residual to zero is now a breakdown (error 2). Before, the zero preconditioned norm passed the test, and gmres returned 0.
  - A breakdown on an A that is singular on the Krylov space (error 2) is reported only when the true residual has not converged. A consistent system can converge there, and the preconditioned estimate could say it had not.

- **Krylov solvers: complex systems, extreme scales, aliasing and non-finite input** (issue 924, from QA sweep #913).
  - **Complex systems:**
    - `bicg` and `qmr` now build their shadow sequence with A^H and the conjugate coefficients. They used A^T, and on a complex non-Hermitian system they stopped at `max_iter` with a residual near 2.
    - `tfqmr` now compiles for complex value types: `tau` and `theta` are magnitudes.
    - The MR part of `bicgstab_ell` now conjugates the right side of its dots. BiCGSTAB(1) took 47 iterations where BiCGSTAB takes 21 (n = 40).
    - The new `apply_adjoint` computes A^H x as conj(A^T conj(x)), so a matrix-free operator still provides only `trans(A)`.
  - **Scaling and aliasing** (`krylov/scaled_rhs.hpp`):
    - Every solver now works on its own copy of b. Before, `cg(A, x, x, M, iter)` returned x ≈ 6e12.
    - When ‖b‖ lies outside [2^-E, 2^E], cg, bicg, bicgstab, cgs, qmr, tfqmr, bicgstab_ell and gmres solve A (s x) = s b, with s an exact power of two. E is a quarter of the type's `max_exponent`.
    - In float, b = 1e-30 had made `dot(p, A p)` underflow, giving a false breakdown with x = 0, and b = 1e30 had made it overflow to NaN.
    - Inside the band nothing changes. Outside it, the result is the unscaled iteration's bit for bit, which a test checks at 2^-600 in double.
    - The scale is bounded so that x0 comes back exactly when the solver takes no step. The upper bound comes from overflow of x's largest part, the lower from the smallest nonzero part staying normal; a subnormal part allows only scaling up. Both take the real and imaginary parts separately, since a modulus can overflow where its parts don't. An empty range, or one that reverses the direction, leaves the system unscaled.
    - minres and idr_s, which already scale their own dots, take the copy only.
  - **Non-finite residuals:** `basic_iteration::finished` returns the new error code 6 (`non_finite`) for a NaN or Inf residual. Before, a NaN in b ran all `max_iter` iterations and returned error 1.
  - **gmres:**
    - A zero diagonal entry of the Hessenberg factor in a breakdown no longer writes NaN into x. Its column is dropped, and an unconverged cycle reports breakdown (2).
    - The basis and work vectors are allocated once per solve, not once per restart cycle and Arnoldi step.
  - **Other checks:**
    - `bicgstab_ell` throws `invalid_argument` for ell = 0.
    - `cg` and `bicg` report rho = 0 for an unconverged residual as a breakdown, where it had become a 0/0.
    - `minres` now records a zero M-norm residual: converged when r0 meets the tolerance, breakdown otherwise. It no longer returns stale iteration state.
  - **Tests:**
    - `test_krylov_robustness.cpp`: complex solves for every solver, float scaling, exact power-of-two scaling, aliasing, NaN and Inf input, singular gmres, empty systems, and `basic_iteration` directly.
    - The regression tier gains BiCG and a complex shifted convection-diffusion system.

- **Preconditioners, multigrid and power iteration: unchecked pivots, a cubic build, bad shapes** (issue 925, from QA sweep #913).
  - **`ic_0` and `ildl` reject a bad pivot at construction**, as the other incomplete factorizations have done since issue 867. Before, IC(0) on [[1,2],[2,1]] or [[0,1],[1,1]], and ILDL on [[0,1],[1,1]], built without complaint and `solve()` returned NaN.
    - `ic_0` throws for a zero or missing pivot, and, for a real type, a negative one: `std::runtime_error`, naming the row.
    - A complex `ic_0` models a complex symmetric A, which has no sign, so only a zero pivot is rejected there.
    - `ildl` throws for a zero or missing pivot. A negative one is fine, since ILDL is for indefinite matrices.
    - IC(0) in plain float on Hilbert(9) now throws where it gave NaN (`test_pc_accumulator.cpp`).
  - **`ic_0` and `ildl` build in O(n w^2), not O(n w^3)**, for bandwidth w. Each L(i,j) took its shared columns k < j by rescanning row j for every k of row i. One merge of the two sorted rows (`itl/detail/sorted_row_merge.hpp`) visits the same pairs in the same order, so the factors are bit-identical. From w = 16 to 128 at n = 2000, the build time grows 39x for ic_0 and 46x for ildl, where it grew 404x and 420x.
  - **`block_diagonal`:**
    - throws for a singular diagonal block, where it dropped `lu_factor`'s error and `solve()` gave inf;
    - throws for `block_size == 0` and for a non-square A;
    - allocates one pair of block vectors per solve, not per block.
  - **Shape checks in every build:** `ilu_0`, `ilut`, `ssor`, `ic_0`, `ildl` and `block_diagonal` reject a non-square A, and `multigrid` rejects a hierarchy whose transfer counts or dimensions do not match its levels. All throw `invalid_argument`. These checks were assert-only: a non-square A indexed `ilu_0`'s work arrays, which are sized by rows, by column.
  - **`ilut`:**
    - A row with no stored diagonal or upper entry, factored with `fill = 0`, keeps no strictly upper fill. `orig_u + fill - 1` wrapped to SIZE_MAX there, so every fill entry of U was kept.
    - The fill limits saturate, so `fill = SIZE_MAX` (no limit) keeps every entry. `orig + fill` wrapped to a small count and truncated the row.
  - **`multigrid::wcycle`** solves the coarsest level once per visit from the level above, not twice: the coarse solver is exact, and the second solve repeated it.
  - **`power_iteration`** with n = 0 returns value 0, not converged. Before, its value was never written.
  - **`owned_csr`** (the smoothers' copy of an `ell_matrix`) sizes its inserter's slots to the widest row, where rows wider than 5 overflowed into a `std::map`.
  - **Tests:** `test_pc_eigen_edges.cpp` (pivots, `block_diagonal` layouts, shapes, the ilut wrap, `power_iteration` at n = 0, arnoldi's smallest selectors and argument edges, W-cycle convergence with and without smoothing steps); `test_pc_sparse_cost.cpp` (the banded build cost).

- **Follow-ups on the commits of QA sweep #913's range** (issue 926): mostly tests, and three costs.
  - **Panel LU (#195):**
    - `supernodal_lu_numeric` no longer runs a pre-pass at column 0. That pre-pass could apply nothing, and it turned panels off for the next 16.
    - `panel_x` (16 n accumulators, 128 MB for double at n = 1e6) is allocated by the first pre-pass, not up front.
    - The new `supernodal_lu_factor::panel_updates` counts the supernode updates the pre-passes applied.
    - The panel test now runs matrices that take that path at every width, and checks that they do: before, dense_unsym is one supernode and the others closed few. New sections run panels with `threshold < 1`, a `long double` accumulator and pivot perturbation, each bit-identical to panel = 1.
  - **Level-scheduled solves:** `lu_numeric`, `supernodal_lu_factor` and `cholesky_numeric` check their diagonals once, in `set_factor` and `set_factor_values`. Their solves skip the per-solve O(n) pass (`diagonal_check::done_by_caller`). A zero diagonal is now rejected at install, and a rejected install leaves the factor unchanged. The free level-scheduled solves still check on every call by default.
  - **The int32 limit** of `sparse_lu_numeric` and `supernodal_lu_numeric` is checked first, so a test reaches it without an A of 2^31 rows.
  - **`supernodal_ldlt_solve_refined`** documents that it has no pivot perturbation to forward: `supernodal_ldlt_numeric` takes none.
  - **Tests:**
    - Sparse QR: a dense row, an arrow, 80 random least-squares solves checked by their normal equations, already-reduced columns (beta = 0) and sign flips (beta = 2), and an empty column.
    - The perturbed refined LU solve, checked against the exact x.
    - `reach()`'s cost on a node with many children.
    - `frobenius_norm<Accumulator>`'s column-major thread split and its row fallback for one column, each on more than one thread.
    - syrk and syr2k on the blocked path, at k = 0 and 1, with an asymmetric C and a `long double` accumulator.
    - symv strips with a strided x.
    - Eigenvector k against eigenvalue k in `eigen()`'s order.
    - `static_assert`s that `keep_scalar` (#776) is a no-op on the `sweep_fixed_rows` branch of 68d1835, which drops its calls.

## [5.25.0] - 2026-11-24

One feature since 5.24.1 (#920), so it is a minor release: a nested dissection ordering. MAJOR stays at 5.

### Added

- **Nested dissection ordering** (issue 919): `mtl::sparse::ordering::nested_dissection`, next to `amd`, `colamd` and `rcm`, with no external dependency.
  - **The algorithm** is George's automatic nested dissection on the pattern of A + Aᵀ. Each connected component is ordered separately, starting from a George–Liu pseudo-peripheral vertex. The separator is a level of the breadth-first level structure: the narrowest level whose larger side holds at most `balance` (0.7) of the remaining vertices, thinned to the vertices that touch the far side. The two halves are numbered first and the separator last.
  - **Small pieces:** below `cutoff` (64) vertices, a piece is ordered with AMD.
  - **No call-stack recursion:** it runs on an explicit work stack.
  - **Measured Cholesky nnz(L) relative to AMD:**
    - 2-D k×k grids: 1.13, 1.04, 0.92, 0.84 and 0.78 at k = 32, 64, 128, 256 and 512. AMD is as good or better on small 2-D grids.
    - 3-D k³ grids: 0.95 at k = 12, down to 0.64 at k = 32.
  - **Measured flops relative to AMD:** 0.54 at k = 512 in 2-D, and 0.36 at k = 32 in 3-D.
  - **Growth over 2-D grids from k = 128 to 512:** ND's flops grow like n^1.50, the optimal rate, against AMD's n^1.59. Its fill grows like n^1.12, against AMD's n^1.18.
  - **Separator quality:** on irregular graphs, level-structure separators are weaker than a multilevel (METIS-style) partitioner's, which remains a possible follow-up.
  - Tests: `test_nested_dissection.cpp`. Docs: `docs/algorithms/nested-dissection.md`.

## [5.24.1] - 2026-11-24

One fix since 5.24.0 (#917), so it is a patch release.

### Fixed

- **Threshold pivoting prefers the diagonal of the permuted column** (issue 916). `sparse_lu_numeric` and `supernodal_lu_numeric` factor `C = A(:, q)` with the rows in the original numbering, so the diagonal of column `k` is row `q[k]`. Both preferred row `k`, which under any non-natural ordering is an arbitrary row and almost never an acceptable pivot. As a result `threshold` barely changed fill. Both now prefer row `q[k]`, as CSparse's `cs_lu` and SuperLU do. `native_klu_factor` gets the fix through its per-block `sparse_lu_numeric`. On a 900-row weak-diagonal grid under AMD, `threshold = 0.01` gave 64,118 nonzeros in L+U before the fix; pre-permuting and using the natural ordering, which the fixed code now matches, gives 21,907. With full partial pivoting (`threshold = 1`, the default) nothing changes, except that ties with the column maximum now go to the diagonal. A zero diagonal never displaces a nonzero maximum, even when `threshold * max` underflows to zero. Tests: `test_sparse_lu.cpp`, `test_supernodal_lu.cpp`.

## [5.24.0] - 2026-11-18

134 commits since 5.23.0, most of them from seven QA sweeps (#740, #767, #816, #832, #848, #872, #893), each triaged into tracking issues and resolved.
- **Krylov solvers:** they judge convergence by the true residual (issue 873), and IDR(s) is the biorthogonal method with residual replacement and breakdown restarts (issue 874).
- **Benchmarking:** `mtl5_bench`, a platform benchmark covering every operation family, has capability cards from seven machines (#721, #737).
- **Native kernels:**
  - the generic row kernels interleave rows and sweep column-major matrices by columns (#749, #777, #884, #898);
  - the BLAS Level 2/3 operators have native-fast paths (#724, #744, #747, #236);
  - the native supernodal LU has panel updates (#195), at 1.9-2.4x SuperLU's time.

It is a minor release because it adds features and has four breaking changes. MAJOR stays at 5.
- **#842:** `Scalar` requires `std::numeric_limits` on the magnitude type.
- **#707:** `trans` and the view factories reject a temporary at compile time.
- **#773:** BLAS Level 1 takes MTL5's SIMD loops in a BLAS build too.
- **#895:** `eigen()` takes its eigenvalues from its own Schur run.

#910 also changes behaviour without being breaking in type: the non-unit triangular solves throw on a missing, misplaced or zero diagonal, and sparse QR passes tall matrices to their ordering.

### Added

- **Zero-pivot perturbation through the mixed-precision supernodal LU solve** (#185). `supernodal_lu_solve_refined<FactorValue>(A, x, b, ordering, opt, pivot_perturb)` takes the opt-in `pivot_perturb` that `supernodal_lu_numeric` gained in #198, and `refine_result::num_perturbed` reports how many pivots it replaced. This is the path where a pivot cancels to zero: a matrix nonsingular in the residual precision can have an exact zero pivot in its low-precision factor ([[1, 1], [1, 1 + 1e-9]] in float). With perturbation off (the default) the refined solve throws as before; on, it completes. A pivot cancelled exactly to zero in precision u means a condition number of order 1/u or more, so full accuracy is not promised then. `rel_residual` says what the refinement reached. `iterative_refine` also no longer takes a NaN residual for 0: `std::max(m, NaN)` keeps m, so a correction that overflowed (likelier through a perturbed factor) became the best iterate and was reported converged with `rel_residual` 0; a non-finite residual now counts as infinite. Tests: `test_supernodal_lu.cpp`, `test_sparse_factorization_edges.cpp`.

- **Zero-copy overlay examples** (#834). `examples/zero_copy/` shows MTL5 vectors and matrices laid over buffers the application owns, so MTL5 algorithms run on the buffer in place. The walkthrough is `docs/examples/zero-copy-overlay.md`.
  - **`ode_rhs_callback.cpp`:** a C-style RK4 integrator calls `rhs(t, const double* y, double* dydt, ...)`. The callback computes `dydt = L y` with `vec::const_view` and `mult` into the integrator's buffer, checks the heat-equation solution, and times copy-in/copy-out against it: 3.2× slower on an i7-12700K at n = 2·10⁶.
  - **`shared_frame_pipeline.cpp`:** a producer and a processing thread share double-buffered frames, corrected in place through a `dense2D` over each frame and `ndarray` slices over its tiles.
  - **`zero_copy_rules.cpp`:** the contract, one checked demonstration per rule.
  - CTest runs all three. Each exits non-zero if a buffer is copied or a check fails.

- **Read-only vector and matrix views over a caller's const buffer** (`tag::read_only`). `vec::const_view(n, ptr)` and `mat::const_view(rows, cols, ptr)` take a `const Value*` and return a `dense_vector` or `dense2D` that reads the buffer in place, so a callback such as an ODE integrator's `rhs(t, const double* y, double* dydt)` needs no `const_cast` and no copy (#834).
  - **Writing through a view does not compile:** element writes, `data()`, `begin()`, assignment, compound assignment, `change_dim`, `swap` and `vec::fill` are all constrained away.
  - **It works with the existing operations:** a view is still a `dense_vector<V, P>` or `dense2D<V, P>`, so norms, `dot`, `A * x` (dense and `compressed2D`), `mult`, the expression templates and the Krylov solvers accept it, as the new tests show.
  - **Aliases and overloads:** `vec::const_vector_view<V, Orientation>` and `mat::const_matrix_view<V, Orientation>` name the types. `const_view(v)` gives a read-only view of an existing vector or matrix; the rvalue overload is deleted, since a view of a temporary would dangle.
  - **Copy semantics:** copying a view gives another view of the same buffer. `dense_vector<double> y(view)` and `dense2D<double> M(view)` make owning copies; that conversion is `explicit` (#855), so a view passed to a by-value parameter no longer deep-copies silently.
  - Tests: `tests/unit/vec/test_const_view.cpp` and `tests/unit/mat/test_const_view.cpp`.

- **Run-time selection of the interleave width** (#778). With `MTL5_INTERLEAVE_RUNTIME` (CMake option, off by default), the generic `gemv`, `trmv` and forward substitution compile at W = 2, 4, 6, 8 and 12 for float and double, and on first use take the width a table of the #780 sweeps lists for the compiler and the core (`include/mtl/interface/interleave_runtime.hpp`). The core is read from x86 `cpuid` or the Arm part number in `/proc/cpuinfo`.
  - **Fallbacks:** a CPU or compiler the table doesn't list, an x86-64 build with AVX, and any `MTL5_INTERLEAVE_ROWS*` override or `interleave_rows` specialization keep the compile-time width.
  - **Results are bit-identical** whichever width runs. `op_test_interleave_runtime` forces each width with `force_interleave_rows` and compares it with the one-row loop.
  - **Measured with the table in place**, worst kernel against its fastest width (fixed default in brackets): i7-12700K 1.007 under GCC (1.044) and 1.007 under Clang (1.094); Jetson Orin 1.000 (1.128); Ventuno Q 1.000 under both compilers (1.000). The Xeon's and the Ryzens' entries come from their 2026-11-11 sweeps and are still to be measured.
  - **Costs:** a file calling all three kernels for both types compiles 0.5–0.9 s slower, and the dispatch adds under 1% per call at n = 64, except 1–3.4% on the Ventuno under GCC (`bench_interleave_dispatch`). `bench_interleave_rows` now prints the run-time choice and its distance from the fastest. See `docs/benchmarks/interleave-width.md`.

- **Two Ventuno Q sessions with native-fast on the cores' own features** (#806). `benchmarks/data/arduino-ventuno-q/mtl5_bench/20261113T170450Z` and `20261113T174232Z`, at `bf315e4` (after #819), every check passed, 780 of 824 entries within ±5% between them; the card moves to the pair.
  - **The quad integer gemm:** `gemm_quad` i8>i32 at 512³ takes 3.68 ms on one core, 6.4× the baseline-Armv8 build and 4.5× faster than the plain i8 gemm, where it was 30% slower. The u8i8 pairing, still emulated without I8MM, gains 3.8×; the 8-bit dots 2.8–3.4×.
  - **native-fast's Gauss–Seidel smoother** took 1.9× the generic build's time on baseline Armv8.0-a and now matches it.
  - Nothing else moves beyond the run-to-run spread: GEMM and the factorizations are unchanged.
  - **Pages corrected:** the Ventuno and Jetson pages had the two boards' build ISAs the wrong way round. The Jetson's 3.9× quad gemm is the native `SDOT` path; the Ventuno's builds before #819 were baseline Armv8.0-a.

- **Platform sessions on the Jetson Orin and the Ventuno Q after #811, with CHOLMOD on ARM** (#805, #810). Two cold-boot sessions per board at `967d20a`, every check passed: `benchmarks/data/jetson-orin/mtl5_bench/20261113T131507Z` and `20261113T140622Z`, `benchmarks/data/arduino-ventuno-q/mtl5_bench/20261113T131507Z` and `20261113T135246Z`. Both cards move to the new pairs; the analysis pages keep their 2026-11-11 figures and add a section for these sessions.
  - **The Ventuno's threaded LU (#805):** `factor/lu` f64 512×512 in native-fast takes 24.7 ms on one thread and 17.2 ms on four, 1.4× faster; on 2026-11-11 four threads took 109 ms. LQ, Hessenberg, the inverse and the mixed-precision refinement, all slower on four threads then, are now 1.16–1.75× faster; QR's gain grows from 1.26× to 1.70×.
  - **The Ventuno's first OpenBLAS column:** `gemm` at 89% of the FMA peak on one core, native-fast at 64% of it.
  - **CHOLMOD on ARM (#810):** on the 3D grid MTL5's supernodal LDLᵀ takes 3.6× CHOLMOD's time on the Jetson and 4.8× on the Ventuno (6.1× on the i7), and on the 2D grid it matches CHOLMOD. `docs/benchmarks/direct-solver-references.md` has an AArch64 section.
  - **The Jetson's CHOLMOD is 3.7–5.7× slower on six threads than on one.** A diagnostic run traces it to OpenBLAS 0.3.20's threading on that board; MTL5's thread pool and #811's spin make no difference.
  - Both boards confirm #804's fix in a session: native-fast column-major `gemv` takes 12.9 ms (Jetson) and 7.73 ms (Ventuno) on one core, against 50.1 and 49.2 ms on 2026-11-11.

- **The sparse direct solvers against CHOLMOD and PARDISO: an i7-12700K session pair and an analysis page** (#810). `docs/benchmarks/direct-solver-references.md` reads the direct-solver entries of two pinned sessions, `benchmarks/data/i7-12700k/mtl5_bench/20261113T055208Z` and `20261113T060838Z` (at `8867b44`, every check passed, 1-thread direct entries within ±2% of each other but two).
  - **The 2D grid caps everyone:** even PARDISO reaches only 7.5–8.8% of peak in the factorization, so the old 0.02–1.7% was partly the problem.
  - **The 3D grid (20³) does not:** CHOLMOD and PARDISO reach 35–41% of peak. MTL5's supernodal LDLᵀ takes 7.2× PARDISO's time, its supernodal LU 35× (slower than its plain LU), and the up-looking `sparse_cholesky` 768×.
  - **Analysis is close:** MTL5's COLAMD-based LU analysis is about 2× faster than PARDISO's. In 3D, the solves are 2.8× (Cholesky) and 7.1× (LU) behind.
  - **Threads:** PARDISO's 3D factorization is 4.1× faster on 8 cores; MTL5's direct solvers gain at most 8%.
  - A direct-only roofline (`roofline-direct.svg`), the card now on the new pair, and the i7 page's #804 note updated: in these sessions native-fast column-major `gemv` takes 3.45 ms, against 4.70 ms generic and 3.61 ms OpenBLAS.

- **`mtl5_bench`: the direct solvers one phase at a time, on a 3D grid too, with CHOLMOD and MKL PARDISO beside them** (#810). The `direct` entries ran at 0.02–1.7% of the roofline, and nothing measured on the same problem said how much of that was MTL5.
  - **Phase entries** (`benchmarks/platform/entries_direct.hpp`): `sparse_cholesky`, `supernodal_ldlt`, `sparse_lu` and `supernodal_lu` each get `.analyze` (ordering and symbolic), `.factor` and `.solve`. The earlier phases run untimed, and every check is the backward error of a full solve.
  - **A 3D grid,** area `direct3d`: the 7-point Laplacian and convection-diffusion at 10³, 20³ and 24³ for the three classes. A 2D grid leaves only small supernodes; this one doesn't. The one-shot entries are unchanged, so earlier cards stay comparable.
  - **References,** with `-DMTL5_BENCH_REFERENCES=ON`, which `platform.sh`'s and `platform.ps1`'s `blas` variant now sets:
    - `ref_cholmod`: CHOLMOD, supernodal L Lᵀ, AMD.
    - `ref_pardiso_spd` and `ref_pardiso_lu`: MKL PARDISO, `mtype` 2 and 11, minimum degree.

    Each has a one-shot entry and phase entries on both grids, and takes the run's thread count.
  - **No MKL link.** `mtl5_bench` loads `libmkl_rt` with `dlopen(RTLD_LOCAL)`, so MKL's BLAS symbols cannot displace the BLAS the build chose for every other entry. CHOLMOD is visible to `mtl5_bench` only.
  - **Skipped entries:** where a library is missing, its entries are listed as skipped with the reason, on the card ("Skipped in this build"), in the JSON (`"skipped"`) and on the console. The registry gains `skip()`.
  - **First numbers,** i7-12700K, one thread, 20³ factorization: `sparse_cholesky` 7.35 s and `supernodal_ldlt` 66.6 ms, against 11.5 ms for CHOLMOD and 9.6 ms for PARDISO; `sparse_lu` 538 ms and `supernodal_lu` 625 ms, against 19.0 ms for PARDISO's LU.
  - **Fix: the direct solvers' check passed an all-NaN solution.** `backward_error` took its maxima with `std::max`, which drops a NaN, so the residual and |x| both stayed 0 and the error was 0. A nonfinite x now fails the check.
  - **CI:** the `vendors` benchmarks build compiles the reference entries.
  - **`plot_roofline.py`:** `direct3d` gets its own colour, appended so every earlier area keeps its colour; reference entries are diamonds; `--areas` keeps only the named areas.

- **`benchmarks/publish_platform.cmake` publishes an `mtl5_bench` platform session** (#758, #737). Copying a `platform.sh`/`platform.ps1` results directory into the repository by hand left the raw JSON behind and produced card pages the docs site didn't know about.
  - **Running it:** `cmake -DRESULTS=<results dir> -DMACHINE=<systems.md name> -P benchmarks/publish_platform.cmake`. It needs only CMake, so it runs on the machine that made the session, Windows included.
  - **What it checks first:**
    - every run's JSON (`mtl5-bench/1`), sidecar and card are present;
    - all runs are one commit and one class;
    - no check failed, and no run was built from a dirty tree. Either can be overridden, and the page then says so.
  - **What it writes:**
    - It copies the session to `benchmarks/data/<machine>/mtl5_bench/<UTC session>/`. That directory is append-only: republishing identical files is a no-op, and different files under an existing session are refused. These files are what stillwater-sc/mtl5-python#121 ingests.
    - It writes the card page `docs/benchmarks/<machine>-mtl5-bench.md`: a provenance table, then the session's cards. The page shows the latest session.
    - It registers the page in the site's `FILE_MAP`.
    - It links the page from `docs/benchmarks/systems.md`: the machine's "mtl5_bench card" cell becomes `[Card](<machine>-mtl5-bench.md)`, marked `(preliminary)` when the page is. Before, it only warned, and the cell had to be edited by hand.
      Its first version failed on every publish under CMake 3.x, the versions on the Linux and Windows runners, which broke the platform smoke job there: a trailing-blank regex, `[ \t]*$`, matched an empty string, which CMake before 4.x rejects. It now strips with `[ \t]+$`, and runs under CMake 3.22, the script's declared minimum.
  - **CI:** the platform smoke job now publishes its session into the runner's checkout on all four OSes, then checks the files, the page, the sidecars, and that a second publish is a no-op.
    It takes the session it checks from the results directory's name (#763), because once a real i7-12700K session was committed, listing the data directory returned two.
  - **Docs:** `benchmarks/README.md` has a "Publishing a session" section.

- **Benchmark data: the first four `mtl5_bench` sessions are in the repository** (#760, #762, #764, #765, #737). Each was published with `publish_platform.cmake` and is marked preliminary: unpinned cores, no clock policy, one session. All four are class `medium`.
  - **Ryzen 7 2700X:** `benchmarks/data/ryzen-7-2700x/mtl5_bench/20261108T223729Z/`, built at `e096dbbc6788`.
  - **Ryzen 9 8945HS:** `benchmarks/data/ryzen-9-8945hs/mtl5_bench/20261108T231039Z/`, built at `685e2711d5ff`.
  - **i7-12700K:** `benchmarks/data/i7-12700k/mtl5_bench/20261109T025123Z/`, built at `e7497e6e4c47`. Its threaded runs used 20 threads, E-cores included, though the Systems table lists 8 P-cores for this machine.
  - **Xeon E5-2420 v2:** `benchmarks/data/xeon-e5-2420v2/mtl5_bench/20261109T035023Z/`, built at `73d11400a0e3`.
  - Each card page (`docs/benchmarks/<machine>-mtl5-bench.md`) now links its raw data, and each machine's Systems-table row links its card.
- **Each per-machine analysis has a roofline plot of its platform session** (#799). `benchmarks/plot_roofline.py <session dir> --out <image>` places every entry at its arithmetic intensity and measured GFLOP/s, against each run's own bandwidth slope and f64 and f32 FMA ceilings, with the points coloured by area.
  - **The grid:** one row per thread count (1 thread, then all threads) and one column per build, all on the same axes. The generic `native` build is the baseline a straightforward implementation gives, `native-fast` the best MTL5 does, and the `blas` build, with OpenBLAS and its LAPACK behind the dense kernels, the target. `--variants` picks the columns, and a variant the session didn't run is left out and named in the title (the Ventuno Q has no OpenBLAS).
  - **What it leaves out:** integer entries, because the model has no integer ceiling, and the 28 entries that record no flops or bytes (Krylov solvers, preconditioners, orderings, sparse eigensolvers). That leaves 74 of the 111 entries in each panel.
  - **What the plots show:**
    - The memory-bound entries sit on the slope in every column.
    - Level 3 is where the builds separate. On one core, GEMM goes from 17% of peak to 90% to 92% on the i7-12700K, and from 33% to 60% to 94% on the Jetson Orin.
    - The factorizations and eigensolvers rise only in the OpenBLAS column, where LAPACK takes them.
    - The elementwise transcendentals sit far under the slope, because the model counts one flop per element.
  - **Pages:** the Jetson Orin, Ventuno Q, i7-12700K and Ryzen 9 8945HS analyses, under a new Roofline section, with the command under Reproducing.

- **CI checks that `mtl5_bench` covers all of MTL5, and matrix results are checked on every entry** (#721, milestone M7).
  - **Coverage manifest:** `benchmarks/platform/coverage.txt` maps each of the 150 public headers in the operation, solver, preconditioner, factorization, ordering and eigensolver directories to one of four things: the entry that measures it, the entry it runs inside, an entry of the same kernel class, or a written exemption. 23 headers are exempt, all of them queries, predicates, I/O, umbrella includes or plumbing.
  - **`benchmarks/check_coverage.sh`** fails in the benchmarks CI lane on any of these:
    - a header with no line;
    - a line for a header that is gone;
    - an entry name that `mtl5_bench --list` doesn't have;
    - an exemption with no reason.
  - **DotK:** a new entry, `blas1/dot_k3`, brings the catalogue to 107. It runs `dot_k<3>` on an integer dot product built to cancel, so the exact answer is an int64 sum, and checks it against the Ogita–Rump–Oishi bound. A plain dot misses that bound by a factor of about 10⁷.
  - **Freivalds' check for matrix results:** level-3 BLAS (gemm, gemmt, symm, syrk, syr2k, trmm, trsm, kron), `inv`, Schur, SVD, `expm`, `sylvester` and the f32→f64 GEMM keep their 64-sample check and add Freivalds' check. It compares C·x with the product applied factor by factor, such as A·(B·x), for two probe vectors, so it covers every entry in O(n²). For residuals (A·X − I, Q·T·Qᵀ − A, ...) it checks the normwise bound in the matching norm. Both checks must pass.
    - **What the samples missed:** in mutation tests, the 64 samples missed a single wrong GEMM entry, one wrong entry in GEMMT's mirrored triangle, a partial SYRK row and one Kronecker entry. Freivalds caught all four, and every other mutation tried.
    - **Platforms:** the tolerances hold with `long double` the same as `double` (tested with `g++ -mlong-double-64`), as on MSVC and Apple ARM64.
- **`mtl5_bench` covers mixed precision, integer kernels and thread scaling** (#721, milestone M6). There are 12 new entries, bringing the catalogue to 106:
  - **Mixed precision:** f32→f64 dot and GEMM, checked at the f64 bound so that a kernel accumulating in f32 fails; and the block-scaled int8 dot (Q8_0), with each block checked on its own.
  - **Integer:** dot and GEMM at i32, i16→i32, i8→i32 and u8×i8→i32, plus `mult_quad`. These are exact, with GEMM checked by Freivalds' C·x = A·(B·x) in int64. They report GOP/s and no %roof.

  **Thread scaling:** `mtl5_bench --baseline FILE` reports each entry's speedup and parallel efficiency against a run at fewer threads, and refuses a baseline from another size class. The card adds a scaling column and a per-area median efficiency. `platform.sh` and `platform.ps1` pass each variant's 1-thread JSON as the baseline for its other runs.

  The mutation runs found two blind spots, both fixed:
  - **Integer GEMM checks sampled 64 entries.** Corrupting every third diagonal entry passed. They now use Freivalds, which sees every entry.
  - **The block-scaled total is bound by f32 summation.** It now also checks every block against `γ_32`.

  All 106 pass at every class with GCC 15, and at `small` with Clang 18, with a 64-bit `long double`, and on aarch64 under QEMU.

  Findings, not addressed here (i7-12700K):
  - **Plain `mult(A, B, C)` with f32 A and B and an f64 C is only f32-product accurate** (about 1e-8), because C++ promotion rounds each product in f32. `mult<double>` is accurate to 1e-16, and the entry uses it.
  - **`mult<double>` on f32 operands runs at 4.3 GFLOP/s,** against about 20 for f64 GEMM. It doesn't reach the blocked kernel.
  - **The 4-thread median parallel efficiency of the BLAS level-3 entries is 25%,** because most of them run serially. The cause is the same as #724.

- **`mtl5_bench` covers Krylov solvers, preconditioners, smoothers, multigrid and the sparse eigensolvers** (#721, milestone M5). There are 28 new entries, bringing the catalogue to 94, and each has a check that a wrong result can't pass:
  - **Krylov solvers (`cg`, `minres`, `bicg`, `bicgstab`, `bicgstab_ell`, `cgs`, `gmres`, `qmr`, `tfqmr`, and `idr_s` at s = 1, 2, 4 and 8):** the solver reports convergence, and the *true* residual is ≤ 1e-6.
  - **Preconditioner setups (`diagonal`, `ilu_0`, `ilut`, `ic_0`, `ildl`, `ssor`, `block_diagonal`):** each must cut the Krylov iteration count to at most ¾, and the diagonal one must also match b_i/a_ii exactly.
  - **Smoothers (`jacobi`, `gauss_seidel`, `sor`):** each sweep satisfies its defining splitting row by row, within `γ_k`.
  - **Multigrid:** a 2D Poisson V(1,1) hierarchy with tensor-product transfers and Galerkin coarse operators must reach 1e-6 in 10 cycles.
  - **Shift-invert:** convergence, and the *analytic* smallest eigenvalues to 1e-10. The generated Laplacian and convection–diffusion matrices have closed-form spectra.
  - **Lanczos, Arnoldi and power iteration:** a Bauer–Fike enclosure of every returned pair, plus rigorous upper bounds (Cauchy interlacing, and the numerical range for Arnoldi) and an accuracy floor.

  The mutation runs found three checks too weak (a near-correct diagonal preconditioner, and eigenvalues shifted together with their error bars), and those checks were strengthened. All checks then fail on corrupted results. All 94 pass at every class with GCC 15, and at `small` with Clang 18, with a 64-bit `long double` (as on MSVC and Apple ARM64) and on aarch64 under QEMU. Run time on an i7-12700K with one thread: about 11 s / 70 s / 7.5 min.

  The run found these problems, which aren't addressed here:
  - **TFQMR fails on unsymmetric systems.** On convection–diffusion it stalls at a 6–9% residual after thousands of iterations with any preconditioner, where BiCGSTAB converges in 13–52. Its unit tests use only symmetric matrices (the "non-symmetric" 3×3 case is symmetric). On the SPD Poisson matrix it converges, but needs 10× BiCGSTAB's iterations; the entry runs there.
  - **The `pc::ic_0` and `pc::ildl` applies are quadratic in n:** 131 ms and 57 ms per apply at n = 16384, against 0.14 ms for `ilu_0`. CG is therefore paired with ILU(0), the same incomplete factor on an SPD matrix, and the `ic_0`/`ildl` setup entries are capped at a 64² grid.
  - **The `pc::ilu_0` and `pc::ilut` setups are quadratic in n:** 0.4 ms, 82 ms and 1.3 s at n = 1024, 16384 and 65536.

- **`mtl5_bench` covers sparse kernels, sparse direct solvers and orderings** (#721, milestone M4). There are 16 new entries, bringing the catalogue to 66. Every input is generated (2D Poisson, unsymmetric convection–diffusion, scrambled copies, a planted block-triangular matrix), so nothing is downloaded. Each check is one a wrong result can't pass:
  - **SpMV, transposed SpMV on an unsymmetric matrix, CRS×dense:** per-row error against `γ_k·|A||x|`.
  - **SpGEMM:** C·x against A·(A·x).
  - **Level-scheduled lower solve:** the componentwise backward error of each row.
  - **Direct solvers (`sparse_cholesky`, `sparse_ldlt`, `supernodal_ldlt`, `sparse_lu`, `supernodal_lu`, `native_klu`, `sparse_qr`):** the backward error of the solve.
  - **AMD and COLAMD:** a valid permutation, with at most half the Cholesky fill of the scrambled natural order (of A, and of AᵀA).
  - **RCM:** a bandwidth within 4× of the grid side.
  - **Block-triangular form:** valid permutations, a zero-free diagonal, no entry below its block, and at least the planted number of blocks.

  Every check was confirmed to fail when its result is corrupted. That process caught an `amd` check that measured a fresh AMD call instead of the permutation under test. Timing-only entries now show `n/a` instead of 0%. All 66 pass at every class with GCC 15, and at `small` with Clang 18 and on aarch64 (NEON) under QEMU. Run time on an i7-12700K with one thread: `small` about 10 s, `medium` about 55 s, `large` about 5.5 minutes.

  These findings aren't addressed here (medium class, generic build, 96² grid):
  - **`sparse_qr`:** 4.1 s per solve, more than 50× any other solver on the same matrix (`native_klu` 17 ms, `supernodal_ldlt` 9 ms). The entry runs QR on half the grid side until this is fixed.
  - **`sparse_cholesky`:** 73 ms, slower than `sparse_ldlt` (27 ms) and 8× slower than `supernodal_ldlt`. At the large grid the gap is 17× (900 ms against 52 ms).
  - **`supernodal_lu`:** 56 ms, slower than the non-supernodal `sparse_lu` (41 ms).

- **`mtl5_bench` covers dense factorizations, eigensolvers, SVD, matrix functions and element-wise kernels** (#721, milestone M3). There are 25 new entries, bringing the catalogue to 50, and each has a check that a wrong result can't pass:
  - **Factorizations (`lu`, `cholesky`, `ldlt`, `ldlt_bk`, `qr`):** the backward error of a solve.
  - **`lq`:** L·Lᵀ against A·Aᵀ.
  - **`hessenberg`:** its structure, plus the trace and Frobenius invariants.
  - **`inv`:** A·X = I.
  - **`lu_iterative_refine`:** the f64 backward error it reaches.
  - **Eigenvalues (symmetric and general):** traces of the powers of A.
  - **Eigenvectors:** A·v = λ·v and Vᵀ·V = I.
  - **`schur`:** Q·T·Qᵀ = A, orthogonality, and quasi-triangular structure.
  - **`svd`:** U·S·Vᵀ = A, orthogonality, and the ordering of S.
  - **`expm`:** expm(A)·expm(−A) = I.
  - **`sylvester`:** its residual.
  - **Householder:** H·x = β·e₁.
  - **Element-wise functions:** `std::` per element.

  Every factorization and eigen check was confirmed to fail when its result is corrupted. All 50 pass at every class (`small`, `medium`, `large`) with GCC 15, and at `small` with Clang 18 and on aarch64 (NEON and SVE_256) under QEMU. Run time on an i7-12700K with one thread: `small` about 9 s, `medium` about 45 s, `large` about 4 minutes. Rates use the conventional LAPACK operation counts. The shared check helpers moved to `benchmarks/platform/common.hpp`.

  The first run found these gaps, which aren't addressed here (medium class, generic build):
  - **`qr_factor` is 10× slower than `lq_factor` for the same work:** 217 ms against 22 ms at n = 512.
  - **Bunch–Kaufman `ldlt_bk` is 7× slower than `ldlt`.**
  - **`eigenvalue()` defaults to a deflation tolerance of 1e-10.** It therefore stops short of full accuracy, while `schur()` runs the same iteration at machine epsilon. The benchmark calls `eigenvalue` with `tol = eps`.

- **`benchmarks/platform.sh` and `platform.ps1`: characterize a machine with one command** (#721, milestone M2). After a `git clone`, `benchmarks/platform.sh` does the whole job:
  - **gates the session** with `preflight`, before the builds and again after them;
  - **builds `mtl5_bench`** for the `native`, `native-fast` and (if a system BLAS is found) `blas` variants, all before any measurement;
  - **runs each variant** at 1 thread and at all CPUs, with every vendor library's thread pool pinned to the same count;
  - **writes per-run JSON**, with `.sysinfo` sidecars that carry the machine state, plus markdown capability cards and a `summary.md`.

  `native-fast` doesn't use `-march=native` on SVE hardware, because of #720, or on macOS. A new CI job runs the script at `--class small` on Linux x64, Linux ARM64, macOS and Windows.

  `mtl5_bench` gains `--card FILE` and `--machine NAME`.
  - **The FMA ceiling is now the machine's, not the build's.** M1 measured it over `simd::batch`, which is scalar in a build without Highway, so the `native` and `blas` variants reported GEMM at 2,300% and 39,000% of "peak". A hardware probe now picks the widest ISA the CPU and OS support at run time (AVX-512F, AVX2+FMA or SSE2, checking CPUID and XCR0; NEON on AArch64), and the roofline uses the higher of the two peaks.
  - **`mtl5_bench` is now built in CI.** The `benchmarks` job's target list didn't include it, although the M1 PR said it did.

- **`mtl5_bench`, the platform benchmark: milestone M1** (#721). One binary that characterizes a machine the same way every time.
  - **Probes first:** it measures the FMA peak (f64 and f32) with the build's own SIMD target. It measures memory bandwidth with three-stream read, update (`a += s*b`) and STREAM triad, and takes the best as the ceiling.
  - **Then the registry:** it runs every registered operation at a fixed size for `--class small|medium|large`. Each result is checked against a long-double reference using the `gamma_k` error bound, so a fast wrong answer is a failure. Each rate is reported as a percentage of the roofline for its arithmetic intensity, and a bandwidth-bound result that fits in the last-level cache is flagged.
  - **Output:** a console table, plus `--json FILE` with a `FILE.sysinfo` provenance sidecar. `benchmarks/check_sidecars.sh` now also requires sidecars for committed JSON results.
  - **Coverage so far:** 25 entries across BLAS levels 1–3 (`dot`, `axpy`, `scale`, the norms, `sum`, `gemv`, `symv`, `trmv`, `trsv`, `ger`, `gemm`, `gemmt`, `symm`, `syrk`, `syr2k`, `trmm`, `trsm`, `kron`), in f64 and, for the key kernels, f32.
  - **Run time on an i7-12700K with one thread:** `small` about 5 s, `medium` about 20 s, `large` about 85 s.
  - **First findings:** in the generic build, `symm`, `trmm` and `trsm` reach 1–2% of the roofline at n = 512, against 25% for `gemm`. `symv` reaches 5% against 46% for `gemv`.
  - The remaining areas follow in later milestones of #721.

- **Fixed-length SVE support in `simd::batch`** (#717). `batch` previously compiled for no SVE target at all, because Highway's SVE vectors are sizeless ACLE types (`svfloat32_t`, ...) and a sizeless type cannot be a class member. On the fixed-length targets (`-msve-vector-bits=N`, Highway's `SVE2_128` and `SVE_256`), `batch` now stores the register as a fixed-length ACLE type (`arm_sve_vector_bits(N)`). NEON and x86 builds are unchanged. A build with `-mcpu=neoverse-n2 -msve-vector-bits=128` gets real SVE2 code with `batch<float>::size == 4`. Such a binary is correct only on a machine whose SVE vector length is 128 bits. The scalable targets (no `-msve-vector-bits`) are still demoted to the scalar `batch` (#427).


### Fixed

- **Sparse direct solvers: shift-invert's pivot floor, triangular-solve bounds and diagonals, QR's ordering and cost** (issue 907, from QA sweep #893).
  - **Shift-invert:** `shift_invert_operator` passed `sqrt(eps) * max|A - sigma I|` as the pivot perturbation, and `sparse_lu_numeric` multiplies it by the column norm again. The floor grew as the magnitude squared and replaced real pivots: the eigenvalue s of `s * tridiag(-1, 2, -1)` came out 1.00106e6 at s = 1e6, and complex at 1e10, both reported converged. It now passes `sqrt(eps)`.
  - **Out-of-bounds read:** `dense_upper_solve` formed its diagonal position as `col_ptr[col+1] - 1` before testing for an empty column. That wrapped, and it read `row_ind[SIZE_MAX]`. `qr_numeric::solve` had the same pattern.
  - **Behaviour change, triangular solves:** an empty column, a misplaced diagonal or a zero diagonal now throws in the non-unit serial triangular solves (`dense_lower_solve`, `dense_upper_solve` and `dense_lower_transpose_solve` over every column, `sparse_lower_solve` over the columns in its reach): `std::invalid_argument`, or `std::runtime_error` for a zero. Before, there was only an assert, and an empty column was skipped as if its diagonal were 1. The unit-diagonal solves still take the diagonal as 1 and need none stored. The level-scheduled solves reject the same structures when the schedule is built, and a zero diagonal on each solve, before any worker starts.
  - **Behaviour change, QR ordering:** `sparse_qr_symbolic` gave a tall A (m > n) the identity ordering without a word. Square and tall matrices now both go to the ordering: COLAMD orders a tall one, and AMD or RCM, which need a square matrix, throw. Wide matrices (m < n) are still rejected before the ordering is called. `sparse_qr_numeric` and `sparse_qr_solve` now require `OrderedField`.
  - **`sparse_lu_numeric`** rejects n above `INT32_MAX`, as `supernodal_lu_numeric` does: it stores int32 indices.
- **IDR(s) redraws and `frobenius_norm`'s walk** (issue 909, from QA sweep #893).
  - **IDR(s):** the three redraws of the shadow space were meant for consecutive first-step breakdowns. The count reset only on a breakdown at a later step, so breakdowns separated by successful steps added up, and the fourth failed with code 2. The count now resets after every successful step, and each draw takes its own seed.
  - **`frobenius_norm<Accumulator>`** walked a column-major matrix by rows. It now goes by columns, except where the matrix has fewer columns than the pool has threads, and an empty matrix submits no work.
  - **The dense copy of an expression operand stays** (decision (a)). `mult(S + S, B, C)` with a large `compressed2D` S densifies the operand, because the copy is what lets `storage_overlaps` see it (issue 886). The comment says so, and how to avoid it: form the sparse matrix first.

- **`eigen()` runs one eigenvalue computation, not two** (#894). It returned `eigenvalue()`'s values, which meant scaling A, reducing it to Hessenberg form and running the Francis QR a second time after its own Schur run, and then pairing those values with the Schur form's by nearest distance. In a tight cluster that pairing could give an eigenvalue the vector of its neighbour. The eigenvalues are now the Schur run's, each with its own vector: one Hessenberg reduction (the accumulator test counts it), no pairing. **Behaviour change:** the order can differ from `eigenvalue()`'s (on `test_eigen_general.cpp`'s 3x3 it does), so code that indexes the two results together must match them by value. The LAPACK `geev` path is unchanged.

- **Follow-ups: iteration reuse, overflow-safe slices, exact view overlap, the square seeded `randsvd`** (issue 888, from QA sweep #872).
  - **`basic_iteration::reset(r0)` and `reset(norm_r0)`:** an iteration object reused for a second solve kept counting toward `max_iter` and measured the relative tolerance against the first r0's norm. `reset` clears the count, residual, error and finished state and takes the new reference norm. `cyclic_iteration` (and `noisy_iteration`) also print the summary again. Solvers never reset the object, because what r0 is belongs to the caller; without `reset`, reuse keeps the old behaviour.
  - **`array::range::extent()`** wrapped for a huge step: `range(0, 3, SIZE_MAX)` had extent 0, not 1. A one-element slice also no longer multiplies the stride by the step.
  - **`ndarray::shares_memory_with`** took only nonnegative coefficients in its displacement test, so two views of one buffer, strides {5, 1} and 4 elements apart, read as disjoint and `B = A` skipped its temporary and wrote wrong values. The test now searches signed coefficients.
  - **`randsvd(n, kappa, mode, seed)`:** `randsvd(5, 1e3, 3, 42)` bound the rectangular `randsvd(m, n, kappa, mode)` and threw on mode 42. The rectangular kappa forms take integral dimensions, and a square seeded overload is added. The four-argument forms are told apart by type: an integral kappa, `randsvd(5, 1000, 3, 42)`, reads equally well as either form and no longer compiles (write `1000.0`), and a non-integral mode, `randsvd(5, 4.0, 1000.0, 3)`, binds neither. A floating second argument makes the call the square seeded form: `randsvd<double>(5, 4.0, 3, 2)` is now 5x5 with kappa 4, mode 3 and seed 2, where it used to convert 4.0 to a column count and give the 5x4 matrix of kappa 3 and mode 2 -- the same shape as `randsvd(5, 1e3, 3, 42)`, which this fixes. **Breaking** for those spellings: the first two now fail at compile time, and the third selects the square form.
  - **`ldlt_bk_factor`** allocates its row-major scratch rows once, not at every pivot step. **`multigrid`** documents that one object can't be cycled by two threads at once (the smoothers keep scratch).
  - Tests: `test_followups_888.cpp`, `test_krylov_edges.cpp` (reset, complex `minres`), `test_ordering_edges.cpp` (`colamd` on tall n <= 3), compile-fail `tensor_contract_repeated_rank{1,2}.cpp`.

- **Kernels: layout-aware and O(nnz) matrix norms and predicates, sparse `mult` with any B, aliased `symm` and `gemmt`, guarded BLAS `int` dimensions** (issue 886, from QA sweep #872).
  - **Matrix norms follow the storage layout.** `one_norm` on a row-major matrix and `infinity_norm` on a column-major one accumulate into a column (row) sum buffer, in the order the old loop used, so the results keep their bits. `frobenius_norm` walks a column-major matrix by columns. On a 4000² `dense2D<double>`, `one_norm` (row-major) went from 72.8 ms to 6.2 ms, and `infinity_norm` (column-major) from 72.7 ms to 6.0 ms.
  - **On a `compressed2D`, the norms and the structural predicates walk the stored entries.** That is `is_symmetric`, `is_hermitian`, `is_upper/lower_triangular`, `is_diagonal`, `is_banded`, `is_diagonally_dominant`, and the tolerance of `is_unitary`/`is_normal`. They looped over every (i, j) through a binary search. On a 5000 x 5000 diagonal, `frobenius_norm` took 26.9 ms and `is_diagonal` 25.5 ms; both are now under 0.01 ms. `is_unitary` and `is_normal` themselves stay O(n³).
  - **`mult(A, B, C)` with a `compressed2D` A walks its stored entries for any B**: column-major dense, compressed, or with an `Accumulator`, into any dense C. Only CRS × row-major dense did before. Into a column-major 2000x16 C, it went from 72.7 ms to 0.05 ms.
  - **`symm` and `gemmt` with C sharing storage with A or B** go through a temporary, as `mult` does (#855). `symm(1, S, C, 0, C)` was wrong in every entry, and so was `gemmt(1, A, C, 1, C)`.
  - **BLAS gemv and gemm check their dimensions against `INT_MAX`** and take the generic path above it, as `symv`, `syrk`, `symm`, `ger` and `trmv` do. They truncated.
  - **Not changed:** the sweep's `two_norm` item. A zero vector costs one extra pass, not two: `rescaled_two_norm` stops after its max scan, which is what tells a zero vector from underflowed squares.
  - **Tests:** a new `test_kernels_followups.cpp` covers:
    - norms equal on both layouts and on sparse storage, with NaN;
    - a 200000² diagonal that only an O(nnz) path finishes;
    - the sparse predicates against the dense ones;
    - sparse `mult` with column-major, compressed and `Accumulator` cases;
    - the aliased `symm` and `gemmt`;
    - `kron` 2x3 ⊗ 3x2;
    - non-square and 1x1 shapes for `syrk`, `syr2k`, `gemmt`, `symm`, `trmm` and `ger`;
    - `ger`'s mixed alpha staying generic, empty gemv and gemm shapes, and all eight gemm orientations.

- **Element-wise and conversion helpers: `min`/`max` on infinite, NaN and empty input; `fused_assign` aliasing; unsigned `signum`; `condition_number` without infinity; saturating unscaled `project_onto`** (issue 887, from QA sweep #872).
  - **`min` and `max` are seeded from the first element.** They were seeded with `numeric_limits<T>::max()` and `lowest()`, so `min({+inf})` returned 1.79769e+308 and `max({-inf})` returned -1.79769e+308. A NaN anywhere now makes the result NaN, as `infinity_norm` does since #690; a plain comparison skipped it, so the result depended on the NaN's position. **Behaviour change:** an empty collection throws `std::invalid_argument`; it used to return the sentinel silently.
  - **`fused_assign` and `fused_plus_assign` on matrices test for aliasing,** as `dense2D::operator=` does (#824). An expression that reads the target anywhere but the element being written goes through a temporary. Without the test, `fused_assign(A, 1.0 * trans(A))` on [[1,2],[3,4]] gave [[1,3],[3,4]]. The expression is also read before the target is resized, so a reallocation no longer leaves it dangling. The vector forms take only element-wise expressions, so they stay in place.
  - **`signum` compiles for unsigned element types,** giving 0 or 1. `T{-1}` narrowed.
  - **`condition_number` of a singular matrix is `max()` for a type without infinity.** That type's `infinity()` is 0 (a posit's, say), so the function returned 0, the opposite of infinite.
  - **Unscaled `project_onto` to an integer type saturates, with NaN going to 0,** as the scaled overloads do. A bare `static_cast` of NaN or an out-of-range float is undefined. `saturating_cast` now clamps any non-integer source with `numeric_limits`, not only `std::is_floating_point` ones, so bfloat16 and posit sources are clamped too.
  - **`convert(vector)` indexes by `size_type`;** an `int` index truncated past 2^31.
  - **Tests:** a new `test_elementwise_followups.cpp` covers these cases with a test type without infinity, plus `normwise_backward_error`'s argument checks.

- **SIMD and the dense kernels: sizes in the blocking override, and the tests the sweep found missing** (issue 878, from QA sweep #783).
  - **`MTL5_BLOCKING_KC`, `_MC` and `_NC` are parsed as a whole positive `std::size_t`.** These are the diagnostic overrides, live only with `MTL5_ENABLE_BLOCKING_OVERRIDE`. They went through `std::atol` into a `long`, which is 32 bits on Windows and breaks the `std::size_t` rule. It also read "96x" as 96. Anything but digits, 0 and overflow now leave the derived value.
  - **Tests:**
    - **A new `test_blocking_override.cpp`.** It is the first test built with `MTL5_ENABLE_BLOCKING_OVERRIDE`, `MTL5_GEMM_MR_OVERRIDE` and `MTL5_ENABLE_CACHE_DETECTION_L1`. It covers the parser, the env values reaching `runtime_blocking`, the mr override and `configured_detect_levels()`.
    - **`test_algorithm.cpp`:** dyadic non-integer data whose sums are exact in any order, so body, tail and a plain loop are compared without `Approx`. Also NaN and Inf in the body and in the tail, unaligned pointers, and `scalar_fma` on NaN and Inf.
    - **`test_trmv_trsv_interleaved.cpp`:** the public column sweep across a strip boundary (n above `column_strip_rows`), and mixed-type column-major `trmv` and `lower_trisolve` (a float A, a double x).
    - **`test_interleave_rows_override.cpp`:** a column-major case that pins the sweep as unaffected by the width overrides.
    - **`test_blas_dispatch.cpp`:** Level 1 against a long double reference past one pool chunk and on strided vectors, and `two_norm` at the overflow and underflow ends. The bit-for-bit Level 1 case is now documented as a self-check without BLAS.
    - **The `keep_scalar` test** is documented as checking bits, not codegen.

- **Recursion: `for_each` on an unsplittable region, `row_major_mask(0)`, `outer_bound` past 2^63, a dangling `recursator<const M>`; the shark-tooth masks removed** (issue 877, from QA sweep #783).
  - **`for_each` treats a 1x1 region as a base case** whatever the test says. Its `north_west()` is itself, so a test that rejects 1x1 regions, such as `min_dim_test(0)`, made `for_each` recurse until the stack overflowed.
  - **`row_major_mask(0)` and `col_major_mask(0)` are rejected** with `std::invalid_argument` (a compile error in a constant expression). The loop did not advance at k = 0, so a run-time call hung.
  - **`outer_bound(n)` above the largest power of 2 throws `std::overflow_error`.** `std::bit_ceil` is undefined there.
  - **`recursator<const M>` no longer binds a temporary**, which it would have outlived. The rvalue constructor is deleted.
  - **Removed: `shark_z_row_mask` and `shark_z_col_mask`.** They were described as "hybrid block + Z-order" but were plain Morton aliases. `shark_z_row_mask` was 0x5555..., the column bits by the file's own convention, while `doppled_2_row_mask` is 0xAAAA.... Nothing used them. Code that named them no longer compiles.
  - **Tests:** pinned mask values for k = 1, 2, 4, 7, 33 and 64, and every doppled mask; `lsb_mask(n >= 64)`. `for_each` on empty, 1x1, 1xN, Nx1 and odd-sized matrices, counting each element's visits (the old coverage test wrote 1.0, which a double visit can't change). The recursator accessors, the threshold members, and `int` matrices.

- **Thread pools: construction failure, env parsing, false sharing in `parallel_accumulate`** (issue 876, from QA sweep #783).
  - **`thread_pool` no longer hangs when a worker can't start.** The constructor unwound with the started workers still waiting on a condition variable that was destroyed first, so `pthread_cond_destroy` blocked: `thread_pool(2000)` under `ulimit -v 400000` hung. It now stops and joins the started workers and rethrows the `std::system_error`, as `spin_pool` already did.
  - **Signed and out-of-range env values are invalid.** `MTL5_POOL_SPIN` and `MTL5_NUM_THREADS` were read with `strtoul`, which accepts a leading `-` and wraps: `MTL5_POOL_SPIN=-1` gave the largest spin, 4294967295 iterations. Both now go through one parser that takes digits only, up to 2^32 - 1, and treats anything else as unset.
  - **`parallel_accumulate`'s partials sit on separate cache lines.** They were contiguous, and each thread updates its own for its whole chunk. A memory-bound accumulate on an i7-12700K took 24.2 ms at 2 threads and 8.4 ms at 8 before, and takes 14.3 and 6.3 ms now.
  - **Tests:** a new `test_pool_edges.cpp` covers:
    - the env parsing, including "-1", "", "12x", " 12", "+12" and overflow;
    - both pools' constructors under a lowered `RLIMIT_AS`, in a child process (Linux only, skipped under sanitizers);
    - `team_for` and the chunked loops at n = 0, grain = 0, `max_threads` = 1 and around n = 2 grain;
    - the n = 0 contract of `parallel_reduce` and `parallel_accumulate`;
    - `spin_pool::instance()` and `spin()`.

    `test_spin_pool_mt.cpp`'s "workers asleep" test now spins 64 iterations instead of the default, so its 3 ms gap outlasts the spin with certainty, not just likely.

- **`idr_s` is the biorthogonal IDR(s), with true-residual convergence, residual replacement, breakdown restarts and options** (issue 874).
  - **The algorithm:** van Gijzen and Sonneveld's Algorithm 913 (ACM TOMS 2011) replaces the 2008 prototype. Each new direction is kept orthogonal to the shadow vectors before it, so the small system `P^H G` is lower triangular and solved by forward substitution, and the shadow space is orthonormalized. The prototype was erratic at tight tolerances. On 2D convection-diffusion with ILU(0) at 1e-13, `s = 2` took 729 iterations and `s = 8` took 1612; on a 200² grid, `s = 2`, 4 and 8 ran to 20000. The new one takes 133-160 iterations there, and is 5-20% faster per solve at 1e-8.
  - **Accuracy:** the true residual decides convergence, as in issue 873, with a restart from x when it has not converged. Residual replacement (on by default) keeps the updated residual at rounding distance from `b - A x`: IDR(16) had stopped at an updated 9e-11 whose true value was 2.5e-9.
  - **Breakdowns:** a near-breakdown in `P^H G` (an entry negligible against `‖G_k‖`) restarts from x instead of failing. IDR(1) on a shifted skew system met one after 102 iterations and now converges in 1399. The return codes are 2 for `P^H G` and 3 for omega.
  - **Options:** a new `idrs_options` struct carries `s`, `kappa` (the "maintaining the convergence" omega, default 0 after measurement: 0.7 made the residual grow without bound on a skew-dominated system), `smoothing` (minimal-residual smoothing), `residual_replacement` and `seed`. Another overload takes a user-supplied shadow space. `idr_s(A, x, b, M, iter, s)` still works.
  - **Generic number types:** the shadow space is drawn in the value type itself, from 24-bit integers with no detour through double, and is complex for a complex system. A seeded run is bit-reproducible. `s` is clamped to n.
  - **Tests and docs:** `test_idr_s.cpp` covers every `s` at 1e-10 and 1e-13, the nonnormal and Poisson systems, breakdown restarts and codes, the options, a user `P`, reproducibility, smoothing's monotone residual, and a complex system. `test_shim_genericity.cpp` gains `idr_s` with and without smoothing, and the regression tier runs IDR(1-16) at 1e-13 with iteration bounds. A new page, `docs/algorithms/idr-s.md`, covers the algorithm, the options and the measurements.

- **Krylov solvers judge convergence by the true residual** (issue 873): `cg`, `bicg`, `cgs`, `bicgstab`, `bicgstab_ell` and `qmr`.
  - **The defect:** each stopped on the residual it updates by recurrence, which drifts from `b - A x` by rounding, and returned 0 (converged) with a true residual far above the tolerance. On 2D convection-diffusion (k = 100) with eps = 0.9 and no PC, `bicgstab` reported 3e-11 at a true residual of 0.2, and `bicgstab_ell(2)` 7e-11 at 7e-3. With eps = 0.3 and ILU(0), `cgs` reported 2e-11 at 7.6e-8, and `bicg` at rtol 1e-13 reported 4.9e-14 at 4.1e-11. On an unpreconditioned 2D Laplacian at rtol 1e-13, `cg` and `qmr` stopped at a true residual about 13x the tolerance.
  - **The fix:** when the recurrence claims convergence, or the iteration limit is reached, each solver now computes the true residual. If that has not converged, it restarts from the current x with fresh recurrences (and a fresh shadow residual), as `tfqmr` has done since #752 and `minres` since #869. A restart costs one product with A per claim of convergence, and the returned iteration object reports the true residual.
  - **Behaviour change:** on that eps = 0.9 system, `bicgstab` now converges for real in 423 iterations (true 4.1e-11), against 308 to its false claim. `noisy_iteration` prints the extra test, so a solve that ends at the limit prints its last iteration twice.
  - **Tests:** in `test_krylov_edges.cpp`, one case per solver from the measurements above, each failing before the fix, plus the residual reported at the iteration limit. In `test_krylov_family.cpp`, CGS is back to the default bound (it was 1e-6), and a new strongly nonnormal system covers BiCGSTAB, BiCGSTAB(2), IDR(4) and GMRES(30).

- **Sparse direct factorizations: the last refinement step, unchecked thresholds and refactor patterns, NaN pivots, QR scaling, non-square shift-invert** (issue 864, from QA sweep #704).
  - **`iterative_refine` keeps its last correction.** The residual was computed at the top of each step, so the final `x += dx` was never evaluated and the best earlier x replaced it: `max_iter = 1` on a 3x3 tridiagonal from x = 0 returned x = 0, `iters = 1`, `rel_residual = 1`. Each correction is now judged, so `max_iter` corrections get `max_iter + 1` residual evaluations; `supernodal_*_solve_refined` inherits it.
  - **A threshold outside (0, 1] throws `std::invalid_argument`** in `sparse_lu_numeric` (so `sparse_lu_solve`) and `native_klu_factor`, as `supernodal_lu_numeric` did. Threshold 0 on [[0,1],[1,0]] picked the zero pivot, and the solve returned NaN.
  - **Refactor checks the pattern.** `sparse_lu_refactor_in_place`, `supernodal_lu_refactor_in_place` and `native_klu_refactor` throw `std::invalid_argument` for an entry of A outside the prior factor's L/U pattern, or below KLU's block triangular form; they returned a wrong factor (an extra A(0,2) on a factored tridiagonal: row-0 residual −0.43). Entries in the fill are accepted: they are computed exactly. One O(nnz) pass per refactor.
  - **Non-finite pivots fail:** `sparse_cholesky_numeric` rejects a NaN or infinite diagonal (`diag <= 0` was false for NaN: diag(NaN, 1) gave L(0,0) = NaN), and `sparse_ldlt_numeric` a NaN or infinite D(j), as `supernodal_ldlt_numeric` did.
  - **A stale symbolic analysis is rejected:** `supernodal_ldlt_numeric` throws for an entry of A outside the symbolic pattern (it wrote at `P[c*m + NPOS]`), and the Cholesky, LDLT and supernodal LDLT numeric phases for a symbolic analysis of the wrong size.
  - **`sparse_qr` scales a column whose squares overflow or underflow** by a power of two before the Householder norm: a first column (1e200, 1e200) gave R(0,0) = −inf and a wrong x, and (1e-200, 1e-200) summed its squares to 0 and was kept as already reduced. Other columns run the unscaled code, bit for bit. The rank test stays exact: only a zero or subnormal R(j,j) throws, now documented (a relative tolerance would reject systems that solve today).
  - **`shift_diagonal` and `shift_invert_operator` throw `std::invalid_argument` for a non-square A** (a heap overflow in `column_permute`). The operator, `scatter.hpp` and `csc.hpp` use ADL `abs`/`sqrt` and `math::zero`, and `scatter.hpp` includes `<algorithm>` for its `std::fill`.
  - **Performance:** `sparse_cholesky_numeric` stops each etree walk at a node the column already reached (CSparse `cs_ereach`), finds L(j,k) by a per-column cursor and marks the rows of L(:,j), where it rescanned each column and tested each row against all others. On a tridiagonal with a dense last row (an O(n) factor), n = 16000 took 3.2 s and takes 3.4 ms; the factor is bit-identical (compared on 2D stencils and random SPD matrices, natural and AMD orderings).
  - **Tests:** a new `test_sparse_factorization_edges.cpp` (`max_iter` = 1, 2, ≤ 0 and `rel_tol`; thresholds; refactor rejections and fill acceptance on the three paths; KLU 1x1 and empty; NaN/Inf pivots; wrong-size and stale symbolic analyses; QR at 1e±200 and 1e±300, a scaled least-squares system, the rank test, 1x1 and empty; `shift_diagonal` and `shift_invert_operator`; the Cholesky cost bound), and a sparse section in `test_shim_genericity.cpp`.

- **Krylov solvers and iteration objects: bicgstab_ell's early exit, the last allowed iteration, argument checks, reuse, breakdowns, preconditioned MINRES** (issue 866, from QA sweep #718).
  - **`bicgstab_ell` applies its last BiCG update before the early exit** and judges r̂₀ there, the residual of x. It tested r̂ⱼ first, so it returned x without its last step (A = 2I, b = 1: x = 0, error 0) and, for j > 0, judged a vector that is not the residual ([[4,1],[2,3]], ℓ = 2: reported 1.3e-15, true 0.41).
  - **The last allowed iteration is a full one:** `bicgstab`'s half-step check and `bicgstab_ell`'s BiCG-part check test convergence only (`basic_iteration::converged_now`), not the iteration limit, which cut the last iteration to x += α p̂ (max_iter = 1: residual 0.66 from 5.5). `bicgstab` reports ω = 0 as breakdown 5, where the next β divided by it.
  - **Argument checks:** `gmres` throws `std::invalid_argument` for restart < 1 (0 hung, negative crashed); `idr_s` for s < 1 (`% 0`), and with max_iter = 0 it makes no step (it made one: x = 0.5 for A = 2I); `cyclic_iteration` for cycle < 1.
  - **An iteration object can be reused for a second solve.** `cg`, `cgs`, `bicg` and `qmr` start their recurrences on the solve's first step, not on `iter.first()` (a reused object made `cg` return NaN), and `finished()` reports each test afresh, so `gmres`, which runs at least one cycle, no longer returns without a step.
  - **`cyclic_iteration` prints its summary once, through `return iter;`:** it declares its own `operator int` (the base's is not virtual, so the summary never printed), and prints once though `gmres`'s restarts ask for the status (`gmres_inner` no longer calls `error_code()`).
  - **Breakdowns are reported, not turned into NaN:** `cg` for pᵀAp = 0 and `bicg` for p̃ᵀAp = 0 (both divided by it); `tfqmr` tests ρ where it is used (the test stood after both half steps, past the division by α = 0).
  - **Preconditioned MINRES runs Lanczos in the M⁻¹ inner product** (β = √(vᵀM⁻¹v), α = zᵀAz with z = M⁻¹v), which is MINRES on the symmetric M^{-1/2} A M^{-1/2}. It ran Lanczos on A M⁻¹ in the plain inner product, symmetric only for M = cI: a diagonal PC with a varying diagonal did not converge (n = 40, rtol 1e-12, 500 iterations). One preconditioner solve per step, where it made two. β is formed as √a·√|(v/a)ᵀz| with a = ‖v‖₂, so an operator of 2^±600 still solves (#671). The M⁻¹-norm estimate, scaled to the 2-norm, stops the recurrence when the true residual agrees.
  - **Tests:** a new `test_krylov_edges.cpp` (`bicgstab_ell` on 2I for n, ℓ ∈ {1,2,3} and against the true residual; one full `bicgstab` iteration against a hand-computed step; ω = 0; the argument checks; reuse for all ten solvers; `cyclic_iteration` / `noisy_iteration` output; breakdowns of six solvers on [[0,1],[1,0]]; max_iter = 0, zero rhs, converged x0 and 1x1 for all ten; `relresid` and `atol`; MINRES with a varying diagonal), and a regression test for cgs, qmr, tfqmr, minres, idr_s and bicgstab_ell at 4900-10000 unknowns on the 2D convection-diffusion and Laplacian operators, judged by the true residual (`tests/regression/itl/test_krylov_family.cpp`). It shows that CGS, like TFQMR before #752, stops on its drifting recursive residual: 1e-10 reported at a true 7.6e-8 with ILU(0) on the convection-diffusion operator; its bound there is 1e-6 until it checks the true residual too.

- **Preconditioners, smoothers, eigensolvers and multigrid: aliased SSOR, zero or missing diagonals, Krylov eigensolver breakdown, null power iteration, a move-only multigrid** (issue 867, from QA sweep #718).
  - **`ssor::solve(b, b)` gives M⁻¹b.** It zeroed x before the sweep, and so b: b(0) came back 0. Overlapping arguments now sweep from a copy of b, as `ilu_0`, `ilut` and `diagonal` handle aliasing.
  - **A zero or missing diagonal throws `std::runtime_error` at construction, in every build, naming the row** (the decision recorded on the issue): `ilu_0` and `ilut` for U(i,i), and `pc::diagonal` and the Jacobi, Gauss-Seidel and SOR smoothers (dense and `compressed2D`) for A(i,i). They left a 0 in the inverse, or divided by it: `ilu_0` on a 3x3 without (1,1) solved to (−inf, inf, 0.33), Jacobi to x = (0.5, 0). A stored zero that elimination turns into a valid pivot, or a U(i,i) that ILUT's fill forms, is accepted.
  - **`lanczos` and `arnoldi` stop at an invariant subspace** without reading past it: k is clamped to the dimension built (the identity with v0 = ones read S(m−1, c) out of range), and breakdown is relative to a running estimate of ‖A‖ (an absolute √eps stopped 1e-10·tridiag(−1,4,−1) at one column: 2.06e-10 for 5.99e-10). They, and `power_iteration`, call ADL `sqrt`/`abs`.
  - **`power_iteration` on a null operator converges to 0** (A v = 0 makes v an exact eigenvector); it reported converged = false with residual 0.
  - **`multigrid` is move-only**: a copy's smoothers referred to the source's levels and dangled once it was gone; a move keeps the vectors' buffers. The cycles are `const`, so `solve() const` no longer goes through a `const_cast`. `make_restriction_1d` throws for an n_fine below 3 or even (0 underflowed, and an even size has no matching prolongation), `make_prolongation_1d` for n_coarse = 0.
  - **Performance:** the Jacobi, Gauss-Seidel and SOR smoothers on `coordinate2D` and `ell_matrix` convert A once to `compressed2D` and run its O(nnz) sweep; the generic one looked up every A(i, j), O(n²) per sweep and O(n²·nnz) for `coordinate2D`, whose lookup scans every entry. The copy is shared, so copied smoothers stay valid.
  - **Tests:** a new `test_pc_eigen_edges.cpp` (aliased SSOR; zero and missing diagonals in each preconditioner and smoother, dense and sparse; a pivot that eliminates to zero and one fill forms; invariant subspaces, a 1e-10-scaled operator and the four orderings; null and negative-dominant power iteration; multigrid moves, a const solve and the transfer sizes; the smoothers on `coordinate2D` and `ell_matrix` against `compressed2D`, and a cost bound), a Lanczos and power-iteration section in `test_shim_genericity.cpp`, and `test_blas_alpha_beta_zero.cpp`'s trmm check over both triangles, unit and non-unit diagonals, and α = 1 and 2.5.

- **Sparse orderings, symbolic analysis and permutations; norms and projection follow-ups** (issue 865, from QA sweep #704).
  - **COLAMD reduces fill on short, wide matrices.** Its dense-row threshold was sized by the rows, `dense_threshold(m)`, and the n − 2 clamp of a small m made it 0 or 1: every row was dropped, AᵀA was empty and `colamd` returned the identity. It is sized by the columns, as in CSparse's `cs_amd`. On a 3x10 matrix whose first column meets every other, the identity eliminates that column first and fills the rest; `colamd` now orders it last.
  - **Non-square input:** `amd` and `rcm` throw `std::invalid_argument` (`amd` on a 3x5 overflowed the heap under NDEBUG); the `util/permutation.hpp` functions check sizes and indices once per call in every build, as #825/#826 do for `permutation_matrix`, where they asserted (`invert_permutation` also rejects a repeated index).
  - **`elimination_tree` and `column_counts` walk in `std::size_t`,** the type of their `no_parent` sentinel: with a 32-bit SizeType, `node = ancestor[node]` truncated the sentinel and `elimination_tree` indexed past n. Every caller used `size_t`, so this was latent.
  - **`saturating_cast` clamps `__int128` and `unsigned __int128`.** Under strict `-std=c++20`, MTL5's own build, `std::is_integral` is false for them, so a cast from `__int128` skipped the clamp and truncated (2^100 to `int64_t` gave 0); under `gnu++20` the widening to `long long` truncated it instead. A trait recognizes them in both modes, with their own signedness and limits (MSVC's standard library, under clang-cl, does not specialize `std::numeric_limits` for them), and a mixed-signedness comparison of its own replaces `std::cmp_less`, which rejects bool, the character types and `__int128`.
  - **`two_norm` and `frobenius_norm` return one type from both generic branches:** the rescan's result is cast to the type of `sqrt(acc)`, which the other branch returns, so a type whose `sqrt` returns another type no longer makes the two return statements deduce different types (found by reading; no such type was built). An integer vector's `double` result is unchanged.
  - **Performance:** `rcm` starts each component from a cursor over the nodes stably sorted by degree once, where it rescanned all n nodes per component (a diagonal matrix: n = 40000 took 2.38 s). The order is the same, compared against the former algorithm on random patterns.
  - **Tests:** a new `test_ordering_edges.cpp` (COLAMD fill on wide matrices; `amd`, `rcm`, `colamd`, `block_triangular_form` and `maximum_matching` on rectangular input; the permutation checks; a 32-bit SizeType; RCM's order and a cost bound; `column_counts` against `symbolic_cholesky_pattern`; `find_supernodes` and `column_supernodes` on known structures; `reach()` and `sparse_lower_solve`, which had no direct tests), a new `test_norms_projection_edges.cpp` (an explicit Accumulator at the extremes and with NaN; NaN with Inf; complex and float matrices; the long double rescan; `saturating_cast` for bool, `wchar_t` and `__int128`), and in `test_norms.cpp` the check that a type without equality skips NaN.

- **Tensors and the follow-ups of dense2D aliasing** (issue 857, from QA sweep #832).
  - **`contract` requires exactly one shared index, and none repeated within a tensor**, at compile time. With two shared, it summed over the first: `contract(A(i,j), B(i,j))` with A = {1,2,3,4}, B = I gave [1 3; 2 4]. `bind` of a temporary is deleted (it dangled).
  - **Bounds:** `tensor`'s access checks each index against Dim under `bounds_checking`, not the flat offset (`t(0,3)` of a 3x3 tensor aliased `t(1,0)`); `symmetric_tensor` and `antisymmetric_tensor` check too, where they checked nothing. An initializer list longer than the tensor throws `std::invalid_argument` in every build (an assert, then a buffer overrun).
  - **Generic numbers:** `frobenius_norm` sums |t_i|^2 and returns the magnitude type, so it is a norm for complex tensors; `trace`, `identity`, `set_to_zero`, `contract` and the metrics use `math::zero` / `math::one`. The unused `zero_val_` is gone, and `from_full` documents that it truncates for integers.
  - **Expression assignment:** a sparse or block operand whose storage `for_each_storage_range` lists (compressed2D, ell_matrix, coordinate2D, block_diagonal2D, block_matrix_view) goes in place unless that storage overlaps the target's. It always took a dense temporary. `rows * cols` is the exact span of a `data()` leaf: dense2D, the only one with a leading dimension, has no padding.
  - **Tests:** a new `test_tensor_edges.cpp` (per-index bounds, list length, transposed contraction patterns, complex norm, the untested arithmetic, symmetric and antisymmetric operations, rank 0 and dimension 1, the rank-4 outer product, 3-D metrics, `is_symmetric` with a tolerance), compile-fail tests for a two-index contraction and a bound temporary, and `test_expr_alias_followups.cpp` (`dense2D<float> += trans(A)`, a fixed-size target, `A -= A * A`, sparse operands in place and over the target's storage, `swap_rows` and `map_view` index checks).

- **Dense factorizations: Hermitian factors in the real solves, NaN pivots, singular refinement, qr_solve's shape, trsm with alpha = 0** (issue 854, from QA sweep #848).
  - **`cholesky_solve` rejects a complex factor at compile time**, pointing at `cholesky_h_solve`, as `cholesky_factor` does (#353). It applied L^T where a Hermitian factor needs L^H: for [[4, 1+2i], [1−2i, 6]] the residual was 2.0 against 2e-16. `ldlt_solve` keeps complex factors: LDL^T of a complex symmetric matrix is supported (#352), and its documentation now says that a factor from `ldlt_h_factor` needs `ldlt_h_solve`.
  - **A NaN pivot stops `ldlt_factor`, `ldlt_h_factor`, `ldlt_bk_factor` and `lu_factor`**, reported as the step's index like a zero one (`detail::pivot_unusable`, !(|p| > 0)). Only `p == 0` was tested, so [[NaN, 1], [1, 2]] returned 0 with NaN in D and L. On the LAPACK path, `getrf` flags only exact zeros, so `lu_factor` checks U's diagonal after it.
  - **`lu_iterative_refine` throws `std::runtime_error`** when the Working-precision factor is singular or overflows to a NaN pivot; it went on to divide by the zero pivot and returned inf/NaN with `converged = false`.
  - **`qr_solve` throws `std::invalid_argument` for m < n** (it read past row m: an `out_of_range`, or UB without bounds checks) and for vectors of the wrong size; `inv` throws for a non-square matrix.
  - **`trsm` with alpha = 0 sets B to zero without reading it**, on every path, as BLAS defines it; the generic paths turned a NaN or Inf in B into NaN.
  - **Performance:** `qr_extract_Q` applies reflector j to Q's columns j onward only (the others are untouched by it): bit-identical, fewer products (296 ms against `qr_factor`'s 220 ms at 600 x 600 before). `ldlt_bk_factor`'s trailing update runs by rows on row-major storage, where it strided by n (3.1x slower than `ldlt_factor` at n = 1200); each entry gets the same update, so the factor agrees with the column-major one to rounding (bit for bit unless the compiler contracts the two loop shapes into fmas differently).
  - **Tests:** a new `test_factorization_edges.cpp` (NaN pivots on every factorization and path, singular and overflowing working factors, tall `qr_solve` against the normal equations and its shape checks, `qr_extract_Q`'s Q R = A and orthogonality, singular, empty and 1x1 LU and `inv`, both orientations, tall LQ, `trsm` with alpha = 0, row- and column-major Bunch-Kaufman agreeing to rounding); a compile-fail test for complex `cholesky_solve`.

- **Eigensolvers, SVD and Givens rotations** (issue 853, from QA sweep #848).
  - **Complex Givens rotations are unitary.** `math::givens_rotation` took the real formula over complex numbers, r = sqrt(a·a + b·b), a complex square: (1, i) gave r = 0 and the identity, (1+i, 1−i) gave r = 0 for |r| = 2. It now follows LAPACK's `zlartg` (real c, s = (a/|a|)·conj(b)/d, r with a's phase), scaled like the real case, and `apply_givens_rotation` / `apply_stored_rotation` apply [c s; −conj(s) c]. Complex GMRES, which solved the wrong least-squares problem, converges. Real rotations are bit-identical.
  - **`eigenvalue()` and `eigen()` scale A by a power of two**, as `schur()` does (now a shared `detail::scale_to_unit_binade`). A 4x4 matrix scaled by 1e-170 or 1e-200 gave eigenvalues off by about 0.7; at 1e±250 the iteration failed to converge. The LAPACK path was right, so the paths disagreed.
  - **`eigen()`'s in-house path is O(n³):** the real Schur form, then each eigenvector by back-substitution on it (LAPACK `dtrevc`'s recurrence), v = Q y. It factored a fresh complex n x n matrix per eigenvalue, O(n⁴): 0.38 s at n = 160.
  - **Non-convergence throws** `std::runtime_error` in the native `eigenvalue_symmetric` and `eigen_symmetric` (max_iter), `eigen_symmetric_jacobi` (max_sweeps) and the SVD's one-sided Jacobi (60 sweeps), as `eigenvalue()`, `schur()` and the LAPACK paths (#851) do. They returned the unconverged values.
  - **Checked in every build:** a non-square A to `eigenvalue`, `eigen`, `eigenvalue_symmetric`, `eigen_symmetric`, `eigen_symmetric_jacobi`, `hessenberg` and `hessenberg_factor`, and a NaN or infinite entry to the eigensolvers and `svd`, throw `std::invalid_argument` (`detail/matrix_checks.hpp`). They were asserts, or reached the iteration. On the LAPACK paths a NaN or Inf used to surface as the `std::runtime_error` of a failed `syev`, `heev` or `gesdd`, and a 1x1 `[Inf]` came back as `{Inf}`; both are now this `std::invalid_argument`.
  - **Tests:** a new `test_givens.cpp` (complex rotations, zero arguments, the GMRES helpers); complex GMRES; a new `test_eigen_robustness.cpp` (scaling at 1e±170..1e±250 on the in-house and default paths, in-house `eigen` residuals, independence and pairing, non-convergence, NaN/Inf and non-square input).

- **ndarray: one iteration order, checked preconditions, reductions, broadcast lifetimes, views** (issue 856, from QA sweep #832).
  - **One logical order per array: its own `Order`.** An `f_order` array iterated first-index-fastest when contiguous and last-index-fastest when not, so `flatten`, `reduce` and `for_each_element` depended on the strides. `iterate_indices` and the strided paths now follow the array's `Order`, so `flatten(a)` matches `a.reshape({a.size()})` (#359). `c_order` arrays are unchanged.
  - **Checked in every build:** `reshape` to another size and a shape list of the wrong length throw `std::invalid_argument` (under `NDEBUG`, a 3-element array reshaped to 100 elements was a view past its buffer). `slice` clamps a `range` to the extent as NumPy does, throws for step 0 (a division by zero) and for an integer index out of range. `as_vector` and `as_matrix` throw for a strided array, and `sum_axis` for an axis ≥ N. `slice()` of a rank-0 array compiles.
  - **Reductions:** `sum` and `prod` start from `math::zero`/`math::one`. `min` and `max` start from the first element, so a type without `numeric_limits` is right (it got `V()` = 0). `min`, `max`, `mean` and `mean_axis` throw on an empty array or axis (they returned `DBL_MAX`, `-DBL_MAX`, NaN, or divided an integer by zero). They, `transform` and `flatten` compile for read-only arrays and return the unqualified type.
  - **`broadcast_expr`** stores a temporary operand by value, so `make_arr() + b` and `auto e = a.transpose() + b` no longer dangle; `operator[]` honours `bounds_checking`.
  - **`reshape` and `transpose` of a const array return read-only views**; they returned mutable ones through a `const_cast`.
  - **Assignment and views** (decided on issue 856):
    - An owning `ndarray`, `dense_vector` or `dense2D` move-assigned a view or an external-buffer object copies the elements and stays owning. `own = std::move(view)` and `own = a.transpose()` used to make `own` a view of another buffer.
    - A move of another size into a non-owning object aborts with a message in every build (`detail::contract_abort`). It asserted, and under `NDEBUG` re-pointed the object at the source's storage. Death tests cover the vector, the matrix and the ndarray view.
  - **Faster strided paths:** for_each_element, fill, copies, `transform`, `sum_axis` and `broadcast_expr::eval` walk strides with an odometer and a plain inner loop (`detail_nd::walk_offsets`), with no per-element index array or bounds check. Contiguity ignores the stride of an extent-1 dimension, as NumPy does. Two views of one layout, such as two columns, are tested for a shared element exactly, so `a(all, 0) = a(all, 1)` no longer copies through a temporary.
  - **Tests:** the cases above, `f_order` content through `flatten`, `reduce`, `sum_axis`, `transform`, `slice` and broadcasting; copies of `transpose`, `reshape` and nested views; broadcast `-` and `/`; compound assignment through a view, `flat`, `fill` on a strided view, size-1 strides; `std::complex` arrays.

- **Matrix Market reading, aliased products, and the follow-ups of QA sweep #848** (issue 855).
  - **Duplicates past `m*n`:** a coordinate file whose `nnz` exceeds the matrix's capacity, with its entries summed (#653), was rejected by #843's header check (`1 1 3` with three entries threw; it reads as 6 again). A coordinate file whose `rows * cols` overflows `size_t` is read by `mm_read` (`mm_read_dense` still rejects it). The reserve stays capped by the file's size.
  - **Parsing:** `+-5` parsed as -5 and is rejected now, for floating-point and integer fields. The `strto*` path, taken where `std::from_chars` lacks floating point and for out-of-range values, refuses hexadecimal floats, so it accepts what `from_chars` does. A generic value type is value-initialized before it is read.
  - **gzip:** lines are split from `gzread` chunks instead of with `gzgets`, which cut a line at an embedded NUL byte and dropped the rest. The NUL now reaches the parser, which rejects it.
  - **Aliased products:** `mult(A, B, C)`, `mult_quad`, `symv` and the `block_matrix_view` mat-vec compute through a temporary, in every build, when the output shares storage with an input, as the mat-vec `mult` does since #840. They were debug-only asserts that saw only the same object: `mult(A, B, A)` on a 3x3 `dense2D<double>` under `NDEBUG` differed in all 9 entries.
  - **`storage_overlaps`** also sees a `coordinate2D`'s triplets, each block of a `block_diagonal2D`, and a `block_matrix_view`'s encoded bytes (new `bytes()`).
  - **A `compressed2D_inserter` that inserts nothing costs O(1)** and leaves the matrix as it was. The slots are set up on the first `ins[r]`; before, every inserter paid O(nrows * slot_size + nnz), so many small inserters on a large matrix were quadratic.
  - **Tests:** the cases above; `parse_float_strto` called directly; `mm_read_dense` on coordinate skew-symmetric and Hermitian files; `mult(A, B, A)` in both orientations and for float, through `trans(A)` and with an Accumulator; a C over part of A; `mult(A, x, x)` with a column-major A, float, and `trans(A)`; read-only views as does-not-compile checks; `mat::const_view` of column-major, Fortran-index and fixed-size matrices; `signum<bool>`. The gemv tail test compares with a `std::fma` chain instead of `simd::scalar_fma`, the function the tail calls.

- **UMFPACK, KLU and SuperLU bindings: a leak, release-build asserts, empty matrices, and float sparse dispatch** (#850, from the QA sweep #774).
  - **UMFPACK leaked its Numeric object on a singular matrix:** `umfpack_di_numeric` reports a singular A as a warning (status 1) with a valid Numeric, and the constructor freed only the Symbolic before throwing (536 bytes under LeakSanitizer for a 3x3). Both are freed now, and the message says the matrix is singular.
  - **UMFPACK checked squareness and the x and b sizes with `assert` only:** a release build read out of bounds on a 3x4 A. These now throw `std::invalid_argument` in every build, as KLU, CHOLMOD and SuperLU do. `umfpack_solver` gains move assignment, `num_rows()` and `num_cols()`; a moved-from solver's `solve()` throws `std::logic_error`.
  - **0x0 matrices:** `umfpack_solver` and `klu_solver` threw, since the libraries reject n = 0. They now return an empty solver whose `solve()` takes empty vectors, as CHOLMOD and SPQR do; `superlu_solver` handles it the same way.
  - **KLU status:** `klu_solver` now checks `common.status` after `klu_factor` and `klu_solve`, and names a singular matrix in the message. With KLU's default `halt_if_singular` a singular A already threw (KLU returns a null Numeric), so the sweep's "reports success" case did not reproduce; the check covers a non-null Numeric with `KLU_SINGULAR`.
  - **n or nnz above `INT_MAX`** now throws `std::length_error` in all three bindings, as CHOLMOD and SPQR do, instead of wrapping in the `int` conversion.
  - **Sparse dispatch with float or other vectors did not compile with the SuiteSparse bindings on:** `lu_solve_dispatch`, `cholesky_solve_dispatch` and `qr_solve_dispatch` sent every float or double `compressed2D` to UMFPACK, CHOLMOD or SPQR, which take `double` and `dense_vector<double>` only. The new `interface::suitesparse_solve_dispatches_v<M, X, B>` routes only those operands to the libraries; everything else takes the native solvers. An underdetermined system throws `std::invalid_argument` on both QR paths.
  - **Tests:** every binding is now tested on an unsymmetric matrix, so a transposed CRS-to-CCS conversion would fail (`test_klu.cpp`'s "unsymmetric" case used a symmetric matrix). `test_umfpack.cpp` adds singular, non-square, size-mismatch, move, 0x0 and 1x1 cases. `test_klu.cpp` adds singular, 0x0 and 1x1. The new `test_superlu.cpp` covers reuse, `factor_nnz`, singular, non-square, move, 0x0 and 1x1. `test_unified_dispatch.cpp` adds float and mixed-vector dispatch. Not tested: the `INT_MAX` checks, since a matrix that large takes 16 GB.
  - **CI:** the two Linux LAPACK jobs now build with UMFPACK and KLU, so these tests run against the libraries; before this, no unit-test job turned either on.

- **LAPACK `eigenvalue_symmetric` and full `svd` on empty input, and `syev`/`heev` failures** (#849, from the QA sweep #774).
  - **0x0 `eigenvalue_symmetric`:** the real (`syev`) branch called LAPACK with `lda = 0`. LAPACK rejects that argument, and its error handler prints the bad parameter and ends the process. The branch now returns an empty vector, as the complex (`heev`) branch already did.
  - **Empty full `svd(A, U, S, V)`:** a 0x0 or an m x 0 A ended the process the same way, in `gesdd`. An empty A now skips LAPACK and gets what the generic path returns: identity U and V, and an m x n S.
  - **`syev` and `heev` info codes:** both were ignored, so a NaN or Inf in A came back as NaN eigenvalues. `eigenvalue_symmetric` now throws `std::runtime_error` with the code on any non-zero info, as `svd` and `eigenvalue` do. A NaN or Inf usually gives one (info = 2 on a 3x3, reference LAPACK and OpenBLAS), but not always: `syev` copies a 1x1 A to the result without iterating, so `[Inf]` still returns `{Inf}`.
  - **Untested wrappers:** `lapack::getrs`, `potrs`, `orgqr` and `trtrs`, and `blas::copy`, had no caller in the library or the tests. `blas::asum` and `blas::iamax` are new wrappers over the `?asum` and `i?amax` externs, which had none. `tests/unit/interface/test_lapack_wrappers.cpp` checks each one in float and double.
  - **Tests:** `test_lapack_dispatch.cpp` gains the empty `eigenvalue_symmetric` and `svd` cases, which ended the test binary before the fix with LAPACK on, and the NaN and Inf cases, which returned NaN. `test_trmv_trsv_interleaved.cpp` runs its bit-identity checks on `native_shim`, on a `transposed_view` and on `lower_trisolve(L, x, x)`. `test_mult_generic_mt.cpp` adds a threaded double GEMV whose bands start inside an interleave block.

- **Test-matrix generators: Kahan conditioning, `forsythe(1)`, `make_sigma(0)`, Wilkinson sizes, the Rosser spectrum, reproducible random generators** (#844, from the QA sweep #789).
  - **`kahan`** was not ill-conditioned. Its diagonal was s^i · 25 rather than s^i, which gave κ₁ = 2.1 for n = 10. It now follows MATLAB's `gallery('kahan', n, theta, pert)`: K = diag(s^i)·(I − c·triu(ones, 1)) + pert·ε·diag(n, …, 1). The third parameter, formerly `zeta`, is now MATLAB's `pert`, still defaulting to 25. κ₁ is now 92 for n = 10 and 2.9e5 for n = 30.
  - **`forsythe(1)`** returned alpha, because the corner write landed on the diagonal. It now returns [lambda].
  - **`randsvd`, `randsym` and `randspd`** with n = 0 and a kappa wrote `sigma[0]` out of bounds under `NDEBUG`. They now return an empty matrix.
  - **`wilkinson(n)`** follows MATLAB for any n ≥ 1, so an even n gets the half-integer diagonal `abs(-(n-1)/2 : (n-1)/2)`. Under `NDEBUG` an even n used to build a wrong matrix, and n = 0 wrapped. n = 0 now throws `std::invalid_argument`, and so does an even n with an integer value type.
  - **`rosser`'s** documented eigenvalues listed 1020 twice and lacked 510 − 100√26, so they summed to 5059.9 instead of the trace 4040. The header and the docs now give the true spectrum.
  - **Reproducible random generators:** `fill_random`, `random_vector`, `random_matrix`, `randorth`, `randsvd`, `randsym` and `randspd` gain a `std::uint64_t` seed overload and a `std::mt19937_64&` overload.
    - The draws come from the raw engine stream, as in `gen_dot` and `gen_sum`, so a seed gives the same values with libstdc++, libc++ and MSVC. Each value is formed with an explicit `fma`, so the compiler's contraction setting cannot change its rounding.
    - Calls without a seed stay non-deterministic, seeded from `std::random_device`. Their values are now drawn the same portable way, not through `std::uniform_real_distribution`.
    - The square `randsvd` with a kappa takes a seed through `randsvd(n, n, kappa, mode, seed)`.
  - **`randsym` and `randspd`** are now exactly symmetric: they average A(i,j) and A(j,i) after forming Q·Λ·Qᵀ.
  - **Argument checks** now throw `std::invalid_argument` in every build. They used to be `assert`s. They cover:
    - kappa < 1 or infinite, and a mode outside 1–5 (an invalid mode used to fall back to mode 3);
    - a σ or eigenvalue list of the wrong length, and a non-positive `randspd` eigenvalue;
    - hi < lo or an infinite bound in the random fills (an infinite bound never returned);
    - `gen_dot` and `gen_sum`'s n, c < 1 and c beyond the type's range;
    - NaN endpoints in `geomspace`.
  - **Genericity:** `clement` and `kahan` call `sqrt`, `sin` and `cos` through ADL, and `test_shim_genericity` covers them.
  - **Smaller items:**
    - `testsuite::by_name` joins its path with `std::filesystem::path`.
    - The `pascal` header documents where float and double stop being exact (n = 14 and 29) and where the entries overflow (n = 67 and 516).
    - The `clement` comment now states its formula and spectrum correctly.
  - **Tests:**
    - `test_generator_properties.cpp` checks each generator's documented property against an independent computation:
      - the Clement, Rosser, Frank, Forsythe and companion eigenvalues, and the Wilkinson W21+ pair;
      - the Pascal determinant, and that Pascal, Moler, Lehmer and minij are SPD;
      - the Lehmer and minij inverses;
      - the Hilbert condition numbers, and Kahan's κ₁ against its closed-form inverse.
    - The same file tests n = 0 and n = 1 for every generator, and `float` for pascal, hilbert, kahan and clement.
    - `test_random_seed.cpp` checks that a seed reproduces exact values of the mt19937_64 stream, covers the [lo, hi) bounds, and checks the condition number in every `randsvd` mode.
    - `test_testsuite.cpp` loads all 20 catalog matrices, not 7, and checks each one's 2-norm condition number from the SVD.
    - Every fix has a test that fails on the previous code.
  - **Catalog condition numbers:** `testsuite::kappa()` is documented as the 2-norm condition number, but six entries held something else. `faires74x3` had the ∞-norm value. `steam3` and `fs_183_1` had 1-norm values. `fs_183_3` repeated `fs_183_1`'s value, and `west0167` repeated `steam1`'s (2.827e7, where the true value is 4.785e10). `rump6x6ill` had an estimate of 1e16, where the true value is 7.84e24. All six are now singular-value ratios computed in 60-digit arithmetic. The other 14 published values agree with the computed ones to 1%, and the test now holds all 20 to that.

- **Matrix Market and element-list I/O: header and entry validation, symmetric array files, complex values, the nan/inf round trip, gzip errors, PNG sizes** (#843, from the QA sweep #789).
  - **Sizes:**
    - A negative dimension (`-1 2 0`) parsed into `size_t` as 2^64-1. `mm_read` then wrapped `nrows + 1` to 0 and wrote out of bounds, and `mm_read_dense` threw `bad_alloc`. Sizes are now parsed strictly: non-negative integers, the whole token, exactly two or three per line.
    - A header `nnz` larger than the matrix can hold (`2 2 99999999999999`) used to reserve that many entries. It now throws.
    - `nrows * ncols` is checked for overflow.
    - The triplet buffer is still sized from `nnz`, but capped at what the file's size can hold, or at 2^22 entries for gzip input.
    - `mm_read_dense` checks that an array file is long enough for its declared values before allocating the result.
    - With a narrow `size_type`, a coordinate file is limited by its nnz, not by `nrows * ncols`.
  - **Banner:** all five tokens are required and checked: tag, object, format, field and symmetry. `foo matrix coordinate real general` used to be accepted, and a missing field or symmetry token defaulted to real/general.
  - **Symmetric storage:**
    - A valid `array real symmetric` file (the lower triangle by columns) used to throw "unexpected EOF". An n*n-value file under that banner was read as general. Array files with `symmetric`, `skew-symmetric` and `hermitian` symmetry are now read as the format defines them and mirrored.
    - `skew-symmetric` coordinate files are read too (they were rejected), with a stored diagonal entry rejected.
    - `hermitian` files are read and mirrored conjugated.
  - **Complex values:** `complex` files read into a `std::complex` value type. `mm_write` and `mm_write_sparse` used to write `real` whatever the value type, and streamed a complex value as `(re,im)`. They now take the banner's field from the value type (`complex`, `integer` or `real`) and write `max_digits10` digits. Char-sized integers are written as numbers. A failed write throws, also when the data was still buffered at the end.
  - **Entries:**
    - Entries beyond the header's count used to be ignored; now they throw.
    - A whitespace-only line used to throw "malformed"; now it is skipped.
    - An entry line with extra tokens, or a value with trailing characters, throws.
    - `nan` and `inf`, which the writers emit, used to be rejected on reading; they now read back.
  - **gzip:** a corrupt or truncated `.gz` stream used to read as a shorter file, because `gzgets` returning `nullptr` was taken as end of file. The reader now asks `gzerror` and throws.
  - **`read_dense` and `read_sparse`:**
    - A bad token used to stop the read and return a partial matrix; now it throws.
    - `read_dense` throws on an empty field (`1,,2`) or a row of a different length. A ragged row used to be zero-padded or truncated to row 0's width.
    - `read_sparse` throws `std::out_of_range` for an index outside the given dimensions, with the line number.
  - **`write_png`** throws for a width or height above 2^31 − 1, PNG's limit. Such a dimension used to be truncated into a wrong header.
  - **Parsing:** values are parsed with `std::from_chars` where the standard library supports it for floating point, which ignores the locale, and with `strtod` otherwise. Loading `bbmat` (1.77M nnz) takes 0.22 s instead of 0.52 s, and `rajat30` (6.18M nnz) 0.77 s instead of 1.76 s. All 35 bundled `.mtx` files read identically to before.
  - **CI:** the Linux LAPACK jobs link zlib, so the `[gzip]` tests run in CI. No job built with `MTL5_WITH_ZLIB` before.
  - **Tests:**
    - Every fix above has a test that fails on the previous code.
    - Coverage was added for CRLF, no trailing newline, 0x0/1x1/non-square/empty-row files, the array branch of `mm_read`, `mm_write` of a sparse matrix, and `mm_write_sparse` with a comment.
    - The gzip tests cover a 70 KB line, a stream missing its last 4 bytes, and `.gz` through `mm_read_dense`.
    - The `spy` tests cover `log_scale` in `spy_magnitude` and `spy_density`, `max_pixels == 0`, 1x1, non-square, float values, and `scale_index` near 2^62.
    - The PNG tests cover an unwritable path and bad channel counts.

- **CHOLMOD and SPQR bindings: lifetime, concurrent `const` solves, and SPQR's first tests** (#839, from the QA sweeps #816 and #774).
  - **Concurrent solves:** `cholmod_solver::solve()` and `spqr_solver::solve()` are `const` but wrote the solver's shared `cholmod_common`, so two threads solving on one solver raced. Each solve now runs on a `cholmod_common` of its own, which copies the solver's error and thread settings and only reads the factor (CHOLMOD) or the stored matrix (SPQR). Both classes document that a `const` solve is safe to call concurrently. The cost is one `cholmod_start` and `cholmod_finish` per solve.
  - **SPQR lifetime:** the move constructor copied the `cholmod_common` struct, so both objects finished the same workspace, a double free once a solve had filled it. The workspace is now a `unique_ptr` with a `cholmod_finish` deleter (`interface/cholmod_workspace.hpp`, shared with CHOLMOD). `spqr_solver` gains a move assignment, frees its matrix if the copy throws, rejects `m`, `n` or `nnz` above `INT_MAX` with `std::length_error`, and throws `std::logic_error` from a moved-from `solve()`.
  - **CHOLMOD:** a failed `cholmod_start` throws instead of being ignored. A moved-from solver reports sizes 0. The comment on `factorize(A)` now says what happens: a different pattern is refused with the old factor intact, while a failed numeric factorization leaves the solver unfactored until a `factorize()` succeeds.
  - **Orientation:** the CRS-to-CCS copies are correct as written, because `compressed2D` is row-major only (a `static_assert`). The comments now say so.
  - **Build:** `MTL5_WITH_SUITESPARSE_SPQR` links CHOLMOD too, since `spqr.hpp` calls `cholmod_*` itself. The Linux LAPACK CI jobs turn SPQR on, so `iface_test_spqr` runs against the real library and sparse `qr_solve_dispatch` goes through SPQR.
  - **Tests:** new `test_spqr.cpp` covers a non-symmetric square solve, least squares (checked through the normal equations), argument and size checks, move construction and assignment, and concurrent solves. `test_cholmod.cpp` adds a refactorize with the same column counts but different rows, an indefinite refactorize followed by a good one, a non-square `analyze()`, moved-from sizes, and concurrent solves. The leak and double-free cases fail only under AddressSanitizer, and their comments say so. The concurrency tests check answers only: the old race was inside the uninstrumented SuiteSparse, where ThreadSanitizer cannot see it.

- **Foundations fixes from the QA sweep #816** (#838).
  - `functor::scalar::abs` and `signum` compile for unsigned types; `signum(NaN)` is NaN, not 0.
  - The `max` and `min` identities are `-inf` and `+inf` for types with infinities. They were `lowest()` and `max()`, so a max over `-inf` values gave `lowest()`.
  - `magnitude_t` and `is_complex_v` ignore cv-qualifiers.
  - The `Magnitude` concept finds `abs` through `std` and ADL; `Magnitude<double>` had held only through C's `::abs(int)`.
  - `aligned_allocator` and `allocate_aligned` reject an `n` whose `n * sizeof(T)` overflows, with `std::bad_array_new_length`.
  - `f_index`'s precondition (index 0 is out of range) is documented.
  - Tests: the 26 untested scalar functors; `cabs1`, `structure_tol`, `same_object`, `expr_store_t`, `c_index`/`f_index`, `transposed_orientation`; the `LinearOperator`, `Preconditioner`, `FieldVector`, `NdArray` and `MutableNdArray` concepts.

- **`mult(A, x, y)` with `y` sharing storage with `x` or `A`, the column-major `gemv` tail, and the `cache_info` sysfs scan** (#840, from the QA sweep #816).
  - **Aliasing:** every kernel writes `y` while still reading its inputs, and the column-major `gemv` zeroes `y` first. A `y` that is the same vector as `x`, or a vector over part of `x`'s or `A`'s buffer, gave wrong results under `NDEBUG`; a debug-only `assert` caught only the same object. `mult` now checks the address ranges (`detail::storage_overlaps`, which also sees a `compressed2D`'s value array and the matrix behind a view) in every build and computes through a temporary, still writing `y`'s own buffer. The transposed-`compressed2D` overload does the same.
  - **The column-major `gemv` tail:** the last `m mod W` rows used a separate multiply and add while the SIMD rows used FMA, so a row's rounding depended on where it fell. The tail now uses `simd::scalar_fma`, the batch's own `fma`. Every row gets the same chain, as the kernel's comment claimed. This changes the tail rows' last bit where the batch `fma` fuses (Highway builds with FMA).
  - **`cache_info`:** the Linux sysfs walk examined each shared cache once per CPU that lists it and recounted its cores each time: O(cpus² · files), about 140k reads for one L3 shared by 256 threads. Each cache instance is now examined once and each `shared_cpu_list` counted once, with the same result. The walk takes its reader as a parameter, and a test runs it on a synthetic 256-CPU tree.
  - **Interleave cap:** `interface::interleave_cap(measured, registers)` is tested for 8, 16 and 32 registers. The docs now say that targets other than x86-64 and AArch64 get 4 (the measured 6, capped), where they said 6.

- **`sparse_vector` and `strided_vector_ref` fixes** (#830, from the QA sweep #767).
  - **Index checks:** `sparse_vector::insert` and `operator[]` check the index in every build (the #825/#826 policy, per insert since there is no finalize step); a release build used to store index 10 in a size-3 vector. A signed `size_type` rejects negatives. `exists()` returns false outside the vector.
  - **`-fno-exceptions`:** `sparse_vector` threw directly and did not compile there; it uses `detail::throw_or_abort`, and the no-exceptions test builds it.
  - **`crop`:** takes a magnitude threshold, so `std::complex` values compile; keeps NaN entries instead of dropping them; compacts in place. `reserve(nnz)` is new.
  - **`strided_vector_ref`:** the iterator is a base pointer and an index, so `end()` of a column of a row-major matrix no longer forms a pointer beyond one past the end, and stride 0 has a defined distance. An empty `sub_vector` at the end keeps the base pointer.
  - **CI:** the publish step checks that a repeat publish leaves `systems.md` and the card page byte for byte. It also checks `DRY_RUN`, a blank or different card cell, an older session, and the warning for a `systems.md` without a card column.

- **Assigning to a vector or matrix over an external buffer detached it, leaving the buffer unchanged** (#829, from the QA sweeps #767 and #816). `double buf[3]; dense_vector<double> v(3, buf); v = w;` gave `v` a private copy, and `bd.block(0) = X` on a `block_diagonal2D` had no effect.
  - **Copy and move assignment write through** an `external` or `view` `contiguous_memory_block` of the same size, so `dense_vector`, `dense2D` and `block_diagonal2D::block(k)` keep writing the caller's buffer, as expression assignment already did.
  - **Another size throws `std::domain_error`** for copy and expression assignment, instead of detaching. Move assignment is `noexcept`, so it asserts. `change_dim` and `realloc`, explicit resizes, still detach.
  - **`ndarray` views:** assignment writes the viewed elements through the view's strides, with a shape check, and reads an overlapping source in full first. Copying a strided view (a slice or a transpose) now copies its elements; it copied the raw memory from the view's base pointer, reading past the end for a slice.
  - **Fixed-size heap vectors and matrices** always have storage: default-constructed and moved-from ones held a null pointer behind a nonzero `size()`. A moved-from fixed-size `dense2D`, on the stack or the heap, also kept a leading dimension of 0, so every row read row 0.
  - **Overlap:** two non-owning blocks over overlapping parts of one buffer copy in a safe direction. `a = a.transpose()` on an owning `ndarray` copies the view out before releasing the storage it points into, and a view assigned from an array it shares memory with reads the source in full first. A moved-from `ndarray` is empty.
  - **`dense_vector(n, 0)`** fills with zeros; it was ambiguous with the external-pointer constructor, which now takes exactly `Value*`. **`vec::fill(v, 0)`** compiles for a `double` vector. `dense_vector` has `owns_memory()`, like `dense2D`.
  - Tests for `contiguous_memory_block` assignment, `dense_vector`, `dense2D`, `block_diagonal2D` and `ndarray` views, and a new `tests/unit/vec/test_vec_expr.cpp` for the vector expression templates.

- **Sparse construction: a second inserter kept only its own entries, insertion indices went unchecked, and `coordinate2D` summed duplicates in an arbitrary order** (#825, from the QA sweep #740).
  - **`compressed2D_inserter` amends the matrix, as MTL4's does.** The matrix's entries are loaded at construction, so inserting at an existing position applies the updater (`update_store` replaces, `update_plus` adds) and every other entry is kept. A second inserter used to rebuild the matrix from its own entries: after inserting (0,0) and (1,1), a second inserter setting (2,2) left `nnz == 1`. No caller in the library, examples or benchmarks reuses a filled matrix; `make_empty()` or `change_dim()` refills from scratch.
  - **Indices are checked in every build** (the #825/#826 "check once" policy), throwing `std::out_of_range`. A negative index of a signed `Parameters::size_type` is rejected too.
    - `coordinate2D::compress()` checks every entry, an O(nnz) pass per matrix. Under `NDEBUG` a bad row was a heap write past `starts`, and a bad column was stored. `insert()` no longer asserts, so the check is the same in every build.
    - `compressed2D_inserter` checks `ins[r]` and `ins[r][c]` as they are used, one comparison per index. That is the exception to "once per matrix": the row indexes the slot arrays immediately, and the final merge runs in the destructor, which cannot throw. The column was not checked at all.
  - **`coordinate2D` sums duplicates in insertion order:** `sort()` and `compress()` use `std::stable_sort`, so the result is reproducible for rounding-sensitive values. `compress()` after `sort()` no longer copies and re-sorts.
  - **The inserter's merge** reserves each row's own entry count and reuses one buffer. It reserved the whole overflow map's size for every row. An insert skips the overflow map lookup while the map is empty.
  - **`benchmarks/check_coverage.sh` matches manifest targets on a name boundary:** `krylov/gmres30` still passed after its entry was renamed. A trailing `*` asks for a family, as `krylov/idr_s*` now does.
  - **Not changed:** the sweep's claim that the f32 `gemm` and `trsm` platform checks pass an all-zero result does not hold. `tol<float>(512)` is 2.45e-4, not 0.245, and a zero C fails the Freivalds check by 27× at n = 512 (error 0.0066) and 10× at n = 1024.
  - **Tests:** `test_inserter` (new) covers reinsertion with both updaters, the overflow map, `slot_size` 0, 0-row and 0-column matrices and the index checks. `test_coordinate2D` covers `compress()` on empty matrices and rows, duplicate order and the index check; `test_ell_matrix` the width-0, non-square and 3-argument cases. `test_batch` adds value-level load and store for all four lane types, `load_widen` and `convert`, which the fixed-length SVE lanes run.

- **Structured matrices and views** (#826, from the QA sweep #740). Construction-time index checks now run once per object, in every build: that is the policy decided for #825 and #826. Element access keeps `bounds_checking`.
  - **`permutation_matrix<double> P({0})` was a 0×0 matrix**, and `P({2})` the 2×2 identity: `{0}` chose the size constructor. A braced list is now the permutation, through an `std::initializer_list` constructor; `P(n)` is still the identity.
  - **Every permutation is validated at construction:** a duplicate or out-of-range entry throws `std::invalid_argument`. It made `inverse()` and `P * x` index out of bounds. `swap_rows` checks its rows under `bounds_checking`.
  - **`hermitian_view` requires a square matrix:** for a 3×2 A, `H(2,0)` read `A(0,2)`. The diagonal is returned as stored, which is exact for a Hermitian matrix, and that is now documented.
  - **`map_view` checks its map entries at construction,** and `(r, c)` under `bounds_checking`. Repeated entries are allowed.
  - **Block `mult` summed in float for a double `y`:** the SIMD branch tested only `x`. A float `x` into a double `y` now sums in double, as a non-contiguous `x` already did.
  - **`block_diagonal2D`:**
    - **`block(k)` no longer exposes the block itself:** the non-const overload returns a `dense2D` over the block's storage. `change_dim` on the old reference left the offsets and the total shape stale. Writing its elements writes the block. A resize to another element count detaches it; a reshape to the same count still writes the block, in the new layout. `set_block(k, B)` replaces a block of any shape. Every stored block owns its storage: a `block()` view passed to `set_block`, `add_block` or the vector constructor is copied, where `set_block(k, bd.block(k))` would have freed the buffer the view points into. The new `dense2D::owns_memory()` tells them apart.
    - **`add_block` is O(1)** (it was O(n) per call), and `operator()` finds the block by binary search instead of scanning.
  - **`mxint8` and `mxfp4::decode_element` assert `j < 32`.** For `mxint8`, a larger `j` read past the block.
  - **Not changed:**
    - `std::common_type_t` in the `permutation_matrix` and `block_diagonal2D` products works for same-type posits and LNS, and mixed types follow `mult`'s rule, as for #824.
    - `P * A` already existed for a dense2D A, in `operation/reorder.hpp`. The header now says so.
  - **Tests:** `test_permutation_matrix`, `test_block_diagonal2D`, `test_matrix_views`, `test_triangular_views` and `test_block_matrix_view` cover the cases the sweep listed. The float-x/double-y test fails before the fix. `death_test_mat_index_asserts` covers `block_matrix_view::row` and `decode_element`.

- **`dense2D` assignment from an expression that reads the target elsewhere, ragged initializer lists, and the generic matrix product** (#824, from the QA sweep #740).
  - **`A = A + trans(A)` gave a wrong answer**, and was a data race under threads. `operator=(expr)`, `+=` and `-=` wrote element (r, c) while the expression still read A's other elements. For `{{1,2,3},{4,5,6},{7,8,9}}`, A(1,0) came out 10 where 6 is right.
    - **The fix:** an assignment now goes through a temporary when its expression reads the target through a view or a lazy product, or reads a matrix whose storage overlaps it (`mat/expr/expr_alias.hpp`).
    - **Unchanged:** element-wise use of the target (`A = A + B`, `A = 2*A - A`) and unaliased dense assignments still evaluate in place. An expression with a sparse, block or other non-contiguous operand takes the temporary, since a `block_diagonal2D` can hold the target as a block. An external-pointer target keeps writing its own buffer.
  - **A ragged initializer list is rejected** with `std::invalid_argument`, through `throw_or_abort`. `dense2D<double>{{1,2},{3,4,5}}` wrote past the buffer, and a shorter row was padded with zeros.
  - **`mult` with mixed dense operand types under BLAS** (float A, double B and C) didn't compile: the `?gemm` branch didn't require one element type. Mixed operands now take the generic kernel, as on the native-fast path. And `mult(trans(S), x, y)` for a sparse S is now constrained to vectors, so `trans(S) * B` with a dense B reaches the matrix product.
  - **The generic `Matrix * Matrix` now calls `mult`.** It was its own unblocked triple loop, reading B down its columns through `operator()`. Dense float and double now get BLAS or the native-fast GEMM, and `compressed2D * dense2D` gets the CRS kernel (#550) instead of a binary search per element. Results for float and double can differ in the last bits from the old loop, as `mult`'s do.
  - **Tests:**
    - `test_dense2D.cpp`: initializer lists of every shape, expression construction and assignment, the aliased cases, compound, copy and move assignment, `checked_change_dim`, and swaps of fixed-size and external-pointer matrices.
    - The new `test_mat_operators.cpp`: the lazy product, negation and right-scalar expressions, and the products at the edges, including sparse operands.
    - `death_test_mat_expr_shape`: the expressions' shape assertions.
- **`MTL5_NATIVE_ARCH` built the Arduino Ventuno Q for baseline Armv8.0-a** (#806). GCC 13 resolves `-march=native` to nothing on that board's Cortex-A78C + A55 SoC: the driver passes no `-march` or `-mcpu` on to the compiler. Every `native-fast` build there lacked DotProd, so `mult_quad` ran Highway's emulation of `SDOT`. `gemm_quad` i8>i32 at 512³ took 23.7 ms on one core, slower than the plain i8 gemm's 16.6 ms; with the cores' features enabled it takes 3.7 ms, 72.8 GOP/s.
  - **`MTL5_NATIVE_ARCH_FLAGS`** (default `-march=native`) replaces the flags `MTL5_NATIVE_ARCH` adds. A non-default value is recorded in the build provenance, so the sidecar's `cxx_flags=` names it.
  - **A configure-time guard** on AArch64 Linux: CMake warns when the flags don't enable a feature `/proc/cpuinfo` lists (`asimddp` → DotProd, `i8mm` → I8MM). `platform.sh` repeats the warning on the console.
  - **`platform.sh --arch FLAGS`** for the `native-fast` build. The Ventuno's platform and cache-blocking profiles pass `-march=armv8.2-a+dotprod+fp16+rcpc -mtune=cortex-a78c`, the features every core lists; `-mcpu=cortex-a78c` measured within 4% but also enables PAuth, which the kernel doesn't report.
  - The issue read the boards the wrong way round: the sessions record the Ventuno as `build_isa=NEON` and the Jetson Orin as `NEON DOTPROD`. The Jetson's quad gemm, 3.9× the plain one, is the native `SDOT` path.
- **`mtl5_bench`'s `blas` variant didn't build against CHOLMOD before version 5** (#810). The CHOLMOD reference entry set `cholmod_common::nthreads_max`, which CHOLMOD 5 (SuiteSparse 7) introduced, so the build failed on the Jetson Orin, whose Ubuntu 22.04 ships CHOLMOD 3. The member is now set only where it exists; an older CHOLMOD threads only through its BLAS, which `platform.sh` already pins to the run's thread count.
- **The CHOLMOD binding: a double free on move, an indefinite matrix factored silently, and leaks when its constructor throws** (#774, for #810). `mtl::interface::cholmod_solver` had no unit test, and no CI job built it.
  - **Move:** the move constructor copied the `cholmod_common` struct, so the moved-from object and the new one both freed its workspace. The workspace now lives on the heap and moves as a pointer. Move assignment is added; a moved-from solver throws `std::logic_error` if used.
  - **Indefinite matrices:** a matrix that isn't positive definite now throws `std::runtime_error` from the factorization. On the supernodal path CHOLMOD reported it only in `Common->status`, which the binding never read. On the simplicial path it reported nothing at all: CHOLMOD's simplicial default is L D L^T, which factors an indefinite matrix with status OK. The binding now asks for L L^T (`Common->final_ll`) on both paths, which is what its documentation promised.
  - **Leaks:** if analysis or factorization threw, the constructor had started CHOLMOD but the destructor never ran. The one-call constructor now delegates to the default one, so the destructor frees the workspace, the matrix copy and the factor.
  - **Sizes:** an n or nnz above `INT_MAX` throws `std::length_error` instead of wrapping in the int32 interface.
  - **New: one phase at a time.** `analyze(A)`, `factorize()`, `factorize(A2)` for new values on the same pattern (checked in full before any value is replaced), `solve`, and `common()` for CHOLMOD's settings. `cholmod_solver(A)` and `cholmod_solve(A, x, b)` work as before. #810's reference entries time the phases separately through this.
  - **Tests and CI:** `tests/unit/interface/test_cholmod.cpp` covers simplicial and supernodal solves, indefinite input on both, refactorization and a pattern mismatch, phases out of order, move construction and assignment, size checks, and n = 0 and 1. The two OpenBLAS LAPACK jobs now install SuiteSparse and build with `-DMTL5_WITH_SUITESPARSE_CHOLMOD=ON`, so the test runs against the library.
  - SPQR's move constructor has the same double free; it is still open in #774.

- **The harness README has its sparse direct-solver section again.** #468 deleted "Sparse direct-solver scoreboards" (how to run `bench_klu`, `bench_superlu` and `bench_sparse`) but kept the link to it in the Layout section, so the link led nowhere. The section is restored as it was, with one correction: `bench_sparse` takes one matrix per `--file`, so the example now reads `--file A.mtx --file B.mtx`.
- **The benchmark preflight no longer fails on idle build processes, and it detects a running `mtl5_bench`** (#756). `preflight.ps1` matched build tools by name only, so an idle reusable MSBuild worker node failed the gate. Command-line builds leave those nodes for about 15 minutes, and Visual Studio leaves them while it is open. An open Visual Studio failed it too. On Windows, that blocked `platform.ps1` with no build running.
  - **The fix:** a matched build process counts as competing load only if it uses more than 50 ms of CPU in a one-second sample, 5% of one core. An idle one is recorded in the new sidecar key `idle_build_processes` and passes. A build that is really running still fails, since its compiler or linker is busy even while the driver waits. The sample costs a second, and only when a build process exists.
  - **`preflight.sh`** applies the same test on Linux, from `/proc/<pid>/stat`. On macOS every match still counts, and `idle_build_processes` is `unavailable`.
  - **`mtl5_bench`:** both preflights looked for `bench_*`, which the platform harness doesn't match, so a second `platform.sh` or `platform.ps1` could measure alongside a running one. `*_bench` is now matched too. Benchmarks always count, without sampling.
  - **Test:** `bench_preflight_contract` requires `idle_build_processes` from both scripts.

- **`mtl5_bench` capability cards escape `|` in table cells** (#758). Shapes such as `|v| <= 15`, from the integer entries, added two columns to their rows, so those rows' figures sat under the wrong headings. The three published cards are corrected, and `publish_platform.cmake` repairs cards written by an older binary.
- **The `mtl5_bench` card pages are on the docs site** (#758). The Ryzen 7 2700X and Xeon E5-2420 v2 pages, and the new Ryzen 9 8945HS one, weren't in `FILE_MAP`, so the site didn't build them and `systems.md`'s links to them were dead.
  - The pages are now `docs/benchmarks/<machine>-mtl5-bench.md`, each with its own title. A bare `<machine>.md` stays the written analysis page, as for the i7-12700K and the Ryzen 9.
  - `systems.md` lists both kinds in separate columns.
  - Each card page is marked preliminary, because none was measured under #737's methodology.
- **IDR(s) keeps one ω per cycle, so a larger s no longer costs more iterations** (#734). `mtl5_bench` found `itl::idr_s`'s iteration counts irregular in s: 80, 77, 101 and 59 at s = 1, 2, 4 and 8 on 128² convection–diffusion with ILU(0).
  - **The cause:** after its s initial steps, IDR(s) runs in cycles of s + 1 steps that must share one ω. That puts their residuals in the same space G_j, which is the dimension reduction (Sonneveld and van Gijzen, SISC 31, 2008, Alg. 3.1). The implementation recomputed ω at every step.
    - Unpreconditioned 128² Poisson failed to converge at four of s = 1, 2, 4, 8 and 16.
    - With ILU(0), 128² Poisson took 551, 205, 153, 932 and 253 iterations and ended at a residual of 2e-2.
  - **The fix:** ω is chosen at the first step of each cycle, and the other s steps reuse it, with dR = −A·dX. Each step still costs one product with A and one preconditioner solve.
  - **What was ruled out:** the issue's other hypotheses were measured over 20 seeds for P and s = 1–16, on convection–diffusion and Poisson, with and without ILU(0). With ω fixed per cycle, the median falls with s on every problem, and the spread across seeds is 5–15%. Orthonormalizing P, or the κ = 0.7 ω safeguard, moved the medians by at most about 6%, so neither was adopted. The fixed seed stays, so runs are reproducible.
  - **Results:** all 40 runs (32² and 128², s = 1–16, four problems) converge to a true residual ≤ 1e-8.
    - The `mtl5_bench` entries now take 28, 24, 23 and 23 iterations (small) and 71, 63, 59 and 54 (medium) at s = 1, 2, 4 and 8.
    - Unpreconditioned 128² Poisson takes 374, 327, 327, 324 and 330 iterations for s = 1, 2, 4, 8 and 16.
  - **Test:** `test_idr_s` runs s = 1, 2, 4, 8 on convection–diffusion, with and without ILU(0), and on unpreconditioned Poisson. Each s must reach a true residual within 10× rtol, s = 8 must not exceed s = 1, and no s may exceed the best smaller s by more than 10%. Against the old header, the Poisson case fails: 245, 198, 214 and 735 iterations.

- **TFQMR converges on unsymmetric systems, and its reported convergence is the true residual's** (#731). `itl::tfqmr` stalled at a 5–9% residual on a mild 2D convection–diffusion matrix with any preconditioner, where BiCGSTAB converged in 13–60 iterations. On SPD matrices it took up to 16× BiCGSTAB's iterations.
  - **The cause:** each iteration's two half-steps need two search vectors, u_m and u_{m+1} = u_m − α·v_m, and the next pair starts from u_{m+2} = w + β·u_{m+1} (Freund 1993; Saad, Algorithm 7.8). The implementation had no u recurrence, so w stood in for both vectors. Both unit tests used symmetric matrices, so nothing caught it.
  - **The fix:** the u recurrence is restored, with u kept preconditioned (right preconditioning, `y = M⁻¹u`). The cost per iteration is unchanged: two products with A and two preconditioner solves.
  - **The true residual:** TFQMR tests the quasi-residual τ. Without a preconditioner, the updated residual drifts from b − A·x by rounding, and the true residual stalls near 2·10⁻⁷ on the 32×32 problem, as CGS's does. When τ converges, the solver now recomputes b − A·x and restarts from the current x if that hasn't converged, as MATLAB's `tfqmr` does. A reported convergence is now real, down to rtol 1e-14. The check costs one product with A, plus a solve per restart.
  - **Results** (32×32, rtol 1e-8):
    - Convection–diffusion: 113 iterations unpreconditioned against BiCGSTAB's 60, true residual 9.4e-9. With ILU(0), 16 against 14. Before the fix, it failed after 3000 iterations with either preconditioner.
    - Poisson: 83 iterations against 69 unpreconditioned, and 23 against 24 with ILU(0). Before the fix, it took 3000 and 205.
  - **Tests:** `test_tfqmr` adds convection–diffusion with the identity, diagonal and ILU(0) preconditioners, and Poisson. Each checks the true residual and caps the iteration count at 3× BiCGSTAB's. It also adds a tolerance sweep that checks the reported convergence is real, the `Accumulator` path, and an iteration-limit case. The "non-symmetric" 3×3 test is now nonsymmetric. The `mtl5_bench` `tfqmr+ilu0` entry is back on convection–diffusion.

- **`<mtl/mtl.hpp>` compiles with BLAS and SuperLU both enabled** (#725). SuperLU's `slu_ddefs.h` declares its own `extern "C"` prototypes for the BLAS routines it calls. Their signatures differ from MTL5's const-correct ones in `interface/blas.hpp`, and between SuperLU versions: `int` returns in 5.x, `void` with non-const pointers in 7.x. Any translation unit holding both headers failed with "conflicting declaration of C function": the umbrella header, or `interface/superlu.hpp` next to any operation that dispatches to BLAS.
  - **The fix:** `superlu.hpp` renames the double-precision BLAS names while SuperLU's header is parsed, so SuperLU's prototypes declare names nothing references, then removes the macros. SuperLU's calls are made inside the compiled `libsuperlu`, so which BLAS it links against is unchanged. A name that `slu_Cnames.h` already maps, for a Fortran convention other than the trailing underscore, is left alone.
  - **Test:** `iface_test_superlu_blas` includes the umbrella header and calls a SuperLU solve, dgemm, dgemv and ddot in one translation unit. It checks that no renaming macro leaks. The OpenBLAS entries of the CI LAPACK lane (Ubuntu 24.04, GCC 13 and Clang 18) now link SuperLU, so the suite is built in that configuration.

- **`mtl5_bench` charges symv for one triangle of A, not all of it, and flags results far above their roofline** (#743). The `blas2/symv` entry counted n² elements of A, but every symv path reads only the stored triangle: BLAS `?symv`, and the generic single pass since #724. So BLAS symv showed 184–203% of the DRAM roofline on an i7-12700K.
  - **The fix:** the byte model is `0.5·n² + 2n` elements, as `trmv` and `trsv` already use. BLAS symv now reads 97%.
  - **The guard:** a bandwidth-bound result that is not cache-resident and exceeds 150% of its roofline is marked `!` in the console and card output, and `suspect_model` in the JSON. It is a warning, not a failed check. It is not raised for compute-bound results, or when the cache size is unknown. The threshold leaves room for tuned kernels beating the measured ceilings, and for noise in the bandwidth probe: axpy read 120% and 137% in two `--class medium` runs on the same machine. A byte model that counts a triangle as the full matrix still reads about 200%.
  - **What changes:** symv `%roof` and `GB/s` figures from earlier runs are twice what this build reports for the same speed, so they aren't comparable. No other entry's model changed.

- **Three generic-type defects found by the new `native_shim` test type** (#703). Each one broke a user-defined number type that has no implicit conversions to or from the built-in types:
  - **The symmetric eigensolvers compared `delta >= 0`**, an int. `eigenvalue_symmetric` and `eigen_symmetric` did not compile for such a type. They now compare with `math::zero<real_t>()`.
  - **The property predicates defaulted `tol` to an int literal** (`tol = 0`, or the sentinel `-1`). This affected 22 functions in `matrix_properties.hpp`, `factorization_properties.hpp`, `vector_properties.hpp`, `spectral_properties.hpp` and `tensor/properties.hpp`, so a call that relied on the default did not compile. The default is now `magnitude_t<T>(0)` or `magnitude_t<T>(-1)`.
  - **`has_nan`, `has_inf` and `is_finite` treated every custom real type as finite and never NaN.** A posit NaR or an lns NaN went unseen even when the type provides `isnan`. The classification now uses the type's own `isfinite`, `isnan` and `isinf` when ADL finds them, and only falls back to "finite" for a type without them.

- **`mult` asserts in debug builds that its output does not alias an input** (#696). `mult(A, B, C)` and `mult(A, x, y)` overwrite C (or y) while still reading the inputs, so `mult(A, B, A)` or `mult(A, x, x)` silently gave a wrong result. The precondition was documented but not checked.
  - **The fix:** the public `mult` overloads (dense, sparse transposed, block matrix) and `mult_quad` `assert` that the output is not the same object as an input. Release builds are unchanged.
  - **Limits:** the check compares object addresses, so it does not see a view of the output, such as `mult(trans(C), B, C)`.
- **The BLAS Level 2 calls pass a valid leading dimension for an empty matrix, and `mult(A, x, y)` sets y to zero when A has no columns** (#693). BLAS requires `lda >= max(1, rows)`. The gemv dispatch in `mult`, and `ger`, `symv`, `trmv` and `trsv`, passed 0 for an empty matrix, so BLAS reported an illegal parameter through XERBLA and returned; other BLAS libraries may abort. gemv also returns without touching y when a dimension is 0, so `mult` on a `3x0` A left y's old values instead of making it 0, as the generic path does.
  - **The fix:** every one of these calls is skipped for an empty matrix, and `mult` then sets y to zero. The leading dimension is also clamped to at least 1, as the Level 3 dispatches already do.
  - **What changes:** nothing for a non-empty matrix, and nothing without BLAS.
- **`syrk`, `syr2k`, `symv`, `symm` and `trmm` follow the BLAS alpha/beta convention on every path; `symv` and `symm` read only A's lower triangle** (#692). BLAS defines `beta == 0` to mean C (or y) is not read, so it may hold NaN or uninitialized values, and `alpha == 0` to mean A and B (or x) are not read. The generic paths computed `alpha*sum + beta*C` regardless, so a NaN in C survived `beta == 0`, since `0 * NaN` is NaN, while `gemmt` and the BLAS paths gave the right result. `trmm`, which has no beta, kept a NaN in A or B under `alpha == 0`. The generic `symv` and `symm` also read A's full matrix, while BLAS reads only the lower triangle, so for a non-symmetric A the two paths gave different results.
  - **The fix:** each element is computed as `gemmt` computes it. When alpha is zero it is `beta*C`, or zero when beta is zero too. Otherwise it is `alpha*sum`, plus `beta*C` only when beta is nonzero. `trmm` with `alpha == 0` sets B to zero. On the generic and accumulator paths, `symv` and `symm` take A(i,j) above the diagonal from A(j,i).
  - **What changes:** results for a nonzero alpha and beta are unchanged. With `beta == 0` and a finite C they are unchanged too. For a symmetric A, `symv` and `symm` are unchanged. A caller that stored only the upper triangle of A, and relied on the generic path reading it, now gets the lower triangle's values, as a BLAS build always gave.
  - **Test:** `test_blas_alpha_beta_zero` runs each routine on the generic path, the column-major path (BLAS in a BLAS build) and the accumulator path. It covers C or y filled with NaN at `beta == 0`, A and B filled with NaN at `alpha == 0`, both at once, and a NaN-filled upper triangle for `symv` and `symm`. Against the old headers every path fails.

- **`kron` takes its value type from both operands, so a mixed-type product is no longer narrowed** (#694). The result's value type was A's alone, so `kron(dense2D<int>{2}, dense2D<double>{0.25})` gave `0`, and `kron` of a `double` matrix with a `std::complex<double>` one did not compile.
  - **The fix:** the value type is `std::common_type_t` of the two value types, as in `dot`, `axpy` and the other mixed-type operations.
  - **What changes:** nothing when both operands have the same value type. For example, `int8_t (x) int8_t` stays `int8_t`, although `int8_t * int8_t` is `int`. A pair of custom types with no `std::common_type` keeps A's value type, as before, rather than failing to compile.
  - **Test:** `test_kron` covers `int (x) double` in both orders, `float (x) double`, `double (x) complex<double>`, same-type `double` and `int8_t`, and the no-common-type fallback. Against the old header, the new cases do not compile.

- **Scaled `project_onto` and `embed_into` saturate correctly between integers of different signedness** (#691). `detail::saturating_cast` cast the target's limits to the source type before comparing, and those limits wrap when the signedness differs. So `project_onto<int32_t>(dense_vector<uint32_t>{5, 100}, uint32_t{1})` gave `INT32_MIN` for both elements, and `embed_into<uint32_t>(dense_vector<int16_t>{5, 7}, 1)` gave `UINT32_MAX`.
  - **The fix:** the comparison is by value, with `std::cmp_less` and `std::cmp_greater`. Both sides are first widened to `long long` or `unsigned long long`, since those functions reject `bool` and the character types. Widening between signed types was broken the same way: `static_cast<int>(LLONG_MAX)` is -1, so `embed_into<long long>` of an `int` vector clamped every positive value to `LLONG_MAX` and every negative one to `LLONG_MIN`. That is fixed too. Same-signedness narrowing, unsigned widening and floating-point conversions are unchanged.
  - **Test:** `test_projection` covers unsigned to signed and signed to unsigned at both ends of the range, equal-width (uint32 to int32), narrowing (int64 to uint16, uint64 to int8), integer scale factors, widening between signed types, and `char` targets. Against the old header, 5 of its 26 test cases fail.

- **`two_norm` and `frobenius_norm` no longer overflow or underflow; the max-based norms propagate NaN** (#690). The default path summed unscaled squares, so `two_norm` of `dense_vector<float>{1e20f, 1e20f}` was `inf` and of `dense_vector<double>{1e-200, 1e-200}` was `0`, while a BLAS build, whose `nrm2` scales, gave the right answer. `infinity_norm` and the matrix `one_norm` and `infinity_norm` kept the maximum with `a > result`, which skips a NaN, so `infinity_norm({1, NaN, 2})` was `2` although `one_norm` of the same vector was NaN.
  - **The fix:** the plain sum stays the fast path. A second pass runs when that sum reaches `max()`, either infinite or saturated as a posit saturates, or falls below `min()/epsilon()`, where the small squares may have underflowed. It sums the squares scaled by a power of two near `max|a|`. A vector whose norm genuinely overflows is still `inf`, and one containing an `inf` is `inf`. The max-based norms return NaN when any element, column sum or row sum is NaN.
  - **Custom number types are rescaled too:** `frexp`, `ldexp` and `sqrt` are found by ADL, with the `std` versions brought in by using-declarations. A number library's own functions are used, for example for lns, fixpnt, posit or takum. A type takes the rescan when it has those three functions and a `std::numeric_limits` specialization.
  - **What changes:** nothing for an ordinary input: it never rescans, so its result is bit-identical to before. A type without `frexp`, `ldexp`, `sqrt` or `std::numeric_limits` keeps the plain sum. Integer norms keep their wrapping semantics. A magnitude type without `!=` keeps the plain maximum. The explicit-`Accumulator` overloads are unchanged.
  - **Test:** `test_norms` covers:
    - values near the float and double overflow and underflow thresholds;
    - subnormals, and zero and `inf` vectors;
    - the generic loop, through `std::complex<double>`;
    - a user-defined real type that is rescaled only through its own `frexp` and `ldexp`;
    - a magnitude type without equality;
    - NaN in every position for every norm.

    It passes in a BLAS build too. Against the old header, 7 of the 22 test cases in the first version of this change fail.

### Changed

- **BREAKING: an owning `dense_vector` or `dense2D` is constructed from a read-only view only explicitly** (issue 855, from QA sweep #848). The converting constructors from `vec::const_vector_view` and `mat::const_matrix_view` are `explicit`. Implicit, they let a view passed to a by-value `dense_vector` or `dense2D` parameter deep-copy with nothing at the call site to show it.
  - **What no longer compiles:** copy-initialization, `vec::dense_vector<double> v = view;`, and passing a view where an owning vector or matrix is taken by value.
  - **Migrating:** write the copy out: `vec::dense_vector<double> v(view);`, `f(vec::dense_vector<double>(view))`, or `mat::dense2D<double> M(view);`. Code that only reads should take the view, or `const dense_vector<V, P>&` with the view's parameters, and copy nothing.

- **BREAKING: `Scalar` requires `std::numeric_limits` on the element type's magnitude type** (#838, from the QA sweep #816). `Scalar<T>` now includes `HasNumericLimits<T>`, which is `std::numeric_limits<magnitude_t<T>>::is_specialized`. It applies to the magnitude type because the standard has no `numeric_limits<std::complex<T>>`, so `std::complex<T>` qualifies through `T`.
  - **Why:** one source for a type's precision and range, instead of per-algorithm fallbacks that disagreed. A type without limits used to get a measured epsilon in `expm`, `schur`, `sylvester` and `eigen_symmetric`; an exact comparison in the `ldlt`/`cholesky` structure guards (`structure_tol`), which then rejected matrices symmetric only to rounding; no scaling in `sylvester` and `svd`; and a zero identity for `min`/`max`. Those paths are removed: `machine_epsilon` and `structure_tol` read `numeric_limits`, and the eight `is_specialized` branches are gone.
  - **Migrating:** a custom number type specializes `std::numeric_limits`, as every Universal number system does. The one Universal scalar type without it, `unum2`, is stillwater-sc/universal#2075. The tests' class stand-ins use the new `tests/support/mtl5_test/limits_of.hpp`.

- **The docs site's Benchmarking section keeps the capability cards apart from the analyses** (#799, step 1). The generated cards and the written analyses were listed together in alphabetical order, so the i7-12700K analysis sat next to its card with nothing to tell them apart.
  - **Where the cards are:** they moved from `docs/benchmarks/<machine>-mtl5-bench.md` to `docs/benchmarks/cards/<machine>.md`.
    - The site serves them at `/benchmarks/cards/<machine>/`.
    - The old `/benchmarks/<machine>-mtl5-bench/` URLs redirect there.
    - `publish_platform.cmake`, the CI publish test and `systems.md`'s card links follow the new path.
  - **The sidebar order:**
    1. the harness overview and the systems page;
    2. the cross-machine analyses;
    3. the per-machine analyses;
    4. the cards, in a collapsed group.

    A new page in `docs/benchmarks/` needs a sidebar entry in `docs-site/astro.config.mjs`. A newly published card doesn't: it appears in its group automatically.
- **Capability card pages compare their runs side by side** (#799, step 2). A card page held one section per run, six on most machines, each with an entry table of about 110 rows, so comparing native with blas, or one thread with all of them, meant scrolling between sections. `publish_platform.cmake` now adds an "Across the runs" section after the provenance table:
  - each area's median %roof, one column per run;
  - each entry's median time in every run, with the fastest run in bold.

  Each run's full entry table is folded into a `<details>` block, so the page opens on the comparison. The site's sidebar lists each card by its machine name. All seven cards are regenerated from their published sessions; only the new sections and the `<details>` markers change.
- **`systems.md` is the machine registry again** (#799, step 3). It had grown to 1,114 lines, about 700 of them analyses. It now keeps each machine's hardware, caches, vendor libraries, blocking and pinning policy, and links to the analyses that moved to their own pages:
  - `docs/benchmarks/cache-blocking-ab.md`: the #430 four-machine result, the i7-12700K, Jetson Orin and Arduino Ventuno Q sessions, and how to run the A/B on a new machine;
  - `docs/benchmarks/register-tile-sweep.md`: the #643 sweeps on the Ryzen 9 8945HS and the Ventuno Q;
  - `docs/benchmarks/run-contract.md`: the run contract and the backend methodology;
  - the i7-12700K analysis, `docs/benchmarks/i7-12700k.md`: the #640 vendor-BLAS-in-a-region test and the #636 pool latency. Both were measured only on the i7.

  The text moved unchanged, apart from new section titles and three cross-references that pointed "above". The links into the moved sections, and the "run contract in systems.md" pointers in `run_sweeps.sh`, `run_scaling.sh` and the README, follow them. "Adding a system" now describes publishing a card and adding an analysis page to the sidebar.
- **The per-machine analyses cover the #737 platform sessions, and the Jetson Orin and Ventuno Q have one** (#799, step 4). Each figure comes from the machine's two published sessions, and each repeatability figure from `benchmarks/compare_sessions.py` on that pair.
  - **New `docs/benchmarks/jetson-orin.md`:**
    - 25 W with `jetson_clocks`; 96.5% of entries within ±5% between the sessions;
    - native-fast GEMM at 60% of peak and 64% of OpenBLAS on one core; one core reaches 16 of the module's 35 GB/s;
    - the interleave widths, #795 under GCC 11, and the bimodal 6-thread integer gemm (#785).
  - **New `docs/benchmarks/arduino-ventuno-q.md`:**
    - the four A78C cores; 93.0% repeatability; one core saturates memory;
    - native-fast GEMM at 57% of peak, scaling 3.6× on four cores;
    - GCC against Clang: Clang's W = 4 is fastest in every kernel, and GCC's f32 `trmv` and forward substitution stay 1.45–1.48× behind it even at #798's W = 2.
  - **`i7-12700k.md` and `ryzen-9-8945hs.md`:** a dated "Platform benchmark (#737)" section each, with the provenance table extended to it and to the threading measurements. On the i7 (91.3% repeatability), native-fast GEMM at 512³ is at 98% of OpenBLAS on one core, which reproduces the #82 parity in a second benchmark.
  - **Correction on the Ryzen 9 8945HS (87.1%):** the page said that under MSVC "only Highway's dispatched kernels target AVX2/AVX-512". MTL5 doesn't use Highway's run-time dispatch, and the sidecars record native-fast's target as `SSE2`, so the missing `/arch` flag is the leading explanation of the #82 gate failure, pending an MSVC measurement with `/arch`. The caveat is corrected in place.
  - **Open observations, recorded on the pages, each with a tracking issue:**
    - Column-major `gemv` in native-fast is 2.2–5.0× slower than the generic build on all four machines (#804).
    - The Ventuno's threaded LU is 4.4× slower on four cores than on one (#805).
    - The Ventuno's `SDOT` quad integer gemm is slower than its plain i8 gemm (#806).
  - **`systems.md`:** the Results column links the two new pages, and the Jetson section notes that the #737 sessions use 25 W rather than the 15 W of the #430 run. The Xeon E5-2420 v2, Ryzen 7 8845HS and Ryzen 7 2700X stay card-only for now.
- **Behaviour change for BLAS builds: Level 1 no longer calls the vendor** (#754). With `MTL5_HAS_BLAS`, `dot`, `two_norm`, `axpy` and `scale` on dense float/double vectors called `?dot`, `?nrm2`, `?axpy` and `?scal` at any length. They now take MTL5's own SIMD loops, as a build without BLAS does. Level 2 and Level 3 still dispatch, and `interface::blas::` keeps the Level 1 wrappers for a direct call.
  - **Why:** OpenBLAS splits `ddot` and `daxpy` across its process-wide thread team above a few thousand elements. On a machine with busy cores, each call then waits 3–6 ms for the team, about 1,000× the work at n = 16,384 (OpenBLAS 0.3.32, i7-12700K, 3 cores busy). On an idle machine the team costs nothing, so the slowdown appeared only on shared workstations and CI runners. A Krylov iteration makes several such calls, and `mtl5_bench --class medium --filter krylov` in a BLAS build ran 17–123× slower than without BLAS under that load. For example, `bicgstab+ilu0` took 378 ms and `gmres30+ilu0` 3,672 ms. With this change the BLAS build matches the native one within 0.3% on all 13 entries: 12.8 ms and 29.8 ms.
  - **What changes:** in a BLAS build, results of `dot` and `two_norm` can differ in the last bits, since they now use MTL5's summation order instead of the vendor's. `axpy` now rounds as a build without BLAS does. A large `ddot` on an idle machine loses OpenBLAS's threading: 208 µs single-threaded against 54 µs on 20 threads at n = 10⁶. With `MTL5_NUM_THREADS` > 1, MTL5's loops split across its own pool above 65,536 elements.
  - **Recorded:** `mtl5_bench` writes `probes.blas_vendor` and `probes.blas_vendor_threads` into its JSON (`blas_vendor=` and `blas_vendor_threads=` in the sidecar), and prints `<vendor>_threads=` in its header line.
  - **Docs:** `docs/algorithms/on-node-threading.md`, "Level 1 never calls the vendor".
  - **Test:** `iface_test_blas_dispatch` requires each of the four routines to give exactly the bits of its `simd::` loop at n = 20,000. Against the old dispatch, it fails in the OpenBLAS build.
- **A PR that only publishes benchmark data no longer runs the build matrix** (#761). `ci.yml` and `regression.yml` now ignore `benchmarks/data/**`, which no build or test reads. The sidecar check (#477) moved from `ci.yml` into a new `bench-data.yml`, which runs when `benchmarks/data/`, `check_sidecars.sh` or the workflow itself changes. A session published with `publish_platform.cmake` (data, card page, `FILE_MAP` entry) now runs that check and the docs build. The benchmark sources elsewhere under `benchmarks/` still run full CI.
- **BREAKING: `trans` and the other view factories reject a temporary at compile time** (#695). Every view in `mat/view/` holds a reference to its matrix, and the factories took `const M&`, so `auto t = trans(A * B);` compiled and `t` read freed memory once the product was destroyed.
  - **The fix:** `trans`, `upper`, `lower`, `strict_upper`, `strict_lower`, `triu`, `tril`, `banded`, `hermitian` and `mapped` each have a deleted `const M&&` overload, which an rvalue prefers over `const M&`.
  - **What changes:** a view of a temporary no longer compiles, including one used within a single expression, such as `mult(trans(A * B), x, y)`, and an inline view of a view, such as `trans(upper(A))`. Name the matrix or the inner view first. Views of named matrices are unchanged.

### Performance

- **Native-fast `syrk` and `syr2k`, and the row-major `symv`** (#236). Figures are f64 on the i7-12700K, one thread.
  - **`syrk` and `syr2k`:** in the `MTL5_NATIVE_FAST_GEMM` build without BLAS, above 64 rows, `syrk` is `gemmt(A, trans(A))` and `syr2k` is two gemmt calls, both on gemmt's blocked path. At 512³, `syrk` goes from 12.7 to 52.0 GFLOP/s and `syr2k` from 12.1 to 53.8 (OpenBLAS: 52.7 and 56.6). The rounding is the blocked GEMM's, as for `mult` on that build. Coefficients of a different type from C keep the loops.
  - **`symv`:** the row-major loop takes strips of 8 rows from n = 128, bit-identical in every build. At n = 4096 it goes from 5.06 to 10.2 GFLOP/s (native) and from 5.36 to 11.4 (native-fast); OpenBLAS reaches 17.5.
- **Sparse direct solvers' per-block and permutation costs** (issue 908, from QA sweep #893), bit-identical to main.
  - **`native_klu`:** one workspace across its blocks (`lu_numeric::solve` gains an overload taking the caller's buffer), and 1x1 blocks solved and refactored directly. Five solves of a 50000 bidiagonal system go from 22.9 to 6.2 ms, and its refactor from 29.5 to 19.7 ms.
  - **Permutations:** `symmetric_permute`, `column_permute`, `row_permute` and `native_klu`'s B are written row by row. The default inserter sent rows of more than 5 entries to its `std::map`. A refactor with 7-entry rows goes from 33.7 to 9.4 ms.
  - **Supernodal LDL^T:** the block update puts a source supernode's columns outermost from width 2, reading the panel contiguously. A 28³ grid goes from 788 to 567 ms; a 160² grid is unchanged.
  - **Sparse QR** touches only each column's pattern and the reflectors that meet it (issue 907). Tridiagonal n = 4000 goes from 27.9 to 1.04 ms, and the cost is now linear in n.

- **Native supernodal LU, panel updates (#195):** `supernodal_lu_numeric` applies the supernodes closed before a panel of 16 columns (`panel`, 1 = column at a time) to all the panel's columns at once. The TRSV runs per column; the GEMV is fused across the columns, with an 8-row register tile held over the supernode's columns. Each accumulator takes the same terms in the same order, so with contraction off (as the tests build) the factors are bit-identical at every panel width; a contracting build can differ in the last bit. The numeric factorization is 1.42x faster on wang3, 1.45x on wang4 and 1.14x on raefsky3. Where panels don't pay (small supernodes, short reaches) the pre-pass's second DFS made the convection-diffusion grids 15-20% slower, so a panel whose saved block reads fall below 128 times its reach turns panels off for the next 16, then probes again; the grids now cost 3-5% in an isolated run (6% in pinned reruns under load). Through `bench_superlu` the supernodal LU is now 1.88-2.39x SuperLU's time on wang3, wang4 and raefsky3 (from 2.57-3.45x) and 1.99x on bbmat (from 2.80x); the session is under `benchmarks/data/i7-12700k/superlu/`. SuperLU-style relaxed supernodes were also measured: they widened wang3's supernodes from 2.4 to 10.1 columns but gave no speedup, alone or with panels, and are not included. The details are in `docs/plans/native-superlu-performance.md`.
- **Native supernodal LU, first step of #195:** the numeric factorization is 1.3-1.55x faster on wang3, wang4 and raefsky3, with bit-identical factors. `bench_superlu` now times the supernodal LU itself. It had timed native KLU, so its scoreboard and #195's "about 4x" never measured the solver #195 is about. Measured against SuiteSparse SuperLU (single thread, i7-12700K), the supernodal LU is now 2.6-3.5x in time on wang3, wang4, raefsky3 and bbmat (from 3.45-4.41x) and 0.74-1.04x in fill, against #195's 1.5x / 1.2x targets; the session is under `benchmarks/data/i7-12700k/superlu/`.
  - **The closed-supernode GEMV** gathers the supernode's off-diagonal rows and sweeps its block a column at a time. It walked the block a row at a time, at stride m.
  - **Closing a supernode** finds each entry's row through a position map instead of searching the row list, which had been 17-18% of the factorization.
  - **The finalize** transposes L and U into sorted CSC in O(nnz) instead of sorting each column.
  - The measured profile and the revised plan (relaxed supernodes before panel updates: wang3 averages 2.4 columns per supernode) are in `docs/plans/native-superlu-performance.md`.


- **The row kernels on a column-major A under GCC on x86** (#898). GCC could vectorize the column loop of `gemv`'s and `trmv`'s row kernels as an in-order reduction, loading several columns and rebuilding each row's chain with shuffles. It did so depending on the calling context: the same 64 x 64 f64 `gemv` ran in 0.35 us in one binary and 2.2 us in another (i7-12700K, `-O3 -march=native`). Under GCC on x86-64, a row kernel on a contiguous column-major A now runs a block's column loop of 16 columns or more through `sweep_fixed_rows`: the same terms in the same order, with GCC's loop vectorizer off for it. On the i7-12700K and the Xeon E5-2420 v2 the row kernels run `gemv` 1.96-3.86x and `trmv` 1.44-2.08x faster (geometric mean over the shapes up to 256, generic and `-march=native`). Row-major code is unchanged (identical machine code for the f64 W = 8 kernels), and so are the other compilers and the ARM boards, where the row kernel's own loop measured as fast or faster. With the faster row kernels, #884's `trmv` cutoff moves from n <= 32 to n <= 64; `gemv` keeps m <= 2, since m = 3 ran 2x slower in the row kernel than in the sweep. #884's docs said "2-5x slower"; the measured range was 1.3-3.3x, now corrected.

- **The column sweep on small, short-wide and triangular column-major matrices** (#884). `gemv`, `trmv` and the forward substitution on a contiguous column-major A take the column sweep (#777), which ran at half the row kernel's speed on a 4 x 1000 `gemv` and lost on small matrices. Measured on five machines (i7-12700K, Xeon E5-2420 v2, Ryzen 7 8845HS, Jetson Orin, Arduino Ventuno Q) with GCC, Clang, MSVC and clang-cl, generic and native; the public calls are now 1.15-2.3x faster than #777's sweep in geometric mean over the shapes for `gemv`, 1.17-1.71x for `trmv` and 1.11-1.59x for the forward substitution, and faster than the row kernel in nearly every build. Each row sums the same terms in the same order as before, so with contraction off (as the tests build) the results are bit-identical; a contracting build can differ in the last bit, as for the row kernels (#749), and BLAS or the native-fast kernels, where built in, still take these calls first.
  - **Eight columns per pass**, and a strip of at most 16 rows with its accumulators in registers (`detail::sweep_fixed_rows`, with GCC's loop vectorizer off for it: under AVX it vectorized the column loop through shuffles, at half speed on the Xeon).
  - **The triangular diagonal blocked:** up to n = 2048 the whole matrix is one strip, so `trmv` and the forward substitution worked on the diagonal block one column at a time; it now goes eight columns at a time.
  - **Unchanged where it measured better:** at 8 KB or more between columns, and under MSVC, the sweep stays one column per pass; `gemv` with m <= 2, `trmv` with n <= 32 and the forward substitution with n <= 64 take the row kernels.
  - **Slower in a few places:** the forward substitution under Clang at n = 96-256 (0.74-0.87, under 0.5 us), `trmv` on the Xeon at n = 32-96 (0.61-0.84, under 0.3 us), and `gemv` with 48-64 rows by 4096 columns on the Jetson and the Ventuno under GCC (0.83-0.87, up to 19 us). The list is on `docs/benchmarks/column-sweep.md`.
  - `bench_column_sweep`, `run_column_sweep.sh` / `.ps1` and `column_sweep_table.py` measure it; the sessions are under `benchmarks/data/<machine>/column_sweep/`. Tests: `test_trmv_trsv_interleaved.cpp` checks every number of columns per pass and the public kernels on both sides of each cutoff.


- **`superlu_solver` factors once** (#850, from the QA sweep #774). `solve()` ran `dgssv`, a full factorization, on every call. The constructor now runs the column ordering and `dgstrf`, and `solve()` runs only `dgstrs` with the stored factors, as KLU and UMFPACK do. `factor_nnz()` is set as soon as the constructor returns, and a singular A throws there. On an i7-12700K, a 40,000-unknown unsymmetric 2D grid with 10 right-hand sides takes 0.122 s instead of 0.956 s; one right-hand side costs the same (0.093 s against 0.098 s).

- **`mult` mat*mat reaches `?gemm` for every orientation mix, and `ger` for a row-major A** (#849, from the QA sweep #774). Both were gated on one orientation, so they fell to the generic kernels: `mult` unless A, B and C shared one, `ger` unless A was column-major, which left out the default row-major `dense2D`. A row-major buffer is the column-major transpose, so `mult` now passes `?gemm` the `'T'` flag for each operand whose orientation differs from C's. `ger` on a row-major A updates A^T with x and y swapped. `ger` calls BLAS only when alpha's type is no wider than A's element type: `?ger` takes alpha in that type, so a double alpha of 2^-150 with a float A would round to 0 and skip the update, where the generic path gives the exact 1 (this applied to the column-major BLAS path before too). Measured on an i7-12700K, OpenBLAS, one thread, best of 5 or 10:
  - **`mult`, 400x400 double:** row/column/row 21.8 ms → 1.8 ms, column/row/column 40.2 ms → 1.8 ms. The all-row-major and all-column-major cases are unchanged at 1.8 ms.
  - **`ger`, 2000x2000 row-major double:** 1.45 ms → 1.07 ms, the column-major time.
  - `detail::gemm_dispatches_blas_v` and `detail::ger_dispatches_blas_v` say which calls reach BLAS. `test_blas_layout_dispatch.cpp` checks them, and the `trmv`/`trsv` traits, at compile time, and checks the result for every orientation mix against a long-double reference.

- **GCC's float `trmv` and forward substitution on AArch64: no `keep_scalar` barrier, and W = 4** (#795). The barrier of #776 was on for GCC on AArch64 without a measurement there, and it made these two kernels 5.6–7.2× slower at W = 4 than at W = 2; #798 had held them at 2. An A/B on both ARM boards (`bench_interleave_rows`, n = 4096, one core, median of 3):
  - **Jetson Orin, GCC 11:** f32 `trmv` at W = 4 takes 6.31 ms without the barrier against 50.04 ms with it; the forward substitution 5.58 against 39.45.
  - **Ventuno Q, GCC 13:** 3.12 against 31.66 ms and 2.99 against 26.22 ms, now a little faster than Clang's 3.29 and 3.18.
  - W = 4 is now their fastest width and the AArch64 default for every compiler, 13–36% faster than the 2 they were held at.
  - **`gemv` keeps the barrier:** neutral on the Jetson, 1.66× faster with it on the Ventuno (5.51 against 9.14 ms). `detail::keep_scalar_triangular_v` is the triangular kernels' predicate; x86-64 is unchanged.

- **`thread_pool` spins for up to 1 ms before it sleeps, so threaded factorizations no longer slow down on boards with deep idle states** (#805). The default pool woke its workers through a condition variable only, so every gap between parallel regions let their cores go idle. The Arduino Ventuno Q's A78C idle states take 1.45–1.76 ms to leave, and after a gap of 5 µs or more a handoff cost about 1 ms instead of 14–22 µs. The non-LAPACK `lu_factor` opens one region per column, so a 512×512 LU ran 7× slower on four threads than on one.
  - **The change:** a waiting worker, and the caller in its join, spin for up to `thread_pool::spin_us` before blocking. `generation_` and `remaining_` became atomics so the spins can read them without the lock; they are still written only under the mutex, and the condition-variable predicates are unchanged.
  - **Setting:** `MTL5_THREAD_POOL_SPIN_US`, default 1000; 0 restores the old behavior. Define it the same in every translation unit. A worker can burn up to that much of a core after the last region of a burst. On the Ventuno at 4 threads, 50 µs left LU at 76 ms, 200 µs fixed LU, QR, LQ and Hessenberg needed 1000 µs, and 3000 µs gained nothing more.
  - **ABI:** `thread_pool`'s layout changed, so the shared-pool export is now `shared_pool_v2`. A module built against the old header fails to link instead of misbehaving.
  - **Speed** (`mtl5_bench`, generic build, f64, median of three):

    | | Ventuno 1T | Ventuno 4T, before → after | Jetson 6T, before → after |
    |---|---:|---:|---:|
    | `lu` 512² | 23.8 ms | 179.0 → 20.7 ms | 38.1 → 26.7 ms |
    | `qr` | 252 ms | 329.7 → 149.6 ms | 265.2 → 214.5 ms |
    | `lq` | 60.7 ms | 208.1 → 42.3 ms | 86.0 → 66.6 ms |
    | `hessenberg` | 353 ms | 744.6 → 205.8 ms | 379.5 → 315.3 ms |

    On the i7-12700K at 8 threads the factor and BLAS entries are unchanged or up to 9% faster.
  - **Also:** `cpu_relax` and `spin_step` moved from `spin_pool.hpp` to `thread_pool.hpp`, so both pools use them. `test_thread_pool` no longer calls a Catch2 assertion on a worker thread, which ThreadSanitizer reported as a race.

- **The native-fast `gemv` on a column-major matrix is 2.5–6× faster and no longer slower than the generic build** (#804). Its kernel kept 16 rows of y in registers and swept all n columns for them, so every load came from another column and, at n = 4096, another page. It ran 2.2–5× slower than the generic build's column sweep (#777).
  - **The kernel** (`detail::gemv_colmajor`) now sweeps 64 KB strips of y down the columns, 4 columns per pass where the target has a fused multiply-add and 2 where it has not. Each y[i] gets the same chain of operations as before, so results are bit-identical to the old kernel.
  - **Why 64 KB, not the 16 KB that keeps y in L1:** each strip restarts every column's contiguous run, and the Jetson's Cortex-A78 pays for each restart (f64, n = 4096: 26 ms with 16 KB strips, 17.8 ms with 64 KB).
  - **Why 2 columns without FMA:** on the Xeon E5-2420 v2 (AVX, no FMA), 4 columns ran 9–10% behind the generic build at n = 16384; 2 matched it.
  - **Speed:** `mtl5_bench`, `blas2/gemv_colmajor`, n = 4096, one core, median of three:

    | machine | dtype | generic | native-fast before | native-fast after |
    |---|---|---:|---:|---:|
    | i7-12700K | f64 / f32 | 4.76 / 2.29 ms | 9.66 / 4.27 ms | 3.45 / 1.69 ms |
    | Xeon E5-2420 v2 | f64 / f32 | 13.56 / 6.60 ms | 38.17 / 17.19 ms | 12.98 / 6.46 ms |
    | Jetson Orin Nano | f64 / f32 | 21.47 / 8.27 ms | 63.92 / 31.40 ms | 17.78 / 7.93 ms |
    | Arduino Ventuno Q | f64 / f32 | 10.06 / 4.74 ms | 47.52 / 22.77 ms | 7.74 / 4.10 ms |

    All threads, the fix is at or ahead of the generic build except the Ventuno's f64 cell (8 threads: 34.8 ms against 26.5 generic and 28.3 before). On that machine every gemv is slower on 8 threads than on one, the row-major one included, so that cell belongs to #805.
  - **Tests:** `test_gemv` gains sizes across the strip boundaries; the old sizes stopped at 100 rows.

- **The generic `gemv`, `trmv` and forward substitution on a column-major matrix are 3–8× faster, with results unchanged bit for bit** (#777). The row kernels read W rows of each column per step, so on a column-major A each step touched a new cache line, and often a new page, for a handful of elements: f32 `gemv` ran at 9% of the bandwidth roofline.
  - **The column sweep:** on a contiguous column-major A (`dense2D`) with an arithmetic accumulator (float, double, long double, integers), the kernels keep a strip of row sums in a 16 KB stack buffer, which stays in L1, and walk down each column: `acc[0..S) += A(r0..r0+S-1, c) * x(c)`. The inner loop is lane-wise, so the compiler vectorizes it itself, one row per lane, with no Highway needed. Each row still adds the same terms in ascending column order with the same expression as the one-row loop, which is why the bits don't change.
  - **The kernels:** `detail::mult_rows_column_sweep`, `detail::trmv_column_sweep` (both triangles; strips top-down for upper and bottom-up for lower, so every x(j) read is still the original) and `detail::lower_trisolve_column_sweep` (each strip adds the solved columns, then solves its diagonal block column by column). `detail/column_sweep.hpp` holds the dispatch predicate and the strip size.
  - **Speed:** i7-12700K, n = 4096, one core, generic build:

    | column-major | before | after |
    |---|---|---|
    | `gemv` f32 (`mtl5_bench`) | 19.1 ms, 9% of roofline | 2.24 ms, 78% |
    | `gemv` f64 (`mtl5_bench`) | 19.9 ms, 18% | 4.80 ms, 73% |
    | `trmv` f32 lower / upper | 8.46 / 6.79 ms | 1.68 / 1.57 ms |
    | `trmv` f64 lower / upper | 12.3 / 8.95 ms | 3.19 / 3.15 ms |
    | forward substitution f32 / f64 | 7.69 / 9.04 ms | 1.74 / 2.98 ms |

  - **Not row-major:** vertical lanes on a row-major A need a transpose. Prototyped as a packed panel, it ran 1.4–2× slower than the scalar row kernels under GCC and Clang, plain and `-march=native`. Row-major keeps the interleaved rows. Reaching the roofline there needs reassociation, which the native-fast path's SIMD gemv already does.
  - **Benchmarks:** `mtl5_bench` gains `blas2/gemv_colmajor` in f32 and f64.
  - **Tests:** `op_test_trmv_trsv_interleaved` checks each sweep at strip sizes 1, 2, 3, 5, 8 and 16 against the verbatim one-row loops: f32, f64 and long double, both triangles, unit and non-unit, in place and out of place, and a band of rows. It also checks wrapping int32, a double A into a float y, and when the sweep applies. The existing column-major cases of the public functions now take the sweep.

- **Under GCC, the generic f32 `gemv`, `trmv` and forward substitution on a row-major matrix are 11–24% faster, with results unchanged bit for bit** (#776). GCC's SLP vectorizer packed the interleaved row accumulators into vector registers, filling each vector from scalar loads a whole row apart, which cost more than the vector add saved.
  - **The fix:** `detail::keep_scalar` in `include/mtl/detail/scalar_chain.hpp`, an empty `asm` that holds each accumulator in a scalar register of its own. It emits no instruction and leaves the value unchanged; GCC just can no longer pack it.
  - **Where it applies:** GCC on x86-64 or AArch64, float, a row-major matrix, and a width of at least 4. Double, column-major (where the rows of a column are contiguous and packing is cheap), Clang and MSVC keep their code as it was, because the barrier didn't help them or made them slower.
  - **Speed:** i7-12700K, n = 4096, one core, `bench_interleave_rows`, at the default width of 6:

    | f32, row-major | before | after |
    |---|---|---|
    | `gemv`, GCC `-O3` | 3.05 ms | 2.71 ms |
    | `trmv`, GCC `-O3` | 1.71 ms | 1.45 ms |
    | forward substitution, GCC `-O3` | 1.65 ms | 1.42 ms |
    | `gemv`, GCC `-march=native` | 3.79 ms | 2.88 ms |
    | `trmv`, GCC `-march=native` | 1.76 ms | 1.51 ms |
    | forward substitution, GCC `-march=native` | 1.73 ms | 1.47 ms |

    f64 and column-major times are unchanged. f32 `gemv` at width 6 now matches the build with the vectorizer switched off (2.72 ms).
  - **Tests:** the row-major float cases of `op_test_trmv_trsv_interleaved` take the new path in a GCC build and are still checked bit for bit. A new case pins down exactly where the barrier applies.

- **The interleave width of the generic `gemv`, `trmv` and forward substitution is a trait, and float/double default to 6 rows instead of 4** (#772). Every width gives the same bits, so the width is a pure speed knob; results are unchanged.
  - **The trait:** `interface::interleave_rows<T, Kernel>` in `include/mtl/interface/interleave_rows.hpp`, with `Kernel` one of `interface::kernel::gemv`, `trmv` and `lower_trisolve`. The three kernels (`detail::mult_rows_interleaved`, `detail::trmv_upper_rows` / `trmv_lower_rows`, `detail::lower_trisolve_rows`) are written once for any width W, and the rows left over go to W/2, down to the one-row loop.
  - **Defaults:** 6 for float and double, capped at half the target's vector registers; 4, as before, for long double, integers and software number types.
  - **Overrides:** specialize the trait for a type or a kernel, or set `-DMTL5_INTERLEAVE_ROWS_F32=W`, `-DMTL5_INTERLEAVE_ROWS_F64=W` or `-DMTL5_INTERLEAVE_ROWS=W` (all types). CMake passes the last from the `MTL5_INTERLEAVE_ROWS` cache variable, which must be 1–64.
  - **Measuring:** the new `bench_interleave_rows` times each kernel at widths 1–16 in f32 and f64 and prints the defines for the fastest on the machine it runs on.
  - **Why 6:** on an i7-12700K, 6 matched or beat 4 for every kernel in f32 and f64 under GCC (plain and `-march=native`) and Clang. 8 was faster for f64 but 13% slower for f32 gemv under GCC `-march=native`. f32 does not reach the roofline with wider scalar chains: GCC's SLP vectorizer packs a row-major A's accumulators into vectors from scalar loads a row apart. With the vectorizer off, f32 gemv runs about 25% faster at every width from 4 up.
  - **Speed:** `mtl5_bench --class medium --filter blas2`, generic build, n = 4096, one core, against the same build at `MTL5_INTERLEAVE_ROWS=4`: f64 `gemv` 3.85 → 3.75 ms (90% → 94% of the roofline), f32 `gemv` 3.69 → 3.05 ms (47% → 57%), f64 `trmv` 2.16 → 2.04 ms and `trsv` 2.13 → 2.03 ms (81% → 86%). f32 `trmv` and `trsv` are unchanged at about 52%.
  - **Benchmarks:** `mtl5_bench` gains f32 `trmv` and `trsv` entries.
  - **Tests:** `op_test_trmv_trsv_interleaved` checks the detail kernels at widths 1, 2, 3, 4, 5, 6, 8 and 16 against the one-row loops, for n on both sides of W and 2W, and a user specialization of the trait. The new `op_test_interleave_rows_override` checks that the defines reach the kernels. Both are built with `-ffp-contract=off`.

- **The generic `trmv`, forward substitution and `gemv` take four rows at a time, with results unchanged bit for bit** (#749). Without BLAS or `MTL5_NATIVE_FAST_GEMM`, each row was one serial reduction, so the loop ran at one add per FMA latency, whatever the memory bandwidth.
  - **The change:** four rows share one pass over their common columns, with one accumulator each: four independent chains instead of one. Each row still sums the same terms in the same order, so the bits don't change. The terms inside the 4×4 diagonal block are added per row, in order.
  - **Where:** `trmv` (both triangles) and `lower_trisolve` (both overloads), so `trsv` with a lower A as well. The `Accumulator` paths are unchanged.
  - **Not `upper_trisolve`:** row i sums in ascending j, so its first term needs x(i+1), and no two rows' reductions can overlap without reordering them, which would change the bits. Upper `trsv` keeps its one-row loop.
  - **Speed:** `mtl5_bench --class medium --filter blas2` in the generic build (f64, n = 4096, one thread) went from 42% to 87–92% of the bandwidth roofline for `trmv` and `trsv`, from 4.4 ms to 2.1 ms.
  - **Test:** `op_test_trmv_trsv_interleaved` compares both against verbatim copies of the old loops, in f32, f64 and long double, row- and column-major, unit and non-unit, for n from 0 to 64. It is built with `-ffp-contract=off`.
  - **gemv:** the generic mat*vec row loop (`detail::mult_generic_rows`, behind `mult_generic` and the threaded `mult_generic_par`) does the same, four rows to one pass over x. A row band that doesn't start or end on a multiple of 4 finishes with the one-row loop, so a threaded run is still bit-identical to a serial one. In the same benchmark, f64 `gemv` went from 8.4 ms to 3.8 ms (44% of the roofline to about 100%) and f32 from 6.9 ms to 3.7 ms (27% to 52–64%). f32 was thought to be still latency-bound at four chains; #772 found GCC's SLP vectorization holding it back instead. The test also covers this loop, including a band of rows inside a block, a wrapping `int32` and a double A with a float y.

- **`pc::ic_0` and `pc::ildl` apply in O(nnz), and `pc::ilu_0` and `pc::ilut` set up in O(nnz), with results unchanged bit for bit** (#732, #733). Each had a loop that was quadratic in n however sparse the matrix: IC(0) was about 1,000× slower per apply than ILU(0) at n = 16,384, and the ILU(0)/ILUT setup took longer than the Krylov solve that followed.
  - **`ic_0` and `ildl` apply** (`solve` and `adjoint_solve`): the Lᵀ back substitution found column i of L by scanning every later row. It now gathers from a transposed (CSC) copy of the strictly lower L, built once at factorization. Each column lists its rows in ascending order, the order the scan found them, so every x(i) subtracts the same terms in the same order.
  - **`ilu_0` setup:** each row's elimination visited every column k < i to find the few that are nonzero. ILU(0) has no fill, so it now loops over the row's own sorted columns k < i, the same k in the same order.
  - **`ilut` setup:** the same scan, kept because ILUT's fill must be eliminated in ascending column order. The pending lower columns are now a min-heap (Saad, *Iterative Methods for Sparse Linear Systems*, §10.4). Each column is pushed when it first becomes nonzero, from A or as fill, and the smallest is popped next. Fill from step k lands only above k, and a column is dropped only when it is popped, so the heap yields exactly the k the scan did, in the same order. This applies to the accumulator path too, which shares the loop.
  - **Bit identity:** the four headers from before the change, compiled side by side with the new ones, agree bit for bit in all 37 combinations tried. These cover SPD, nonsymmetric, random-pattern and complex-symmetric matrices, `solve` and `adjoint_solve`, the default and a `long double` accumulator, and three ILUT fill and threshold settings.
  - **Results** on the 2D 5-point stencil, one thread, i7-12700K:

    | n | `ic_0` apply | `ildl` apply | `ilu_0` setup | `ilut` setup |
    |---:|---:|---:|---:|---:|
    | 4,096 | 9.3 → 0.037 ms | 3.7 → 0.021 ms | 5.5 → 0.39 ms | 9.0 → 4.1 ms |
    | 16,384 | 129 → 0.17 ms | 57 → 0.095 ms | 84 → 1.5 ms | 99 → 17.9 ms |
    | 65,536 | — → 0.74 ms | — → 0.41 ms | — → 6.1 ms | — → 76 ms |

    Each 4× step in n now costs 4.0–4.4×, where it cost 10–16×.
  - **`mtl5_bench`:** `krylov/cg+ilu0` becomes `cg+ic0`, CG with IC(0) as the textbook pairs them, which ILU(0) had stood in for. The `pc/ic_0` and `pc/ildl` setup entries lose their 64² grid cap.
  - **Memory:** `ic_0` and `ildl` with the default accumulator hold a second copy of L, by column. The accumulator path scatters and keeps none.
  - **Test:** `test_pc_sparse_cost` times each operation at n = 64² and 256², a 16× step, and requires a ratio under 64×. Linear code gives 18–21×; the old loops gave 214× (`ic_0`) and 240× (`ilu_0`) when restored. It also checks the four factorizations are exact on a tridiagonal at n = 65,536.

- **`trmv` and `trsv` reach the bandwidth roofline on BLAS and native-fast builds, up from 41%** (#747). They had run at about 3.8 GFLOP/s in every build, while `gemv` reached the roofline in the BLAS and native-fast builds.
  - **BLAS build:** the dispatch took only a column-major A, so the default row-major `dense2D` never reached BLAS. A row-major A is now passed to `?trmv`/`?trsv` as its buffer read column-major, which is Aᵀ: the other triangle, with `trans = 'T'`. This is the same mapping #724 gave the Level 3 operations.
  - **Native-fast build without BLAS:** above 64 rows (`detail::triangular_block`), A's diagonal is walked in blocks of 64. The SIMD gemv forms each block's off-diagonal panel into a buffer, and the row loop forms the diagonal block and adds the buffer. For `trmv` the blocks go bottom-up (lower) or top-down (upper), so every x(j) read still holds its original value. For `trsv` they go the other way, so every x(j) read is already solved. Either orientation of A works.
  - **When it applies:** float or double A and x of the same type, with the default accumulator. Rounding is BLAS's or the SIMD gemv's.
  - **Results:** `mtl5_bench --filter blas2`, f64, one thread, i7-12700K, in GFLOP/s with the share of the roofline:

    | build | n | gemv | trmv before → after | trsv before → after |
    |---|---:|---:|---:|---:|
    | BLAS (OpenBLAS 0.3.32) | 4096 | 9.50 (110%) | 3.79 (41%) → 8.81 (102%) | 3.80 (41%) → 9.22 (107%) |
    | BLAS (OpenBLAS 0.3.32) | 8192 | 9.32 (102%) | → 8.84 (96%) | → 9.09 (99%) |
    | native-fast | 4096 | 9.69 (100%) | 3.81 (41%) → 9.15 (94%) | 3.85 (41%) → 9.10 (94%) |
    | native-fast | 8192 | 9.61 (102%) | → 9.13 (96%) | → 9.11 (96%) |

  - **Generic build:** unchanged, at 41%. That matches the generic `gemv` (43%): both are serial per-row reductions, limited by FMA latency.
  - **Test:** `test_trmv_trsv_fast` compares against a long-double reference for both orientations, both triangles and unit and non-unit diagonals, in float and double. It covers n = 64, 65 and 214, and both in-place and separate-b `trsv`. The triangle that must not be read holds NaN. `static_assert`s cover the traits. Mutations to the BLAS uplo and trans mapping and to the blocked path's panel width, panel orientation and panel subtraction each fail it.

- **`gemmt` runs through a full-speed GEMM on BLAS and native-fast builds, 2.8–3.7× faster** (#744). It forms half of `gemm`'s product, but it was slower than a full `gemm` on every build. With OpenBLAS it called `dgemmt`, which takes about twice as long as OpenBLAS's own `dgemm`. On the native-fast build it had no fast path at all.
  - **The blocked path:** the triangle is halved recursively. The off-diagonal half is one rectangular GEMM, and each diagonal block of at most 64 rows is a square GEMM into a scratch tile, of which only the triangle is copied into C. The GEMM is `?gemm` in a BLAS build and `gemm_blocked` otherwise.
  - **When it applies:** dense `float` or `double` operands of one type, in any orientation or as `trans()` views, with the default accumulator, `n > 64`, `k > 0` and `α ≠ 0`. With a BLAS library other than OpenBLAS that has a working `?gemmt` (MKL, BLIS), `gemmt` still calls it. With OpenBLAS, `dgemmt` is still used at 64 rows and fewer, where it is as fast as the alternatives. A BLAS build without `?gemmt` now takes the blocked path instead of the generic loops.
  - **Contract:** the other triangle of C is never written before the mirror, and `beta == 0` does not read C. Rounding is the GEMM's, as for `mult` on these builds.
  - **The mirror:** `gemmt_fill::mirror` copies in 8 × 8 tiles, which every path uses. A plain loop cost 1.4 ms at n = 1024, because a power-of-two leading dimension sends a column's writes to a few L1 sets.
  - **`congruence`:** above 64 rows, passes its second product to the blocked path as `trans(A)`, with no copy. Below that it copies `Aᵀ` as before. With OpenBLAS it is unchanged up to `d = 60` and 6–11% faster from `d = 150`.
  - **Results:** `mtl5_bench` `blas3/gemmt`, f64, one thread, i7-12700K, counting n³ flops:

    | build | n | before | after | time vs `gemm` |
    |---|---:|---:|---:|---:|
    | BLAS (OpenBLAS 0.3.32) | 512 | 18.9 GFLOP/s | 52.3 GFLOP/s | 0.70× |
    | BLAS (OpenBLAS 0.3.32) | 1024 | 19.0 GFLOP/s | 60.4 GFLOP/s | 0.61× |
    | native-fast | 512 | about 14 GFLOP/s | 51.4 GFLOP/s | 0.69× |

    The issue aimed for 0.6×. The remainder is OpenBLAS's rate on the recursion's small GEMMs (46–64 GFLOP/s at 64 rows and fewer) and the eighth of extra work in the diagonal blocks.
  - **Test:** `test_gemmt_blocked` checks every orientation of A, B and C, transposed views, both triangles and both fills, at shapes on both sides of the block size and with several levels of recursion, against a long-double reference. It also checks exactly that the other triangle keeps its sentinels, that a NaN C with `beta == 0` does not reach the result, and that `alpha == 0` reads neither A nor B. Mutations of the leaf range, a panel offset, a panel's beta and the transposition for column-major and row-major C each fail it.

- **On the native-fast build, `trsm`, `trmm` and `symm` run through the blocked GEMM** (#724, part 3 of 3). With `MTL5_NATIVE_FAST_GEMM` and no BLAS, they used a scalar loop at a fifth of the fast GEMM's rate, even after part 2.
  - **`trsm` / `trmm`:** walk A's diagonal in blocks of 64 rows, the LAPACK/BLIS structure. The row loop handles each diagonal block, and `gemm_blocked` handles the rest: B(I) := αB(I) − A(I, solved)·X(solved) for `trsm`, and B(I) += α·A(I, rest)·B(rest) for `trmm`, in the block order that leaves B(rest) unread. All but about 64/m of the flops run in the GEMM.
  - **`symm`:** expands A's lower triangle once, at O(m²) cost, and makes one `gemm_blocked` call. `beta == 0` still doesn't read C.
  - **When it applies:** float or double, a dense A, a row-major B (for `symm`, a row-major C), and m > 64. Other cases keep part 2's row loops.
  - **Rounding** is the blocked GEMM's, as for `mult` on this build.
  - **Results:** `mtl5_bench --class medium`, native-fast build (Highway, `-march=native`), one thread, i7-12700K, in GFLOP/s:

    | op | before | after | share of reference |
    |---|---:|---:|---:|
    | `trsm` | 1.74 | 49.2 | 69% of `gemm` (71.4) |
    | `trmm` | 1.77 | 43.5 | 61% of `gemm` |
    | `symm` | 1.00 | 67.1 | 94% of `gemm` |
    | `symv` | 0.50 | 5.44 | 54% of `gemv` (10.0), from part 2 |
  - **Test:** `test_blas_blocked_native_fast` checks against a long-double reference:
    - shapes of one block, one block plus one row, and several blocks with a remainder;
    - upper and lower, unit and non-unit diagonal;
    - A in both orientations, f32 and f64;
    - NaN in the unread triangle, and in C at `beta == 0`;
    - `static_assert`s on the `*_uses_blocked_v` traits.

    Each of 9 mutations of the block offsets, betas, ranges and order makes it fail.
- **The generic `trsm`, `trmm`, `symm`, `symv`, `syrk` and `syr2k` walk row-major matrices row by row, with bit-identical results** (#724, part 2 of 3). The old loops read a row-major operand down a column, one stride of n per access, so nothing vectorized.
  - **The fix:** the i-k-j forms that `mult` (#549) and `gemmt` already use:
    - **`trsm` / `trmm`:** subtract or add A(i,j) × B.row(j), one whole row at a time;
    - **`symm`:** adds a(i,k) × B.row(k) into each row of C;
    - **`symv`:** makes one pass over the stored triangle. Each A(i,j) is read once and feeds both y(i) and y(j);
    - **`syrk` / `syr2k`:** read a transposed copy of A (and B), made once at O(m·k) cost.
  - **Results are unchanged.** Every entry keeps its terms, their order and its expression types, so the result is bit-identical to the old loop. The exception is a compiler that contracts across statements (GCC's `-ffp-contract=fast` with an FMA target), which can fuse a different product in each form, as it can for `mult`'s i-k-j loop.
  - **Results:** `mtl5_bench --class medium`, generic build (no BLAS, no Highway), one thread, i7-12700K, in GFLOP/s:

    | op | before | after | reference |
    |---|---:|---:|---:|
    | `trsm` | 1.70 | 14.5 | `gemm` 14.2 |
    | `trmm` | 1.73 | 13.7 | `gemm` 14.2 |
    | `symm` | 1.01 | 16.0 | `gemm` 14.2 |
    | `syrk` | 5.57 | 11.5 | `gemm` 14.2 |
    | `syr2k` | 10.2 | 13.0 | `gemm` 14.2 |
    | `symv` | 0.49 | 5.18 | `gemv` 4.05 |

    `trsm` f32 went from 3.78 to 27.1 GFLOP/s.
  - **Test:** `test_blas_row_loops`:
    - compares each operation with a verbatim copy of its old loop, in f32, f64 and `long double`, with a double alpha over float matrices, at beta 0 and nonzero, and on odd shapes;
    - `static_assert`s on the new `*_uses_row_loop_v` traits;
    - covers alpha 0 and empty shapes.

    The test is built with `-ffp-contract=off`, like `op_test_mult_ikj`. `symv` now asserts that y doesn't alias x.
- **`trsm`, `trmm`, `symm`, `symv`, `syrk` and `syr2k` call BLAS for row-major matrices** (#724, part 1 of 3). Each gated its BLAS call on every operand being column-major, so the default row-major `dense2D` never reached BLAS, even in a BLAS build.
  - **The fix:** a row-major buffer is the column-major transpose, so the call is made on the transposed problem, as `gemv` and `gemmt` already do:
    - a row-major B makes `trsm` and `trmm` side `'R'`;
    - a row-major A flips op and uplo;
    - row-major B and C make `symm` side `'R'`;
    - a symmetric operand's lower triangle is its row-major buffer's upper one.
  - **Mixed orientations:** `symm` needs B and C in the same orientation, and `syr2k` needs A and B in the same orientation. Other mixes keep the generic path.
  - **Results:** `mtl5_bench --class medium`, OpenBLAS, one thread, i7-12700K:

    | op | before (GFLOP/s) | after (GFLOP/s) | gemm |
    |---|---:|---:|---:|
    | `symm` | 1.0 | 72.7 | 72.7 |
    | `trsm` | 1.75 | 63.1 | 72.7 |
    | `trmm` | 1.76 | 63.8 | 72.7 |
    | `syr2k` | 10.9 | 57.2 | 72.7 |
    | `syrk` | 5.7 | 53.2 | 72.7 |
    | `symv` | 0.45 | 17.5 | 9.8 (gemv) |

    `trsm` f32 went from 3.7 to 140 GFLOP/s.
  - **Builds without BLAS are unchanged.** Parts 2 and 3 address them.
  - **Test:** `test_blas_layout_dispatch`:
    - `static_assert`s on the new `*_dispatches_blas_v` traits, so a return to the column-major-only gate fails to compile;
    - every orientation combination in f64 and f32, on non-square shapes, against a long-double reference;
    - NaN in the triangle that must not be read.

    A mutation test of each mapping (uplo, op, side, dimensions, leading dimension) fails it.
- **`math::givens_rotation` takes the plain formula for ordinary magnitudes, about 4x faster for double and 6x for float** (#697). Since #671 every call extracted an exponent and made three power-of-two scalings, even when nothing needed scaling. The rotation is in the inner loops of GMRES, MINRES and the implicit QR sweep.
  - **The fix:** when the larger magnitude lies in an interval where `a*a + b*b` can neither overflow nor lose a term to underflow, about (2^-483, 2^510) for double, the rotation is `r = sqrt(a*a + b*b)`, `c = a/r`, `s = b/r`. Outside it, the scaled path is unchanged.
  - **Who gets it:** any type whose `std::numeric_limits` declares a binary IEEE format (`is_iec559`, radix 2), including a user-defined one. Tapered types such as posit and takum don't declare it, and keep the scaled path, which keeps their arithmetic near 1, where they are most precise.
  - **Results:** in the interval, the same r as before, and the same c and s except where one of them is subnormal, where the new value is the correctly rounded quotient. `bench_givens`, 20M calls on values in [1, 2): double 0.258 s → 0.062 s, float 0.297 s → 0.044 s.

### CI

- **Build and test aarch64 code on an x86 host, under QEMU.** There's a new toolchain file, `tools/cmake/toolchains/aarch64-linux-gnu.cmake`, that cross-compiles with `aarch64-linux-gnu-g++` (or clang with `MTL5_AARCH64_CLANG=ON`) and makes `ctest` run every test through `qemu-aarch64`. `MTL5_QEMU_CPU` selects the emulated core, and with it the SVE vector length. Four presets go with it, each with a `-simd` test preset:
  - **`aarch64-neon`:** NEON, emulated Neoverse N2.
  - **`aarch64-sve2-128`:** fixed-length SVE2 at 128 bits, emulated N2.
  - **`aarch64-sve-256`:** fixed-length SVE at 256 bits, emulated Neoverse V1.
  - **`aarch64-sve2-scalable`:** scalable SVE2, at any emulated width.

  All four pass the 11 SIMD tests. `SVE_256` had never been built or run before, because CI's ARM runners are 128-bit. The scalable build passes at 128, 256, 512 and 2048 bits.

  **The emulation is for correctness only:** timings under it say nothing about hardware. Running a fixed-length binary at the wrong width confirmed the hazard in `docs/performance/arm64-simd-neon-sve.md` (R3):
  - **`SVE_256` at 128 or 512 bits** crashes in every SIMD test.
  - **`SVE2_128` at 256 bits** fails 6 of 11 tests, and passes the other 5.


- **Highway lanes on Linux ARM64** (#717). The `highway` job now also runs on the Neoverse N2 ARM64 runners, in three lanes:
  - **NEON**, the default ARM64 Highway build, on GCC 13 and Clang 18 with the full suite. No CI job compiled it before.
  - **`SVE2_128`**, GCC 13 with the full suite. It refuses to run unless the runner's SVE vector length is 128 bits. GCC only, because Highway 1.4.0 marks `SVE2_128` broken before Clang 21.
  - **`native`**, `MTL5_NATIVE_ARCH=ON` with GCC 13, running the SIMD tests. It confirms that `-march=native` on an SVE machine selects scalable SVE2, so `batch` falls to one lane and a "native" build has no SIMD.

  Each lane names the Highway target it exists to cover (`MTL5_TEST_EXPECT_HWY_TARGET`), and `test_batch` fails to compile on any other target. `test_batch` also requires `size > 1` on AArch64, as it already did on x86-64, except on a scalable target, where it pins `size == 1` until #427. The Highway cache key now includes the architecture and the lane.

### Documentation

- **Session log for 2026-11-12 – 2026-11-13**: `docs/sessions/2026-11-13-it-was-never-measured-there.md`. Covers #811 to #821 and the six issues they closed (#795, #799, #804, #805, #806, #810): the direct solvers against CHOLMOD and PARDISO, the Ventuno's threaded LU, its baseline-Armv8 build, and the `keep_scalar` barrier on AArch64. Its through-line is that four of the problems were settings measured on one machine and applied to another nobody had measured: the barrier (x86-64 to AArch64), `-march=native` (which GCC 13 resolves to nothing on the Ventuno), the thread pool's sleep (cheap to wake on x86, 1.5–1.8 ms on the A78C), and CHOLMOD 5's `nthreads_max` on the Jetson's CHOLMOD 3. It also records that the 2026-11-11 sidecars had the two ARM boards' build ISAs right while the issue and the pages had them swapped.

- **[ARM64 SIMD: NEON, fixed-length SVE2 and scalable SVE2](docs/performance/arm64-simd-neon-sve.md)** (#717). It covers which Highway target each set of compiler flags selects, with GCC and with Clang, and the requirements #716 and #717 found:
  - sizeless SVE types can't be stored in `batch`;
  - `SVE2_128` needs I8MM and BF16 in the flags;
  - a fixed-length binary is tied to its vector length;
  - `MTL5_NATIVE_ARCH=ON` with GCC on SVE hardware loses SIMD.

  It also sets out the performance work for each target, with the experiment that would test each claim. For scalable SVE (#427) it compares runtime-dispatched fixed-length kernels with fully vector-length-agnostic ones. No number in it has been measured.

### Tests

- **`mult` with a zero inner dimension, on every kernel path** (#714). `mult` assigns, so an m×0 times 0×n product must be the zero matrix and an m×0 matvec the zero vector, whatever C or y held before. Only the default dense GEMM path had a test for this. `test_mult_ikj` now covers the rest: the generic GEMM's row-major, col-major and `trans()` paths, its accumulator path, the packed-panel accumulator kernel (#587), the matvec with and without an accumulator, and the CRS × dense and CRS × vector products. In each one, making the kernel skip its store when there are no terms fails the matching section. Six of those nine breaks failed no test before.

- **Tests that only needed a class wrapping a double now use `double_shim`** (#712). `test_mult_ikj`, `test_cholesky_ordering` and `test_householder_textbook` dropped their local `emul`, and their bit-for-bit comparisons still hold. Each one was checked by breaking, for non-native types only, the code its `double_shim` cases cover: the i-k-j summation order, both Cholesky orderings, the textbook reflector's sums and update, and the textbook QR and LQ falling back to the default reflector. Every break fails a `double_shim` assertion. Four tests keep their own type on purpose, with a comment saying why:
  - `test_mult_generic_mt` and `test_mult_sparse_mt`: the multiply records which thread ran it, and the tests that check rows are split across threads rely on that.
  - `itl/test_field_requirement` and `itl/test_pc_field_requirement`: `emul` has only the five field operators, so a solver or preconditioner gate that asks for more than a Field rejects it. Both tests now also assert that every gate accepts `double_shim`, which catches a gate that requires an implicit conversion from double.

- **`native_shim`, a user-defined float for testing genericity over the number type** (#703). `float_shim` and `double_shim` are in `tests/support/mtl5_test/native_shim.hpp`, which every test can include and which is not installed. Each holds a native float or double and rounds exactly as it does, but is a class:
  - it is not `is_floating_point` or `is_arithmetic`;
  - it converts to or from a native type only explicitly, and has no mixed operators;
  - its math functions are found only by ADL, so a qualified `std::sqrt(x)` does not compile.

  `test_shim_genericity` runs norms, dot, axpy, gemv, gemm, kron, LU, QR, Cholesky, Householder, Givens, `pow2_scaling`, the SVD, the symmetric eigensolvers, CG, BiCGSTAB, GMRES and MINRES (with identity, diagonal and ILU(0) preconditioners), the projections, and the property predicates on both shims. It compares each result with the native one: bit for bit where MTL5 runs the same code for both, and within a few eps where native types take a BLAS, LAPACK or SIMD path. A qualified `std::frexp` in the `two_norm` rescan (#700) makes it fail to compile. Gating that rescan on `is_floating_point` makes it fail at run time. Both tests carry the CTest label `generic`.

- **Regression tests for the recent factorization and rotation changes that no test exercised** (#698). Each new test fails when the behaviour it covers is removed, which was checked by breaking the code locally; none of these lines failed a test before.
  - **MINRES and `eigen_symmetric` scaled rotations** (#671): both now run on an operator of 2^600 and one of 2^-600 (`test_pow2_scaling`). With the unscaled rotation, MINRES reports convergence with x = 0 at 2^600 and breaks down at 2^-600, and `eigen_symmetric` returns NaN eigenpairs.
  - **The identity rotation for x = z = 0:** a 3x3 fixed-point tridiagonal whose QR sweep rounds both to zero, for `eigenvalue_symmetric_generic` and `eigen_symmetric` (`test_householder`). Double never reaches this case.
  - **Complex `householder_reflector`:** beta is real, of magnitude ||x||, opposite in sign to Re(x0), and H x = beta e_1, at scales far from 1; plus the zero-tail cases.
  - **`lq_normalize_signs` on a complex L** (`test_qr`), and **`randorth`'s sign normalization** (`test_randorth`): without `qr_normalize_signs`, Q(0,0) is negative on every draw.
  - **Already covered:** the Hessenberg and `eigen_symmetric` pivot signs from #678 and the subnormal Householder scaling fail existing tests when broken, so they needed none.

## [5.23.0] - 2026-11-05

Three fixes, each found by a study or a downstream project. `dense_vector` and `dense2D` build with exceptions disabled, for flight-control firmware (#652). `pow2_scaling`'s fallback finds the right exponent near the ends of a tapered type, so Givens rotations and Householder reflectors scale correctly in posits and takums (#680). Householder factorizations store the reflector's β as the pivot, so `qr_solve` no longer divides by a pivot that rounded to zero in fixed point (#678). It is a minor release because #678 adds `householder_reflector`. Nothing is breaking: in float and double the factorizations' pivots move by a rounding, and with exceptions enabled the thread pool's names and layout are unchanged.

### Fixed

- **`dense_vector` and `dense2D` compile with exceptions and RTTI disabled** (#652). Firmware builds with `-fno-exceptions`, but including either header failed. GCC reports only the first such error in a translation unit, the thread pool's `try`/`catch`, so the pool looked like the only blocker. Clang lists every error, and that shows the `throw`s in the bounds-checked element accessors fail too, on both compilers, so fixing the pool alone would not have been enough. This blocked branes-ai/reflex's flight-control code, which uses the fixed-size, on-stack types.
  - **The fix:** a new header, `mtl/detail/exceptions.hpp`, defines `MTL5_HAS_EXCEPTIONS` from the compiler's own flags; you can also define it yourself. `thread_pool`, `spin_pool` and the aligned allocator compile out their `try`/`catch` when exceptions are off. The containers' `throw`s go through `detail::throw_or_abort`, which calls `std::abort()` instead, as an uncaught exception would have.
  - **The pool's names carry the mode:** without exceptions the pool's inline namespace is `pool_shared_noexc` or `pool_local_noexc` instead of `pool_shared` or `pool_local`. The workers run `worker_loop()` as compiled where the pool was built, and without exceptions it has no `catch`. If an exception-enabled module ran a throwing task on such a pool, the process would terminate. With the mode in the names, that module fails to link against an `mtl5_pool` built the other way. Two translation units built different ways each get their own pool rather than sharing one `worker_loop()`.
  - **What changes:** nothing when exceptions are enabled. The names and layout are as before.
  - **Test:** `build_test_no_exceptions_{default,spin,shared}` builds both headers with `-fno-exceptions -fno-rtti -Werror` on GCC and Clang, with bounds checking forced on. It runs once per pool mode, and it asserts that the pool is in the `_noexc` namespace. It runs in every Linux and macOS CI job. Against the old headers it fails on both compilers.

- **`pow2_scaling`'s fallback finds the right exponent at a tapered type's coarse ends, in O(log |e|)** (#680). `givens_rotation`, `householder()` and `householder_reflector()` scale by an exact power of two through `math::pow2_scaling<T>`. For a type without `std::ilogb`, its `exponent(m)` halved m one binade at a time and stopped when a halving did not decrease m, taking that for a non-finite m.
  - **The wrong exponent:** near the ends of a posit with es = 2, or a takum, not every binade is representable, so m·½ can round back to m. The search then stopped early, often at e = 0, and the rotation squared unscaled values. Rerunning the Givens and Householder study against 5.22.0 measured `givens_rotation` at 2.0×10⁹⁰ ε in posit<64,2> and 7.1×10⁷² ε in takum<8>, against 1 ε for the power-of-two remedy it adopted (stillwater-sc/mp-numerics#21).
  - **The cost:** both `exponent()` and `scale()` took one multiplication per binade: 88 ms per call for cfloat<256,19> near 2²⁰⁰⁰⁰⁰. The study's full run went from about 4 minutes to 2.2 hours.
  - **The fix:** the fallback uses two ladders of exact powers, 2^(2^i) and 2^−(2^i), each rung the square of the one before, kept while the square is exact, and built once per type. A type that converts to `double` (all of Universal's do) has its exponent read from that conversion, which is exact inside double's range; the rungs only bring m into that range, so cfloat<256,19> takes about 0.5 ms instead of 88. Stepping alone would not do: near takum<8>'s maxpos its values lie farther apart than its largest exact rung, 2^8, so m / 2^8 rounds back to m. A type with no conversion is stepped by the rungs, and a step that leaves m unchanged ends the search. `scale()` multiplies once by 2^k, taken from `double` where it is a value of T, otherwise formed from the rungs, so it still rounds once.
  - **Checked against Universal:** `exponent()` now agrees with mp-numerics' `binary_exponent` for posit<16,2> and posit<64,2> out to their ends (2⁵⁶ gives 52, the old fallback 0), for takum<8> (2²⁵⁰ gives 239, against 0), and for cfloat<128,15> and cfloat<256,19>. In each of those cases `givens_rotation` returns the remedy's c and s.
  - **What changes:** the `std::floating_point` types keep `std::ilogb` and `std::ldexp`, so their results are unchanged. A user-defined type gets the same exponent wherever the old search found the right one.

- **Householder factorizations store the reflector's β as the pivot** (#678). The default `qr_factor`, `lq_factor` and `hessenberg_factor`, and `eigen_symmetric`'s tridiagonalization, applied each reflector to its own pivot column (or row), so the pivot was recomputed as x₀ − τ(vᵀx) instead of set to the β the reflector maps x onto.
  - **In fixed point**, the products v(i)·x(i) of a column near the type's resolution round to zero, so the pivot came out exactly 0 although β is representable, and `qr_solve` divided by it.
  - **Found by** the decompositions study (stillwater-sc/mp-numerics#20). After `qr_factor`, `qr_solve` divided by zero in 72 of 404 fixpnt<16,8> least-squares problems and 12 of 558 fixpnt<32,16> problems; with β stored, none do. Universal's fixpnt reports a division by zero by printing and returning maxpos, so the study first saw it as a forward error of 426 (stillwater-sc/universal#1894).
  - **The fix** stores β, as LAPACK's xGEQR2, xGELQ2, xGEHD2 and xSYTD2 store `dlarfg`'s, and applies the reflector to the trailing columns (or rows) only.
  - **What changes:** in float and double the pivots, and what is computed from them (the solution of `qr_solve`, Schur forms, eigenvalues), move by a rounding; they aren't bit-identical. Q is unchanged. The LAPACK and textbook paths are unaffected.

### Added

- **`householder_reflector(x)`** returns `{v, tau, beta}`, with H x = beta e₁ (#678). `householder(x)` delegates to it and still returns `{v, tau}`, so existing structured bindings compile unchanged. When tau == 0, beta is x(0).

### CI

- **The PowerShell parse test is skipped on Apple platforms** (#682). On the macos-latest runner image, launching `pwsh` fails in LaunchServices with a timeout before it parses anything, and leaves orphaned `pwsh` processes, so `bench_powershell_parse` failed on main from the #679 merge on. The Linux and Windows runners still parse the same harnesses.

### Documentation and maintenance

- **A daily QA sweep for scheduled runs**: the `/qa-sweep` skill and the read-only `qa-reviewer` agent, synced into `.claude/skills/` and `.claude/agents/` from the `qa-sweep` plugin in [stillwater-sc/claude-plugins](https://github.com/stillwater-sc/claude-plugins), with MTL5's build commands, area rotation, sanitizer pass and review focus in `.claude/qa-sweep.md`. Each run builds and runs the unit tests, reviews the commits since the last sweep, takes a deep pass over one of eleven areas in rotation with ASan and UBSan, and files its findings as one issue labelled `qa-sweep`. It does not edit, push or comment; the next run finds its starting commit in the last sweep issue.

- **The Givens/Householder study and history pages give the study's type count as 57, not 65.** The results they report (stillwater-sc/mp-numerics@382bcea) cover 57 types; 65 was a miscount carried over from the study's README.

- **The docs site links to the mp-numerics site** (stillwater-sc/mp-numerics#22): a "Studies across number systems" section on the landing page, a Related sidebar group with mp-numerics and Universal, and links from the Givens/Householder study and history pages to the published studies.

- **The docs site's "Edit page" links point at the source files.** Starlight joins `editLink.baseUrl` with the generated `src/content/docs/` path, so every link went to a file that does not exist, such as `docs/src/content/docs/getting-started/index.md`. `sync-content.mjs` now gives each page an `editUrl`: `docs/<page>` for the synced and site pages, and the file itself for those synced from outside `docs/`: `CHANGELOG.md`, `benchmarks/README.md` and the others. All 85 pages' links now resolve to tracked files. The same fix went into mp-numerics' new site (stillwater-sc/mp-numerics#23).

- **Session log for 2026-11-01**: `docs/sessions/2026-11-01-the-docstring-still-said-q-equals-i.md`. Covers the 5.22.0 tag and its rollout to the peer repos:
  - mtl5-python moves to MTL5 v5.22.0 (mtl5-python#120), and its 5.22.0 is on PyPI;
  - mp-dsp's headers-only fallback moves from v5.12.0 to v5.22.0 (mp-dsp#219);
  - mp-dsp-python's floor and pin move to 5.22.0 (mp-dsp-python#136).

  Every repo built against 5.22.0 and every bump PR's CI passed; the local runs' only failures were environmental, as the log records per repo. No binding source changed. What went stale was the text: mtl5-python's tests, docstrings and a comment still described the narrow formats' Q = I fallback, which #675 removed.

## [5.22.0] - 2026-11-01

The plane rotations and reflectors that QR, LQ, GMRES, MINRES and the symmetric eigensolver are built on now hold up across the element type's whole range and precision. A study of Givens rotations and Householder reflectors in 65 number systems, published with this release (#667–#670), found that the forms MTL5 used fail where a type is narrow, tapered or near its range limits. Givens rotations now scale by an exact power of two before squaring (#673). Inside the old range the results are bit-identical under separately rounded arithmetic (FMA contraction can move them by an ulp); outside it, the old form returned inf, 0 or NaN. `householder()` now reflects onto LAPACK `dlarfg`'s sign, which bounds every entry of v by 1 (#675).

**One breaking change:** R's diagonal in `qr_factor`, and L's in `lq_factor`, is now −sign(x₀)·‖x‖, the sign LAPACK's `geqrf` gives, instead of non-negative. Q·R = A is unchanged. `qr_normalize_signs` and `lq_normalize_signs` restore the old convention.

### Changed

- **BREAKING: `householder()` reflects onto LAPACK's sign, so R's diagonal is −sign(x₀)·‖x‖** (#672). The real default reflector used Parlett's v₀ = −σ/(x₀ + ‖x‖) for x₀ > 0 and reflected onto +‖x‖, which made R's diagonal non-negative. It now takes `dlarfg`'s sign, as LAPACK `geqrf`, the textbook form and the complex path do, with sign(0) = +1.
  - **What changes for callers:** wherever a pivot entry is ≥ 0, `qr_factor`'s R(k,k) and the matching column of Q change sign, and so do `lq_factor`'s L(k,k) and the matching row of Q, and the Hessenberg reduction's subdiagonal. Q·R = A and Q's orthogonality hold either way, so only code that reads those signs, or compares Q, R or L entrywise, is affected. The complex path changes only where Re(x₀) = 0, which now takes −‖x‖, as `zlarfg` does.
  - **Why:** for a small tail Parlett's v₀ is small and v(1) ≈ −2x₀/x(1) is large, and a tapered or fixed-point type has few bits there. The Givens and Householder study measured worst orthogonality on its tail sweep of 8.0×10⁵ ε for posit<64,2>, 512 ε for posit<32,2> and 2.4×10³ ε for fixpnt<32,16>, against 4.1, 3.8 and 2.8 ε with `dlarfg`'s sign, where every |v(i)| ≤ 1; double goes from 7.4 to 4.0 ε. In a fixpnt<16,8>-like type, the first column of mtl5-python's QR fixture now keeps a reflector accurate to the type's 2⁻⁸ resolution, where #662 had to fall back to H = I.
  - **One convention:** the generic `qr_factor` and the `geqrf` path of a LAPACK build now give the same R, signs included; they disagreed wherever x₀ > 0.
  - **To keep the old convention,** `qr_normalize_signs(Q, R)` and `lq_normalize_signs(L, Q)` (new) negate rows of R, or columns of L, and the matching parts of Q to make the diagonal non-negative, which for a full-rank A is the unique such factorization. `generators::randorth` uses it, so the distribution of its Q is unchanged.
  - **The reflector also scales x by an exact power of two** instead of dividing by max |xᵢ|, through `math::pow2_scaling` (#671), so the scaling rounds nothing. A complex x is still divided by max |xᵢ|.
  - Documented in `docs/numerical/householder-reflector-forms.md`.
- **Givens rotations scale by an exact power of two** (#671, #673). `apply_givens_rotation` (GMRES's Hessenberg QR), MINRES, and `eigenvalue_symmetric`'s implicit QR step and Wilkinson shift formed r = sqrt(a² + b²) unscaled. The squares overflow once |a| passes sqrt(max) and underflow below sqrt(min), so the rotation was correct on only about half of each type's exponent range: in double, ‖x‖ from 2^−533 to 2^509 of 2^−1074 to 2^1023. They now scale a and b by 2^−e, where 2^e ≤ max(|a|, |b|), so the squares sit near 1.
  - **Measured** in the Givens and Householder study, worst ‖QᵀQ − I‖ over the whole exponent range: double 1.46 ε, posit<64,2> 2.01 ε, takum<64> 3.65 ε, dd 3.79 ε. LAPACK's `lapy2` max-scaling and `dlartg` safe scaling each fail somewhere in those four types, by up to 10³¹ ε.
  - **Results:** in a binary type the scaling rounds nothing, so float and double results inside the old band are bit-identical under separately rounded arithmetic. Only inputs where the old form overflowed, underflowed or lost bits change. `eigenvalue_symmetric` of a tridiagonal scaled by 2^600 now gives its eigenvalues, where it returned NaN.
  - **The Wilkinson shift's** b²/(δ + sign(δ)·hypot(δ, b)) is now b·(b/(…)). Once the hypot no longer overflowed, b·b overflowed on its own.
  - Complex and non-finite inputs keep the unscaled formula.

### Added

- **`math::pow2_scaling<T>`, `math::givens_rotation` and `math::scaled_hypot`** (`<mtl/math/pow2_scaling.hpp>`, #673). `pow2_scaling<T>` is a customization point with `exponent(m)` and `scale(x, k)`.
  - The built-in floating-point types use `std::ilogb` and `std::ldexp`.
  - Any other type gets an exact halving-and-doubling fallback that forms 2^k once and multiplies by it, so a tapered type rounds once.
  - A number library can specialize the trait with its own exact `ldexp`, for example for Universal's dd and qd, whose multiplication near DBL_MAX overflows to NaN (stillwater-sc/universal#1881).
- **`qr_normalize_signs(Q, R)` and `lq_normalize_signs(L, Q)`** (#675). They make the diagonal non-negative on the explicit factors, which for a full-rank A is the unique such factorization.

### CI

- **The macOS jobs move off the retiring macOS 14 image** (#674). GitHub retires `macos-14` on 2026-11-02 and fails jobs on it during scheduled brownouts until then (actions/runner-images#13518). The base job moves to `macos-15`, and the "latest" job from `macos-15` to `macos-26`. mtl5-python and universal_dtypes moved too, with their wheels' `MACOSX_DEPLOYMENT_TARGET` pinned at 11.0, the tag of every macOS wheel they have published.

### Documentation

- **The history of Givens rotations and Householder reflectors** (`docs/algorithms/givens-householder-history.md`, #667), from Jacobi and Givens to LAPACK's `dlartg` and `dlarfg`.
- **Animated figures** of the plane rotation, the reflector, QR fill-in, bulge chasing and orthogonality drift (`docs/algorithms/givens-householder-pictures.md`, #668), with their generator, `tools/givens_householder_svg.py`.
- **An interactive explorer** that applies a rotation or reflector in emulated number formats (`docs/site/algorithms/givens-householder-explorer.mdx`, #669). Its arithmetic is tested against vectors from the Python generator.
- **Givens and Householder across 65 number systems** (`docs/algorithms/givens-householder-study.md`, #670): the results of stillwater-sc/mp-numerics#13 for the rotation and reflector forms MTL5 and LAPACK use, and the source of #671 and #672. The explorer's reflector now rounds in `qr_factor`'s order (#670).

## [5.21.0] - 2026-10-29

Matrix functions arrive, generic in the element type. `expm` is the matrix exponential by scaling and squaring, with its Padé degree chosen from the element type's unit roundoff (#651). `schur` is the real Schur decomposition, built on the Francis loop `eigenvalue()` already used (#655). `sylvester` solves A X ± X B = C by Bartels–Stewart on top of it (#657). All three run for user-defined number types such as Universal's posits, takums, LNS and double-double, and dispatch to LAPACK for `float` and `double`. `gemmt` forms one triangle of a product known to be symmetric, and `congruence` builds A P Aᵀ and K diag(r) Kᵀ on it, the terms of a Kalman covariance update (#656, #660). The thread pool becomes public API, with a cross-library shared pool and a mutex-free `spin_pool` for real-time loops (#630, #639, #636), and a vendor BLAS called inside an MTL5 region now runs on one thread (#640).

Two fixes change results in the last bits: `ldlt_factor`'s default path (#421) and the Householder β (#658, #662). `mm_read_dense` now sums duplicate coordinates, as `mm_read` and SciPy do (#653).

### Added

- **`expm`, the matrix exponential, with the Padé degree chosen from the element type's precision** (#650, #651). Scaling and squaring with Padé approximants (Higham 2005), with the α_p scaling, the ℓ correction and the exact triangular entries of Al-Mohy and Higham (2009, Algorithm 6.1). The norms of A⁸ and A¹⁰ are bounded from the exact norms of A², A⁴ and A⁶, which can only increase s, instead of being estimated with `normest1`.
  - **θ_m follows the element type:** tables for nine unit roundoffs, from bfloat16 to binary256, generated by `tools/expm_theta.py`, which first reproduces Higham's double values. Each θ_m is capped where the bound on κ(q_m) reaches its value at Al-Mohy and Higham's θ₁₃ = 4.25.
  - **`detail::machine_epsilon` and `detail::unit_roundoff`** (`<mtl/detail/unit_roundoff.hpp>`) measure the epsilon of a type without `numeric_limits`; `default_eigen_tolerance` delegates to them.
  - Tested against closed forms, the identities exp(A) exp(−A) = I and exp(2A) = exp(A)², and a 60-digit mpmath reference for double, float, `long double` (including binary128 on aarch64), `std::complex<double>` and a scalar without `numeric_limits`. `docs/algorithms/matrix-functions.md` covers what a matrix function is, how MTL5 computes this one, and its history.
- **`schur`, the real Schur decomposition, and `rsf2csf`** (#650, #655). `schur(A)` returns `{Q, T}` with A = Q T Qᵀ, Q orthogonal and T quasi-upper-triangular, its 2×2 blocks in LAPACK's standard form. `rsf2csf(Q, T)` turns that into the complex triangular form, scaling each 2×2 discriminant so that entries near 1e200 or 1e−200 give no NaN.
  - **One Francis loop:** the double-shift QR iteration moves from `eigenvalue()` into `detail/francis_qr.hpp`. The eigenvalue-only form is the old loop, and `eigenvalue()` is bit-identical before and after on 864 cases (gcc and clang). The Schur form is EISPACK's hqr2: it updates all of T, accumulates Q, and standardizes each 2×2 block with a port of LAPACK's `dlanv2`. `hessenberg_extract_Q` forms the Hessenberg reduction's Q.
  - **Generic:** the in-house path uses only `+ − × ÷`, comparisons, and `abs` and `sqrt` found by ADL. It deflates at the type's own epsilon and scales A by a power of two to max |a_ij| in [1/2, 1]; without that scaling, entries near 1e200 or 1e−200 did not converge. `dense2D<float/double>` dispatch to LAPACK `gees`.
- **`sylvester` and `sylvester_triangular`: A X ± X B = C** (#650, #657). `sylvester_triangular` takes A and B in Schur form and runs the block back substitution of Bartels–Stewart, as LAPACK `trsyl` does, solving each block of at most 2×2 unknowns with complete pivoting (`dlasy2`). Pivots at or below `trsyl`'s smin are replaced by it and reported in the result's `perturbed` flag. `sylvester` reduces general real A and B with `schur`, transforms C, solves and transforms back.
  - **Real or complex, any element type;** dense `float`/`double` and `complex<float/double>` dispatch to `?trsyl`, the complex ones only for strictly triangular A and B.
  - **Overflow is reported, not returned:** both functions return the true X or throw `std::overflow_error`, and reject NaN or infinite input with `std::invalid_argument`. `sylvester_triangular_scaled` returns `{X, scale, perturbed}` with A X ± X B = scale · C, as `trsyl` does.
  - **Measured** relative residual, in units of each type's ε, worst of 54 equations (`sylvester_triangular` / `sylvester`): float and double ≤ 0.41 / ≤ 2.7, bfloat16 0.45 / 1.8, half 0.39 / 1.6, posit<32,2> 0.26 / 2.1, takum<32> 0.75 / 4.0, lns<32,22> 0.35 / 2.2, dd 0.11 / 3.2, posit<64,3> 0.31 / 2.5. See `docs/algorithms/sylvester.md`.
- **`gemmt`, the triangular-output product, and `congruence`** (#656, #660), requested by branes-ai/cortex for the covariance updates of its MSCKF. `<mtl/operation/gemmt.hpp>`.
  - **`gemmt(alpha, A, B, beta, C, uplo, fill)`** forms one triangle of C = αAB + βC, half the multiply–adds of `mult`, and mirrors it (the default) or leaves the other triangle (`gemmt_fill::keep`). B may be dense, `trans()` of one, or `trans()` of a `compressed2D`, which walks only stored entries. α and β are converted to C's element type and follow BLAS: with β = 0 C is not read; with α = 0 A and B are not read. With β ≠ 0 and the mirror, C must be symmetric. On the generic path the triangle is bit-identical to `mult`, and an `Accumulator` sums each entry as `mult<Acc>` does.
  - **`congruence(A, P, C)`** computes C = A P Aᵀ as T = A P with `mult`, then `gemmt(T, Aᵀ)`; A may be dense or `compressed2D`, and dense and CRS A give the same bits. The α/β form accumulates, and `congruence(alpha, K, r, beta, C)` computes α K diag(r) Kᵀ + βC for the Joseph form's K R Kᵀ term.
  - **BLAS:** `?gemmt` is an extension, so configure links and runs a small `dgemmt_` call and defines `MTL5_BLAS_HAS_GEMMT` only if the answer is right. OpenBLAS 0.3.26 (Ubuntu 24.04) exports it with its `lda`/`ldb` checks swapped and rejects valid calls, so on it `gemmt` keeps the generic path. A row-major C is computed as Cᵀ = BᵀAᵀ.
  - **Measured** (i7-12700K, one pinned core, d = 200, `benchmarks/bench_congruence.cpp`): generic `congruence` takes 1819 µs against 3542 µs for `mult(mult(A, P), trans(A))` plus a symmetrize, and 0.73–0.78× the time of the best two-product form from d = 60 up. With OpenBLAS it takes 446 µs against 2545, mostly from no longer passing `trans(A)`, which `mult` cannot hand to BLAS. With A = Φ ⊕ I as a `compressed2D`, it takes 60 µs. Adopters moving from `mult` plus `(C + Cᵀ)/2` see last-bit differences.
- **The thread pool is public API: `mtl::parallel::thread_pool`, with `pool()` and `configure()`** (#630). Code built on MTL5, such as synapse's quantized matmul and attention kernels, can run its parallel work on the pool MTL5's own kernels use, and so share one set of workers instead of oversubscribing the cores. The header is `<mtl/parallel/thread_pool.hpp>`, and its contract is documented there and in `docs/algorithms/on-node-threading.md`:
  - the caller runs tid 0, and `run` blocks until every tid completes;
  - every task's writes happen-before the caller's next action;
  - nested or concurrent regions run serially.

  `mtl::detail::thread_pool` and `<mtl/detail/thread_pool.hpp>` remain as aliases, so existing callers compile unchanged.
  - **`run()` and `parallel_for()` no longer allocate**, whatever the task captures. The task used to be copied into a `std::function`, once by `run` and again by each worker. That was allocation-free only while the wrapping lambda fitted the standard library's small buffer, which the standard does not promise. The pool now holds a pointer to the caller's callable plus a function pointer. A test replaces global `operator new` to check this with a 256-byte capture. `parallel_reduce` and `parallel_accumulate` still allocate their per-chunk partials, and are documented as doing so.
  - **`configure(threads)`** sizes the pool from code. It applies only before the pool's first use, overrides `MTL5_NUM_THREADS`, is clamped to the hardware concurrency in the same way, and returns `false` once the pool exists. Before this, an application had to `setenv` before first use.
  - **A per-call team cap.** `parallel_for`, `parallel_reduce` and `parallel_accumulate` take `max_threads` before the body (`0`: the whole pool), so a caller can run below the pool's size without partitioning by hand through `run`. The existing signatures and their behaviour are unchanged.
  - A real-time variant, with mutex-free dispatch and a spin-then-sleep wait, is `spin_pool`, below (#636).
- **One thread pool across shared libraries: `MTL5::shared_pool`** (#639). Header-only MTL5 gives each shared object built with `-fvisibility=hidden` and each Windows DLL its own copy of the pool. Python extension modules built with nanobind or pybind11 are built that way, so two such modules in one process started two pools. Each pool was sized from `MTL5_NUM_THREADS`, and `configure()` reached only one of them.
  - The new CMake option `MTL5_SHARED_POOL_LIBRARY` (default off) builds and installs `mtl5_pool`, a small shared library that holds the process's one pool. Modules that link `MTL5::shared_pool` get `MTL5_SHARED_POOL` defined. Their `pool()` and `configure()` then use that pool, looked up once per module, so `run()` stays inline.
  - `<mtl/parallel/shared_pool_definition.hpp>` provides the same definition for builds that do not use MTL5's CMake.
  - The exported functions carry a layout version (`_v1`), so a module built against an incompatible pool header fails to link.
  - A test loads two hidden-visibility modules, which are DLLs on Windows, and checks that they and the executable share one pool, its configuration and its busy state. A third module, built without the macro, shows that it keeps a pool of its own.
  - The default header-only build is unchanged.

- **A vendor BLAS called inside an MTL5 parallel region runs on one thread** (#640, #645). A region thread that calls MKL or BLIS used to have that library start a full team of its own, so an 8-thread region ran 64 threads on 8 cores. The BLAS and LAPACK wrappers and the CHOLMOD/SPQR calls now limit the vendor to one thread on region threads, once per region thread, and restore the caller's setting when the region ends. Calls made outside a region keep the vendor's threads.
  - **Which vendors:** configure identifies the linked vendor from its exported symbols. MKL is capped with its thread-local `MKL_Set_Num_Threads_Local`. BLIS is capped only where configure measures its thread setting to be per-thread (BLIS 1.0 and later; BLIS 0.9's setting is process-wide), and the status line says which. CHOLMOD's `nthreads_max` and SPQR's `SPQR_nthreads` are capped where `cholmod_common` has them.
  - **OpenBLAS is not capped**: its only setting is process-wide, so capping it in a region would also serialize direct calls. `docs/algorithms/on-node-threading.md` describes the two working setups, either MTL5 threaded with `OPENBLAS_NUM_THREADS=1` or OpenBLAS threaded with MTL5 at one thread.
  - **Measured** (i7-12700K, 64 dgemms in an 8-thread region, vendor team 8, median of 3 rounds, `benchmarks/bench_vendor_nested.cpp`): BLIS 1.1 goes from 0.1 / 0.6 / 3.0 to 405 / 457 / 507 GFLOP/s at n = 128 / 256 / 512, and MKL 2026.1 goes from 328 / 338 / 381 to 499 / 468 / 513. OpenBLAS uncapped is erratic (102–407 across rounds); at one process-wide thread it holds 462 / 430 / 486.
  - New in `<mtl/parallel/thread_pool.hpp>`: `detail::in_region()` and `detail::on_pool_worker()`, shared across modules under `MTL5::shared_pool`.

- **`mtl::parallel::spin_pool`: a pool for callers in a real-time loop** (#636, #647). It has `thread_pool`'s interface and contract, but nothing in `run()` takes a lock, so a preempted worker never holds anything the caller needs and the pool has no priority inversion. The header is `<mtl/parallel/spin_pool.hpp>`.
  - **How it hands off:** dispatch is one atomic store of a word holding a 48-bit generation and the team size. A waiting worker spins (a CPU pause, and a yield every 64th iteration), then sleeps in `std::atomic::wait`. The join is an atomic countdown that the caller spins on, then waits on. A thread notifies (`notify_one`/`notify_all`) only when another is actually asleep. `std::atomic::wait` is a futex on Linux and `WaitOnAddress` on Windows.
  - **Selecting it:** `-DMTL5_POOL_SPIN` makes `mtl::parallel::pool()`, and so MTL5's kernels, use the process-wide `spin_pool`, as a direct call with no virtual dispatch. The environment variable `MTL5_POOL_SPIN` sets the spin in iterations (default 4096, about 140 µs on an Alder Lake P-core; `0` sleeps at once). Under `MTL5::shared_pool` the spin pool is shared across modules too.
  - **Kernels now call `parallel::pool()`** instead of `thread_pool::instance()`; without the macro that is the same pool. The chunked loops are shared `detail::` function templates, so a kernel partitions its work identically on either pool, and `thread_pool`'s behaviour is unchanged.
  - **Measured** (i7-12700K, P-cores pinned, T = 2–8, `benchmarks/bench_pool_latency.cpp`): a back-to-back region takes 0.23–0.48 µs at the median against `thread_pool`'s 3.0–6.1 µs. In a 1 kHz loop the default spin runs out within the gap, so every pool pays the kernel's wake-up (11–16 µs median); a spin longer than the gap holds the loop at 0.7–1.1 µs median and 1.0–1.4 µs p99, at the cost of those cores spinning continuously.
  - **What it cannot bound** is written out in the header and in `docs/algorithms/on-node-threading.md`: the wake-up of a sleeping worker, and a worker preempted mid-region. Pinned, reserved cores and a real-time scheduling class are the deployment's part.
  - Under `MTL5_POOL_SPIN`, calling `thread_pool::instance()` directly starts a second pool beside the kernels' pool; go through `pool()`.

- **Arduino Ventuno Q benchmark profiles** (#642, #644): a blocking A/B profile pinned to the board's Cortex-A78C cores (found from `/proc/cpuinfo` rather than assumed), and register-tile sweep profiles for the Ventuno Q, the Jetson Orin Nano and the Ryzen 9 8945HS. `MTL5_GEMM_MR_OVERRIDE=<n>` sets `mr` alone so a sweep holds the cache blocks fixed.

### Changed

- **The NEON GEMM register tile grows from 6 × nr to 8 × nr** (#643, #644): 8×4 for fp64 and 8×8 for fp32 on aarch64. AVX-512 keeps 6×16. The tile derivation had assumed AVX2's 16 vector registers on every ISA; `hw_traits` gains `acc_vectors`, and aarch64 now gets 32 registers with a 16-accumulator budget.
  - **Measured** on the Ventuno Q (4× Cortex-A78C, `mr` swept at fixed nr/kc/mc/nc, geomean ratio to `mr = 6`): fp64 8×4 is 1.174× at T=1 and 1.102× at T=4, and no shape is below 1.06. fp32 8×8 is 1.170× and 1.219×. Single-core fp64 goes from 8.3 to 9.7 GFLOP/s, 57% of peak.
  - **Why not 3/4 of the register file:** 12×4 would have regressed T=4 by up to 16%. On the 64-row shapes, each of four threads gets a 16-row block, which 8-row panels tile exactly and 12-row panels cover with 24 rows of work.
  - **AVX-512 is unchanged** because no tile cleared a 5–40% round-to-round spread on Zen 4 under WSL2. The Jetson and other aarch64 cores also move with this change and are not yet measured. `MTL5_GEMM_TARGET_REGISTER_FILE` (the rejected 3/4 candidate) and a `tile6` arm remain measurable.

### Fixed

- **`ldlt_factor` no longer reports a zero pivot that `ldlt_bk_factor` and `cholesky_factor` don't see** (#421). Its default path formed each diagonal term as `(L(j,k) * L(j,k)) * D(k)`: the square of an already-rounded multiplier, scaled afterwards. On an SPD float matrix whose Schur complement is under 2 ulps of the diagonal, that landed exactly on `A(j,j)` and returned `j + 1`, while `ldlt_bk_factor` factored the same matrix without an interchange. The default paths of `ldlt_factor` and `ldlt_h_factor` now do what their comment always described: form `v(k) = L(j,k) * D(k)` (conjugated for LDLᴴ) once per column, and subtract `L(·,k) * v(k)`. That is the association `ldlt_bk_factor` and the accumulator kernel already use, and it saves a multiply per inner-loop term.
  - **Results change in the last bits** for float and double input to the default path, since the products round differently. A matrix that factored before still factors, except possibly one sitting on a pivot that is zero to rounding either way. The accumulator paths (`ldlt_factor<Acc>`) are unchanged, and the default path's `D` now matches `ldlt_factor<T>`'s bit for bit (`L` still sums before subtracting, as before).
  - The issue's own caveat stands: this changes a one-rounding coin flip on pivots within a couple of ulps of zero. Further into ill-conditioning, no association helps.
- **GEMM with an empty dimension passed a leading dimension of 0 to BLAS** (#645). BLIS rejects that ("parameter number 10 had an illegal value") and leaves C untouched, so `mult` with k = 0 did not zero C under BLIS. Every leading dimension is now at least 1.
- **`analyze_blocking_ab.py` called a null run a match** (#642). On a board whose kernel lists cache levels without sizes, every detecting arm fell back to the compile-time model, and the analyzer reported "its caches already match the compile-time model". It now says that detection found nothing.
- **Highway's CMP0111 deprecation warning** no longer prints on every configure with `MTL5_WITH_HIGHWAY=ON` (#642).
- **`mm_read_dense` sums duplicate coordinates** (#653). It assigned each coordinate entry, so a file with two entries for the same (row, col) kept only the last: 2 then 3 read as 3, where `mm_read` and SciPy give 5. Symmetric files did the same at both mirrored positions. Reported by a user through the mtl5 5.19.2 Python package, which calls this reader.
- **The Householder β no longer squares v₀** (#658). The real path formed β = 2v₀² / (σ + v₀²). For a tail small against x(0), v₀² underflows or loses its bits in a type with little range below 1: the Hessenberg reduction of a half-precision matrix with a 2% tail had a backward error of 101 n ε (posit<16,1>: 389 n ε). σ + v₀² is exactly −2‖x‖v₀, so β = −v₀/‖x‖, as `dlarfg`'s τ; a tail below half an ulp of x(0) returns the identity explicitly. Found by the `sylvester` accuracy table, whose half and posit<16,1> outliers went from 57 and 215 ε to 1.6 and 4.7 ε. float and double change in the last bits of β.
  - **A reflector the type cannot hold is the identity** (#662). The new β no longer underflowed to zero where the old one had, and in 8-bit floats and fixed point that exposed reflectors the type cannot represent: on mtl5-python's 8×8 QR fixture, fp8 gave NaN and fixpnt<16,8> an orthogonality error of 7.8. `householder()` now evaluates β vᵀv, which is 2 for an exact reflector, and keeps the reflector only when its distance from orthogonal is at most ‖tail‖/‖x‖, the cost of leaving the column alone. Those types are back to 5.20.0's finite, degenerate results (Q = I), and half and posit<16,1> keep the gain: QR residual 0.00998 → 0.00212 and 0.00918 → 0.00406. posit<64,3>, whose `sqrt` is accurate only to double (stillwater-sc/universal#1846), goes from 29 to 2.5 ε in the `sylvester` table. Found by building mtl5-python against the release candidate.

### Documentation

- **One thread pool per process or one per component** (`docs/design/concurrency-runtime-ownership.md`, #638): the design question behind `MTL5::shared_pool`, weighed before #639 was built.
- **Quaternions, Lie algebras and matrix functions, assessed for MTL5** (`docs/other/quaternions-lie-algebras-matrix-functions.md`, #649): neither a quaternion type nor Lie-group classes belong in MTL5, but the matrix functions those layers need do, with Padé degrees chosen from the scalar's precision. That assessment is the plan #650 tracks.
- **`docs/algorithms/matrix-functions.md`** (#651), the `schur` section of `docs/algorithms/eigenvalues.md` (#655), **`docs/algorithms/sylvester.md`** with the accuracy table remeasured after #658 (#657, #659), and **`docs/algorithms/gemmt.md`** (#660).
- **The origins of gemmt** (`docs/algorithms/gemmt-origins.md`, #661): the Joseph-stabilized covariance update (Bucy and Joseph, 1968), why classical Level-3 BLAS has no routine for its terms, and how the GEMMT extension arrived across MKL, BLIS, OpenBLAS and reference BLAS.

## [5.20.0] - 2026-10-22

Block-quantized data becomes a first-class operand. `mat::block_matrix_view` is a read-only `Matrix` over the encoded bytes of a block-quantized format, parameterized by the new `BlockScheme` concept, with the OCP MXINT8 and MXFP4 schemes in-tree (#629). A scheme can plug in a fused gemv whose working memory the caller supplies. `simd::reduce_dot_block_scaled` is the inner-product kernel such formats need: each block's exact integer sum is scaled in-register, with one horizontal reduce per call (#628). The threaded GEMM now chooses its ic step by micro-panels, 3–16% faster on the configurations it changes, measured on three machines, and slower on none (#458).

Everything new is additive. The GEMM change alters only how rows are split into blocks, not the order of any sum.

### Added

- **`mat::block_matrix_view`: a read-only `Matrix` over block-quantized storage** (#629), parameterized by the new **`BlockScheme`** concept: block geometry (`block_size`, `block_bytes`) plus a reference `decode` of one block's raw bytes, and optionally `decode_element`. The view is non-owning (typically over a memory map), row-major with blocks along rows, and read-only, and its constructor checks the shape. Elements read as decoded `float`; `block(r, b)` and `row(r)` expose the encoded bytes.
  - **Operations:** `convert` to a dense matrix and `mult(A, x, y)` / `A * x` decode a row at a time, threaded over rows and independent of the thread count. A scheme can plug in a fused gemv by specializing `mtl::block_kernels<S>`, which `mult` uses for contiguous `float` vectors with no explicit `Accumulator`. The kernel's working memory (typically the quantized `x`) is the caller's: `mult(A, x, y, scratch)` passes it through, sized and aligned by `block_gemv_scratch_bytes<S>` and `block_gemv_scratch_alignment<S>`, and `mult(A, x, y)` allocates it for the call.
  - **In-tree OCP MX schemes**, Universal-free: `mx::mxint8` (E8M0 scale plus 32 × INT8, q/64) and `mx::mxfp4` (E8M0 plus 32 × FP4 E2M1, in GGML's `block_mxfp4` nibble order, so gpt-oss GGUF data can be viewed in place). A scale of 0xFF is NaN. Under the largest scale, elements of magnitude 2 or more decode to infinity, since they exceed float's range.
  - Design notes: `docs/architecture/containers/block-matrix-view-architecture.md`. The encode direction (quantizing activations into a block format) is a follow-up.

- **`simd::reduce_dot_block_scaled`: block-scaled integer dot products** (#628). Computes `Σ_b scales[b] · Σ_{j∈b} a_j·x_j` over consecutive blocks, the inner product of block-quantized formats (GGML Q4_0/Q8_0/Q4_K/Q6_K, OCP MXINT8, 16-wide NVIDIA-style blocks), with the caller supplying decoded float scales. Each block's exact integer sum stays in vector lanes and is converted and scaled in-register, with one horizontal reduce per call instead of one per block. It takes `reduce_dot_widen`'s operand pairs, and blocks of any length; the part that isn't a multiple of the SIMD step is summed as a scalar.
  - **Contract:** each block's integer total is exact. Lane partial sums are converted and accumulated in float in an order fixed by block index, so the result is reproducible run to run on one target and equals the per-block loop up to float re-association across targets. Overflow is a per-block precondition (`Σ |a_j·x_j| < 2³¹`, or 2³² for the unsigned pairs), not "the sum wraps".
  - **New primitive:** `batch<float>::convert` from `int32_t` and `uint32_t` lanes, rounding as `static_cast` does. `widen_dot_accumulate` and `quad_dot_accumulate` are now documented as public building blocks for this pattern.
  - **Measured** (i7-12700K, AVX2, single thread, `benchmarks/bench_block_scaled_dot.cpp`): at block 32 it is 1.3–1.4× faster than one `reduce_dot_widen` per block in cache, and 1.15–1.4× faster at 4096×4096; at block 256 the two match. The numbers and their limits are in `docs/algorithms/mixed-precision-kernels.md`.

- **`#458` before/after profiles** `benchmarks/machines/{xeon-e5-2420,i7-12700k,ryzen-9-8945hs}-mc.sh` and a `legacymc` benchmark arm, with the three machines' data under `benchmarks/data/*-mc458`.

### Changed

- **The threaded GEMM chooses its ic step by micro-panels** (#458, #626). The serial path rounded `mc` down to whole `mr`-row panels; the threaded path rounded the ic block count up to a multiple of the thread count and kept whatever `mc` came out, so every block carried a padded partial panel. The Xeon's shipped threaded `mc = 32` against `mr = 6` ran 5.33 panels padded to 6. This is what made #458's multi-threaded `mc` curve W-shaped. The busiest thread's panel count fits that curve at r = +0.83; the block-count balance `balanced_mc` optimised fits at +0.23.
  - **Rule:** in the threaded path, `balanced_mc` keeps the block-count result unless a block size in `[ceil(mc_max/2), mc_max]` gives the busiest thread strictly fewer panels (new `detail::critical_panels`, closed form). Ties keep the old plan; the window stops it shrinking blocks into extra passes over packed B. The serial path, the #488 sub-tile fallback and `mr = 1` callers are unchanged. `MTL5_GEMM_LEGACY_BALANCED_MC` restores the old rule for diagnosis.
  - **Measured** (pinned, 4 interleaved rounds against the old rule built from the same tree): Xeon E5-2420 v2 all 16 changed plans faster by 7.5–16.2%, 2048³ T=6 45.3 → 52.6 GF/s; i7-12700K 12 of 13 faster by 3.1–9.2%; Ryzen 9 8945HS (Zen 4, WSL2) all 5 faster by 3.4–6.4%. None slower on any machine; T=1 unchanged everywhere. See `docs/performance/mc-critical-panels.md`.

### Fixed

- **`run_blocking_ab.sh` called `default` and `legacymc` a consistency pair** (#626). It compared configured kc/mc only; it now also keys on every row's `mc_used`. It also refuses an arm CSV with no complete data record, which previously compared equal to another empty one.

## [5.19.0] - 2026-10-20

The accumulator policy now reaches every reduction-bearing routine in the library (#585): the dense direct factorizations, Bunch–Kaufman, the four incomplete-factorization preconditioners, `spgemm`, `svd`, `sum` and `trace`, the sparse eigensolvers, and the multigrid transfers and cycle. Accumulator-typed `dot` and norms run on the thread pool through `merge`, and the accumulator GEMM is up to 23× faster. Three new accumulation tools join plain and FMA:
- `math::exact_accumulator<T>`, an in-library Kulisch accumulator for `float` and `double`;
- Ogita, Rump and Oishi's compensated Sum2/Dot2 as `compensated_accumulator<T>` (configuration 2c);
- their K-fold `sum_k` / `dot_k`, built on new error-free transformations.

The configuration 1/2/2c/3 accumulation matrix (#586) is measured, tested and published. Two preconditioner bugs are fixed, and matrix-free operators work in the Krylov solvers again.

Every new `Accumulator` parameter defaults to `void`, which runs exactly the code 5.18.0 ran. Three behaviour changes affect only callers who pass an accumulator explicitly; see Changed.

### Added

- **Accumulator policy for the dense direct factorizations** (#594, #595, #585). `lu_factor`, `lu_solve`, `lu_adjoint_solve`, `lu_apply`, `inv`, `cholesky_factor`/`_solve`, `cholesky_h_factor`/`_solve`, `ldlt_factor`/`_solve`, `ldlt_h_factor`/`_solve`, `ldlt_bk_factor` and `ldlt_bk_solve` take a leading `Accumulator = void`. A non-void accumulator skips LAPACK (`interface::accumulator_allows_blas_v`).
  - **LU and Bunch–Kaufman change loop order for it.** Their `void` factorizations are right-looking, where an entry is updated once per step and there is no single sum to hold. The accumulator paths are left-looking: Doolittle for LU, and a Bunch–Kaufman that forms each Schur column on demand from W = L·D. Each entry of the factor is one reduction, rounded once. Pivoting, storage and the `ipiv` encoding are the same as the `void` path's, so either solve reads either factor. The tests mix the factor of one path with the solve of the other.
  - **Solves form `b(i) − Σ` inside the accumulator** and round once before the division. Rounding the sum first, as `lower_trisolve` does, gave away the whole gain: every configuration landed near 1e-8.
  - **Effect** (float Hilbert(n), exact relative residuals; plain / fma / exact): LU n = 8 gives 2.8e-8 / 1.3e-8 / 2.9e-9, and `inv` n = 8 gives 1.7e-1 / 6.9e-1 / 3.8e-3. Cholesky of Hilbert(9) factors only with the exact accumulator.
  - **Cost:** the accumulator paths of LU and Bunch–Kaufman store an n × n workspace; see `docs/architecture/accuracy-architecture.md` §2.
- **Accumulator policy for the incomplete-factorization preconditioners** (#597, #598, #600, #603). `pc::ilu_0`, `pc::ic_0`, `pc::ilut` and `pc::ildl` take a trailing `Accumulator = void`, the class-template convention `pc::ssor` set.
  - **Factorizations:** ILU(0) and ILUT keep one accumulator per live entry of the row being eliminated. IC(0) and ILDL are already up-looking, so each entry is one reduction.
  - **Solves:** they form `b − Σ` in the accumulator. The adjoint and Lᵀ solves scatter into n accumulators, which is O(nnz), where the `void` path scans later rows.
  - **ILUT drop tests** read the single-rounded values, so with dropping, a different accumulator can keep a different pattern.
  - **Finding:** the length of the reductions decides whether an exact accumulator helps. On stencil patterns all configurations agree. On a dense pattern, where IC(0) and ILU(0) are Cholesky and LU, exact is 2–4× better at least. At Hilbert(9), IC(0) breaks down to NaN under plain and FMA but not under exact.
- **Accumulator policy for `spgemm`** (#604). A leading `Accumulator = void`, with one accumulator per touched column of the current row, mapped through a slot table so that at most nnz(C row i) are live. The pattern is unchanged.
  - With the exact accumulator every entry is correctly rounded. On a 40×60 · 60×40 cancelling product, plain misses at 584 of 1589 entries, FMA at 446 and exact at none.
  - A plain element-type accumulator gives the `void` bits, except that an entry whose only nonzero contribution is a −0 product comes back +0.
- **Accumulator policy for `svd` and `null_vector`** (#606). Every overload takes a leading `Accumulator = void`. It covers:
  - the one-sided Jacobi inner products, raw and scaled;
  - the Gram–Schmidt completion of U;
  - the Householder QR preconditioner and U's reflector back-application.

  The plane rotations stay in `value_type`, and a non-void accumulator skips `gesdd` and `geqrf`. The finding is no ordering: Jacobi's error comes from applying the rotations, not from the inner products that choose them.
- **Accumulator policy for `sum` and `trace`** (#607). Each element goes through `add_product(acc, x, 1)`, which is exact for every number system, so the protocol needs no `add` primitive. For a plain sum, configurations 1 and 2 are therefore bit-identical. The exact accumulator returns the correctly rounded sum.
- **Accumulator policy for the sparse eigensolvers** (#605). `sparse_eigs` and `sparse_eigs_shift_invert` take a leading `Accumulator`, and `shift_invert_operator` takes a trailing one. It reaches:
  - the LU factorization of A − σI and every solve that applies it;
  - Arnoldi's inner products;
  - for `sparse_eigs`, the matvec through `mult<Accumulator>`.
- **Accumulator policy for multigrid** (#608). `restrict` and `prolongate` take a leading `Accumulator`, and `multigrid<Value, Accumulator>` passes it to both transfers in the V- and W-cycles and to the cycle residual `r = b − A·x`, formed in the `b − Σ` shape. Smoothers remain the caller's choice (`smoother::*<Matrix, Accumulator>`). This completes #585.
- **Accumulator-typed reductions run on the thread pool** (#584). `dot`, `dot_real`, `two_norm` and `frobenius_norm` with an explicit `Accumulator` split across `thread_pool` when `mergeable_accumulator<Acc, Value>` holds, combining partials with `accumulator_traits::merge` (5.18.0) in chunk order.
  - **Determinism:** an exact accumulator gives the serial bits at every thread count. For a posit⟨32,2⟩ quire over 2²⁰ elements it went from 830 ms on one thread to 125 ms on eight, with identical bits.
  - Accumulators without a `merge`, and non-dense operands, stay serial. The new `detail::parallel_accumulate` and `detail::accumulate` carry it.
- **`math::exact_accumulator<T>`** (#612, #611), in `include/mtl/math/exact_accumulator.hpp`. The test-only Kulisch accumulator of #589 moves into the library: an exact sum of products of `float` or `double`, rounded once to nearest-even, with subnormals and overflow handled. Each object is 88 bytes for float and 544 for double: 10 or 67 64-bit limbs plus a non-finite flag.
  - **Non-finite inputs follow IEEE**, kept apart from the finite sum.
  - **Operand types:** `V` must be exactly representable in `T`. `long double` is excluded.
  - **Integration:** it plugs in through the ADL hook, so every accumulator-aware operation takes it, and its `merge` is exact.
  - **Docs:** `docs/architecture/exact-accumulator.md`.
- **Error-free transformations** (#614), in `include/mtl/math/error_free.hpp`: `two_sum`, `fast_two_sum`, Veltkamp `split`, `two_product_dekker` (exact up to `max` by rescaling) and `two_product` (FMA, moved from `accumulator_traits.hpp`, which includes the new header; `split_product` is kept as an alias). Each returns `exact_pair<T>{hi, lo}`.
  - `split` and `two_product_dekker` switch FP contraction off locally, since GCC's `-ffp-contract=fast` otherwise turns `split` into `(a, 0)` on any FMA target. Their test is built with `-ffp-contract=fast` so the ARM64 runners exercise the guard.
  - `-ffast-math` is unsupported. See `docs/architecture/error-free-transformations.md`.
- **`math::compensated_accumulator<T>`, configuration 2c** (#615). This is Ogita–Rump–Oishi Sum2/Dot2 as an accumulator, holding two `T`s. The result is as accurate as twice the working precision, rounded once. `mtl::dot` with it gives the bits of the paper's Dot2 loop.
  - **Merge** stays within the bound but is not bit-identical across thread counts.
  - **Accuracy:** on GenDot in double it stays at exact's level up to cond ≈ 1e16 and then grows as u²·cond.
- **`sum_k<K>(x)` and `dot_k<K>(x, y)`** (#616), in `include/mtl/operation/sum_dot_k.hpp`: Ogita–Rump–Oishi SumK and DotK. Each returns the sum or dot product as if computed in K-fold precision, then rounded once. `sum_k<2>` and `dot_k<2>` give the same bits as `compensated_accumulator`. They take whole vectors, since they keep n or 2n error terms.
- **Exact three-factor terms in the LDLᵀ accumulator paths** (#609, #610, #602). `add_product` takes two factors, so the `L·d` of each `L(i,k)·d_k·L(j,k)` was rounded before the accumulator saw it. A new trait, `math::splits_product_terms_v<Acc, Value>`, marks when that rounding error is worth recovering. When it holds, the kernels also pass `two_product`'s `lo`, so the whole term reaches the accumulator. Over 300 perturbed Hilbert matrices this adds 1.1–1.6×, and dense LDLᵀ, sparse LDLᵀ and ILDL now order exact below plain and FMA.
  - **Paths changed:** dense `ldlt_factor`/`ldlt_h_factor`, `ildl`, `sparse_ldlt_numeric` and `supernodal_ldlt_numeric`. Bunch–Kaufman feeds stored Schur columns and is unaffected.
  - **Trait coverage:** it holds for an IEEE `Value` with an ADL accumulator, the compensated accumulator, or a strictly wider built-in float.
  - **Perf:** #610 forms the supernodal split coefficients once per update column, with identical bits.
- **`generators::gen_dot` and `gen_sum`** (#617), in `include/mtl/generators/ill_conditioned.hpp`: the Ogita–Rump–Oishi Algorithm 6.1 GenDot and its derived ill-conditioned sums. `exact_accumulator` serves as the paper's `DotExact`. Each returns the exact result rounded to nearest and the achieved condition number. A seed reproduces the same vectors with any standard library. See `docs/generators/ill-conditioned.md`.
- **`examples/accurate_sum_dot`** (#619, #620) reproduces Section 6 of Ogita, Rump and Oishi:
  - Figures 6.1–6.4, with an added float run;
  - Table 6.2, correct digits;
  - Tables 6.4–6.5, timings.

  Errors are measured exactly, and no proven bound is violated on 3000 dot products under GCC or Clang. `docs/examples/accurate-sum-dot.md` plots the results beside the paper's.
- **Tests for the accumulation matrix** (#589, #590, #622). The configuration 1/2/2c/3 matrix covers dot, gemm, norms, the direct solvers, refinement, Krylov, eigen, the preconditioners, `spgemm`, `sum` and `svd`, plus determinism. The rows are tagged `[586:*]` so the peer repos' quire rows can name them.
  - **Theorem tests:** `test_ogita_rump_oishi` asserts the paper's numbered bounds as inequalities on every GenDot/GenSum instance (#618).
  - **Portability:** #622 fixed undefined seed conversions and unspecified argument evaluation order, so GCC, Clang and MSVC now draw the same random inputs.

### Changed

- **A non-void `Accumulator` now reaches the eigensolvers' matrix-vector product** (#593, #591). `power_iteration`, `lanczos` and `arnoldi` take a leading `Accumulator`. When `A` is a `Matrix`, `ev_matvec` now forms `w` with `mult<Accumulator>`, as the Krylov solvers do; before, the accumulator covered only the dot products.
  - Results change for callers who pass one. On a float matrix whose matvec cancels by four orders of magnitude, `power_iteration` with the exact accumulator now converges, to 8.0e-6, where all configurations previously stalled at 5.4e-3.
  - `void` and matrix-free operators keep `A * x`, byte-identical.
- **Threaded accumulator reductions regroup by chunk** (#584). With `MTL5_NUM_THREADS` > 1, a rounding accumulator such as a wider type or `fma_accumulator` in `dot`, `dot_real`, `two_norm` or `frobenius_norm` now gives bits that depend on the thread count. This is the contract the threaded `float`/`double` reductions already have. With one thread, the default, nothing changes; exact accumulators are unaffected.
- **LDLᵀ results with exact, compensated or wider accumulators change** (#609): they now see whole three-factor terms. `void`, plain, `fma_accumulator`, complex, non-IEEE types, and accumulators with a direct `accumulator_traits` specialization give the 5.18.0 bits.
- **The accumulator GEMM is 5–23× faster** (#588). `mult<Acc>(A, B, C)` packs B into k-major column panels and keeps one accumulator per column, so the k loop is unit-stride. At n = 1024: 23× for `double`/plain, 4.6× for `fma_accumulator` and 8–15× for `float` into a `double` accumulator.
  - **Bits:** each entry gets the same terms in the same order, so results are bit-identical under `-ffp-contract=off`. Under FMA contraction the new kernel may fuse where the old one didn't on GCC.
  - **Gate:** software element types such as posits, and large accumulators such as quires, keep the dot-product loop.
- **`itl::idr_s` accepts any linear operator** (#624): its `Matrix LinearOp` constraint is now `typename`, like the other Krylov solvers.

### Fixed

- **Matrix-free operators compile in the Krylov solvers again** (#624, #278). The accumulator rollout (#254) moved every matvec to `mult<Accumulator>`, which requires a `Matrix`, so an operator with only `operator*` stopped compiling in all ten solvers.
  - **Fix:** the new `itl::apply_operator` and `apply_transpose` (in `itl/krylov/apply_operator.hpp`) send a `Matrix` through `mult<Accumulator>` exactly as before, and apply anything else as `A * x`. `bicg` and `qmr` use a matrix-free `trans(A)` found by ADL.
  - **Accumulator contract:** a non-void accumulator reaches only the dot products around a matrix-free operator, the contract `ev_matvec` has.
  - **Tests:** all ten solvers run on a matrix-free operator and are bit-identical to the stored-matrix solve. A lazy-product case runs `apply_transpose` past a temporary `trans(A)`; it fails under AddressSanitizer without the lifetime fix.
- **`pc::ilut` back substitution counted the diagonal twice** (#599). This is the #323 bug `ilu_0` once had. The diagonal was stored in the U rows and divided by again, which is wrong for every input: a no-drop ILUT, which is an exact LU, gave `(Ax)(0) = −3` for `b(0) = 1`. The diagonal now lives only in `u_diag_`.
- **`pc::ilut::adjoint_solve` applied M⁻¹ instead of M⁻ᴴ** (#599), the #394 defect. ILUT of a symmetric A is not symmetric, so even there the adjoint identity failed, by 1.6e-3. It now has a real scatter-form adjoint.
- **`pc::ic_0` and `pc::ildl` `adjoint_solve` applied M⁻¹ for complex values** (#601). Both factor L·Lᵀ (L·D·Lᵀ) without conjugation, so a complex `Value` models a complex symmetric matrix, whose adjoint is conj(M), not M. The adjoint identity was off by up to 1.2. `solve` and `adjoint_solve` now share `apply<Conj>`, and real types are byte-identical.
- **The multigrid transfers started their sums from `Value{}`** (#608), which is 1, not 0, for an LNS type. They start from `math::zero<Value>()`, byte-identical for built-in types.

### CI

- **Tier 2 runs from its own workflow, `regression.yml`** (#613), so promoting a draft no longer re-runs Tier 1 on an already-tested commit. That saves about 128 runner-minutes per promotion. Tier 2 no longer waits for Tier 1.

### Documentation

- **`docs/algorithms/accumulation-configurations.md`** (#621, #623, #592) publishes the #586 matrix. It covers what plain, FMA, compensated and exact accumulation each buy, routine by routine, with the tag that reproduces each number.
  - It includes the configuration-3 quire rows from mp-blas, mp-iterative and mp-ir, whose IEEE quires equal the exact accumulator bit for bit, and the posit⟨32,2⟩ CG result.
  - It ends with a "which accumulator when" table.
- **`docs/architecture/accuracy-architecture.md`** (#621, #596) explains why the results come out as they do:
  - the accumulator protocol and what an exact accumulator needs from an algorithm;
  - left- against right-looking loops, with a measured cost table from the new `bench_accumulator_factor`;
  - per-algorithm coverage tables;
  - parallel and distributed reductions;
  - guidance.
- **New pages:** `docs/architecture/exact-accumulator.md`, `docs/architecture/error-free-transformations.md`, `docs/generators/ill-conditioned.md`, `docs/examples/accurate-sum-dot.md`.
- **`docs/algorithms/on-node-threading.md`** is reconciled with the threaded kernels.
- **`docs/design/iterative-solvers-architecture.md`** documents the matrix-free operator contract (#624).

## [5.18.0] - 2026-10-16

A Universal quire is now an accumulator for any MTL5 operation that takes one, with no bridge header in between. `accumulator_traits` forwards to free functions defined next to the accumulator type, which Universal 5.7.0 provides for its quire. The trait also gains `merge`, the combine step a parallel reduction needs. Nothing changes for existing accumulators: plain and `fma_accumulator` behave as before, and an explicit `accumulator_traits` specialization still takes precedence. Two design documents compare MTL5 with Elemental.

### Added

- **Super-accumulators plug into `accumulator_traits` through free functions found by argument-dependent lookup** (#581, #582). When an accumulator's own namespace provides `accumulator_clear`, `accumulator_assign`, `accumulator_add_product` and `accumulator_value(acc, std::type_identity<R>{})`, the `adl_accumulator` concept is satisfied and a constrained specialization forwards each operation to them. `accumulator_merge` is optional.
  - **Why:** the Universal quire's specialization was a header, `quire_accumulator.hpp`, copied byte for byte into mp-blas, mp-ir, mp-iterative and mp-numerics, with diverged copies in mp-spice and mtl5-python. It specialized MTL5's trait, so it had to include MTL5 and couldn't live in Universal. Now Universal defines the functions beside `quire` (universal#1699, in 5.7.0) without including MTL5, and MTL5 only names them, so it stays Universal-free. `dot<quire<P>, P>(x, y)` and `sparse_lu_solve<quire<P>>(A, x, b)` work with Universal 5.7.0 and nothing else. The mp-* repos have deleted their copies; mtl5-python can once it pins this release.
  - **Precedence:** a specialization that names the accumulator type is more specialized than the constrained one, so an existing bridge keeps compiling and keeps being used until it is deleted.
  - **Naming:** `accumulator_value` takes a `std::type_identity<R>` tag rather than an explicit template argument, so the call is an ordinary ADL call on every compiler. The hook functions should be constrained on the accumulator type, since ADL also searches the namespaces associated with `Value`.
- **`accumulator_traits::merge(a, b)`** combines two partial accumulators of the same reduction: an ordinary add for plain accumulators and `fma_accumulator`, and `accumulator_merge` for an ADL accumulator, which has no `merge()` if it doesn't provide one. For an exact accumulator the combination is exact, so a reduction split across threads or processes gives the same bits however it was split. No kernel uses it yet; letting one accumulator-typed reduction run on `thread_pool` is tracked in #582.
- **Tests:** `test_accumulator_adl_hook` uses a mock exact accumulator in its own namespace. It checks concept satisfaction (configurations 1 and 2 don't satisfy it), forwarding, a 1 − 10⁸ + 10⁸ cancellation that the accumulator keeps exact, `merge` for all three configurations, that a specialization beats the hook, `dot<Acc, Result>`, and all six one-shot sparse direct solvers factoring and solving through the hook.

### Documentation

- **`docs/other/elemental-architecture.md`** (#578) surveys Elemental: the `DistMatrix` distribution algebra, its MPI layer, the closed set of precisions it instantiates, and its maintenance status.
- **`docs/other/mtl5-elemental-assessment.md`** (#580) compares MTL5 with Elemental and proposes a layering. Its recommendation is not to port Elemental. The single-node dense algorithms it has and MTL5 lacks, such as column-pivoted QR, pivoted Cholesky and polar decomposition, belong in MTL5. A distributed layer would be a separate repository depending on MTL5 alone, and is worth building only for reductions that are exact and independent of the process count. Its prerequisites were the ADL hook and `merge` above.

## [5.17.0] - 2026-10-15

A thin SVD and a faster Jacobi core behind every `svd`, and the accumulator policy carried from the sparse direct factorizations into their solves, so a factorization with a wider or exact accumulator no longer ends in a plain rounded triangular solve. One behavior change: the generic `svd`, the V-only `svd` and `null_vector` return different last bits (see Changed); the LAPACK `gesdd` path is unaffected. The new `Accumulator` parameter on the sparse solves defaults to `void`, which returns exactly the bits 5.16.0 did.

### Added

- **Thin SVD: `svd(A, U, s, V)`**, with U m × k, s of length k and V n × k, where k = min(m, n). This is the thin U left out of #566. The full `svd(A, U, S, V)` completes U to an m × m basis, which is almost all of its 0.24 s at 400 × 9.
  - **How:** for a tall A, the generic path reuses the V-only `svd`'s QR preconditioning. It runs one-sided Jacobi on R and forms U = Q [U_R; 0] by applying the n stored Householder reflectors, in O(mn²). For m ≤ n, U, s and V's columns match the first k of the full `svd` bit for bit. With LAPACK, `dense2D<float/double>` goes to `gesdd` in its thin mode, `'S'`, as the full `svd` uses `'A'`.
  - **Speed:** in µs, thin against full `svd`: 13 against 459 at 64 × 9, 49 against 238,000 at 400 × 9, and 85 against 238,000 at 400 × 12. The `null-vector` benchmark suite gains a `svd_thin` arm, whose answer is checked like the others.
  - **Refactor:** U's basis completion moved into `detail::complete_orthonormal`, shared by both overloads. The full `svd`'s arithmetic is unchanged.
  - **Tests:** `test_svd_thin` checks:
    - bit identity with the full `svd` for m ≤ n;
    - agreement to rounding in `long double` on tall shapes up to 400 × 12, including columns graded across 10⁸, with U and V orthonormal, A reconstructed, and the sign of each (uᵢ, vᵢ) pair consistent;
    - `double` against the full `svd` in either build;
    - rank-deficient, zero and empty inputs.

    Skipping the reflectors, applying them in the wrong order, or skipping the completion each fails it.

- **The accumulator policy reaches the solve phase of every sparse direct solver** (#535, #576, #261 Part C). Since 5.13.0 the numeric factorizations have taken an `Accumulator` (#530, #531, #534, #542), but their `solve()` methods summed in plain `Value`, so a factorization done with a wider or exact accumulator still ended in an ordinary rounded triangular solve.
  - **Kernels:** the five level-scheduled triangular solves in `sparse/factorization/level_schedule.hpp` take a leading `Accumulator = void`, the convention #542 set: `level_scheduled_lower_solve<Acc>(L, s, x)`. With `void` they run the original loop. With an accumulator, each row's whole b[i] − Σ T(i,k)·x[k], b[i] included, goes through `accumulator_traits` (`assign`, then `add_product` of the negated terms) and is rounded once before the division by the diagonal. An exact accumulator therefore delivers b − Σ with a single rounding. Each row keeps its own accumulator, so the parallel levels stay race-free and no workspace is added.
  - **Solvers:** `solve<Acc>()` is added to `cholesky_numeric`, `ldlt_numeric`, `lu_numeric`, `supernodal_lu_factor` and `supernodal_ldlt_factor`. `qr_numeric::solve<Acc>` covers its two inline sums, the vₖᵀw dot of Q_hᵀb and the R back-substitution; the latter keeps one accumulator per column, O(ncols), and adds terms in the same order as the default. The one-shot `sparse_{cholesky,ldlt,lu,qr}_solve<Acc>` and `supernodal_{ldlt,lu}_solve<Acc>` pass `Acc` to both the factorization and the solve. With the default `void`, every call returns exactly the bits it did before.
  - **Not covered:** the scatter kernels in `triangular_solve.hpp`, which no solve path calls and which remain the raw reference; `klu_numeric::solve`'s block coupling; and the `*_solve_refined` wrappers, which use the default solve.
  - **Note:** the LU solve uses `mtl::math::accumulator_traits`, as Cholesky, LDLᵀ and QR do. A specialization of only the `sparse::factorization::accumulator_traits` alias is not picked up by `lu_numeric::solve<Acc>`.
  - **Tests:** `test_solve_accumulator_policy` checks:
    - `void` and `Acc == Value` against the `dense_*` references, bit for bit;
    - a `float` row where 1 − 10⁸ + 10⁸ cancels to 0, which gives 1 with a `double` or `fma_accumulator<double>` accumulator, in all five kernels and both QR sums;
    - `solve<Acc>` against the default on every factorization and every one-shot wrapper.

    The bit-identity claim depends on the compiler not contracting `x -= a*b` into an FMA differently in the gather and the scatter, so the target is built with `-ffp-contract=off`, as `trisolve_level_schedule_mt` is (#381). The FP-contract lane found this on the first push.

### Changed

- **The one-sided Jacobi core behind `svd` is 1.3–3.6× faster, and its results change in the last bits.** It is shared by the generic `svd(A, U, S, V)`, the V-only `svd(A, s, V)` and `null_vector`. The LAPACK `gesdd` path is unaffected. Each column pair's inner products ‖b_p‖², ‖b_q‖² and b_p·b_q were formed from entries divided by the pair's largest magnitude, which costs a max pass and 2m divisions per pair, to keep the squares from overflowing or underflowing. They are now summed raw, and kept when ‖b_p‖² and ‖b_q‖² both lie in [√min/ε, √max/2] (about 2^-459 to 2^511 in `double`). Outside that window, which includes any inf or NaN, the sums are re-formed scaled as before. The window also keeps ‖b_p‖²·‖b_q‖² finite and normal, since the convergence test takes its square root. The sweeps also run on column-major copies of B and V, which on its own was about 10% faster with identical bits. A type without a `std::numeric_limits` specialization always takes the scaled path.
  - **Speed:** median µs from `bench_all --suite null-vector`, old core against new, run alternately.

    | m × N | `null_vector` | full `svd` |
    |---|---|---|
    | 16 × 9 | 24 → 6.6 | 46 → 13 |
    | 64 × 9 | 33 → 9.7 | 1,025 → 448 |
    | 400 × 9 | 33 → 27 | 238,000 (unchanged) |
    | 16 × 12 | 27 → 13 | 38 → 18 |
    | 64 × 12 | 31 → 16 | 521 → 452 |
    | 400 × 12 | 62 → 46 | 239,000 (unchanged) |

    At m = 400, QR dominates `null_vector` and the completion of U to m × m dominates the full `svd`.
  - **Accuracy:** on the same inputs the singular values agree with the old core to 1e-15 relative, the sweep counts are the same, and `null_vector`'s `float` accuracy table in `docs/algorithms/eigenvalues.md` is unchanged within noise.
  - **Tests:** a new case in `test_svd` scales a uniform matrix, and one with columns spread from 2^-560 to 2^-80, by 2^k for k from -560 to 520, across both bounds of the window. The singular values must scale by exactly 2^k and V must not move. Removing the lower bound, the upper bound or the scaled fallback each fails it; the upper bound is checked by this test alone.

### Fixed

- **`svd` throws when LAPACK's `gesdd` fails, instead of returning whatever its buffers held.** The LAPACK path of the full `svd(A, U, S, V)` ignored `gesdd`'s `info`, so a NaN in A, which LAPACK 3.10+ rejects with `info = -4`, or a divide-and-conquer that did not converge came back as an apparently valid U, S and V. The full and the new thin `svd` now check `info` after the workspace query and after the decomposition, and throw `std::runtime_error` on a nonzero value, as `eigenvalue` does for `geev`. The generic path is unchanged. A LAPACK-only case in `test_svd_thin` passes a NaN to both and requires the throw; it fails against the previous header. Found by CodeRabbit on #575.

## [5.16.0] - 2026-10-12

Small dense eigen and singular value problems, driven by null-space solves (8-point, DLT, plane fits): a Jacobi eigensolver that keeps small eigenvalues relatively accurate, a V-only SVD with QR preconditioning and `null_vector`, a tighter default tolerance and deflation test for `eigen_symmetric`, and the Householder accumulator forwarded through QR, LQ and the eigensolvers. One behavior change: `eigen_symmetric` and its relatives return different bits by default (see Changed). The full `svd` is bit-identical to 5.15.0.

### Added

- **The Householder accumulator reaches QR, LQ, the Hessenberg reduction and the dense eigensolvers** (#536, #261 Part C). Since 5.13.0, `householder` and `apply_householder_left/right` have taken an `Accumulator` (#537), but none of their callers passed one, so no factorization or eigensolver could use it. `qr_factor`, `qr_extract_Q`, `qr_solve`, `lq_factor`, `lq_extract_Q`, `hessenberg_factor`, `hessenberg`, `tridiagonalize`, `eigenvalue_symmetric_generic`, `eigenvalue_symmetric`, `eigen_symmetric`, `eigenvalue` and `eigen` now take a leading `Accumulator = void`, following #542's convention (`qr_factor<Acc>(A, tau)`), and forward it to every Householder call. `qr_solve` also uses it for the two sums it forms itself: vᴴy when forming Qᴴb, and each row of the back substitution. A non-void accumulator skips the LAPACK dispatch (`geqrf`, `syev` for real and `heev` for complex Hermitian matrices, `geev`), since LAPACK's sums are its own. With the default `void`, every call runs exactly the code it ran before. The QR iterations, the Givens rotations and `eigen`'s inverse iteration keep plain arithmetic: they work on fixed 2- and 3-term expressions or are outside the Householder path. `test_householder_accumulator_callers` counts the accumulator's `add_product` calls in each routine and compares them with the exact number of terms its sums contain, so a caller that drops the accumulator anywhere fails, including a LAPACK build that dispatches instead. A complex Hermitian case covers the `heev` branch, which CodeRabbit found ungated in review. Measured on random 256 × 256 `float` matrices, accumulating in `double` lowers QR's backward error ‖QR − A‖/‖A‖ from 6.8e-7 to 3.7e-7. On the same matrices `qr_solve`'s error and the symmetric eigenvalues' error showed no consistent improvement, since conditioning and the QR iteration dominate them.

- **`eigen_symmetric_jacobi(A)`: a two-sided cyclic Jacobi eigensolver for small dense symmetric matrices** (#564). It returns the same `{eigenvalues, eigenvectors}` as `eigen_symmetric`, eigenvalues ascending. Tridiagonal QR is accurate to about ε‖A‖ in each eigenvalue. For a positive (semi)definite matrix, Jacobi gets small eigenvalues and their eigenvectors to high relative accuracy (Demmel & Veselić), which matters for the null vector of a normal matrix AᵀA. On 9 × 9 and 12 × 12 null-vector problems with columns scaled across 10⁶ (200 trials each), the eigenvector error is 4.9e-15 and 5.4e-15 rad, against 6.6e-7 and 1.9e-6 for `eigen_symmetric`. On graded positive definite matrices whose eigenvalues span 8 to 24 decades, the worst relative eigenvalue error is 6.6e-16, against 2e-13 to 8e-11. It sweeps pairs row by row with the stable rotation t = sign(θ)/(|θ| + √(θ²+1)), formed so θ² cannot overflow. A pair is skipped once |a_pq| ≤ tol·√|a_pp|·√|a_qq|, and the solver stops after a sweep with no rotation. `tol` defaults to ε and `max_sweeps` to 60. The issue proposed stopping on off-diagonal mass ≤ ε²‖A‖²_F instead. That test guarantees only absolute accuracy: it returns diag(1, 1e-10, 2e-10) coupled by 1.5e-16 with the small eigenvalues 2.25e-12 relatively wrong, and a unit test checks that case. No entry is squared, so matrices scaled from 1e+300 down to subnormal values converge. Real element types only, posits included; complex is rejected at compile time. Header `operation/eigenvalue_symmetric_jacobi.hpp`, included from `mtl.hpp`.
  - **Tests:** `test_eigen_symmetric_jacobi` checks:
    - reconstruction and orthogonality for n = 1…16, in `double` and `float`;
    - agreement with `eigen_symmetric`;
    - convergence in under 20 sweeps on 9 × 9 and 12 × 12 normal matrices, by comparing bits with a run capped at 19 sweeps;
    - matrices scaled by 1e±160;
    - relative accuracy against a `long double` reference where `long double` is wider than `double`;
    - zero eigenvalues and trivial sizes.

    Mutating the stop to the Frobenius test, or squaring entries in the pair test, fails the suite.
  - **Benchmark:** a new `bench_all --suite eig-small` (not part of `all`) times it against `eigen_symmetric` and `svd` for n = 3…16. At n = 9 it takes 11–12 µs, against 4–5 µs for `eigen_symmetric` and 14–23 µs for `svd`.
  - **Docs:** `docs/algorithms/eigenvalues.md` covers when to choose it, which was item 3 of #565.

- **`svd(A, s, V)`, a V-only SVD with QR preconditioning, and `null_vector(A)`** (#566). The full `svd(A, U, S, V)` always forms the m × m U, then runs one-sided Jacobi over all m rows. A null-space caller (8-point 2k × 9, DLT 2k × 12) needs only V's last column. It paid 500 µs at 64 × 9 and 0.24 s at 400 × 9, almost all of it completing U to a full basis.
  - **What it computes:** the new overload returns the singular values (descending) and the n × n V, and never forms U. `null_vector(A)` returns V's last column, the unit vector minimizing ‖Ax‖.
  - **How:** for a tall A it first reduces A = QR by Householder QR and runs Jacobi on the n × n R, which is Drmač and Veselić's preconditioner.
  - **Accuracy:** against the full `svd` on 10 × 3 to 400 × 12 matrices, including rows or columns scaled across 10⁸, the singular values agree to 1.3e-15 relative, and the columns of V to the same. For m ≤ n it runs Jacobi on A and matches the full `svd` bit for bit.
  - **Speed:** median times in µs, measured by the new `bench_all --suite null-vector` (not part of `all`).

    | m × N | `null_vector` | full `svd` | `eigen_symmetric`(AᵀA) | `eigen_symmetric_jacobi`(AᵀA) |
    |---|---|---|---|---|
    | 16 × 9 | 22 | 39 | 5.5 | 9.9 |
    | 400 × 9 | 34 | 238,543 | 15 | 18 |
    | 400 × 12 | 61 | 239,732 | 26 | 36 |

    It is slower than the AᵀA eigensolvers but does not square A's condition number. In `float` on 36 × 9 matrices whose second-smallest singular value is 1e-3, its null vector is off by 1.3e-5 rad, against 2.0e-2 for Jacobi on AᵀA. Most of its time is spent in the Jacobi sweeps on R: the shared one-sided Jacobi core divides every element by a scale factor on every pair, to stay safe from overflow. Making that cheaper would change the full `svd`'s bits, so it is left for a separate change.
  - **Backend:** both calls always use the generic C++ path, since LAPACK's `gesdd` has no V-only mode.
  - **Refactor:** the one-sided Jacobi loop moved into `detail::one_sided_jacobi`, shared by all `svd` overloads. The full `svd` returns bit-identical results to before.
  - **Tests:** `test_svd_null_vector` covers bit identity for m ≤ n (in `long double`, so a LAPACK build compares generic against generic), and agreement to rounding on graded tall cases. It also checks that `null_vector` recovers a known null vector of 2k × 9 and 2k × 12 systems for k = 8, 32 and 200, plus wide, square-singular and empty shapes.
  - **Not included:** a thin U (m × min(m,n)) is left for a follow-up.

### Changed

- **`eigen_symmetric`, `eigenvalue_symmetric` and `eigenvalue_symmetric_generic` default `tol` to machine epsilon and use LAPACK `dsteqr`'s deflation test** (#565). Results change: the in-house symmetric eigensolver returns different bits for most inputs. The LAPACK `syev`/`heev` path is unaffected, since it ignores `tol`. The default was `1e-10`, which capped accuracy far short of what the method reaches, the same problem `svd`'s default had (#337). A subdiagonal entry e between d₀ and d₁ was dropped once |e| ≤ tol·(|d₀| + |d₁|), a test that scales with the larger eigenvalue. It is now dropped once |e| ≤ tol·√|d₀|·√|d₁|, which scales with the smaller one. Measured on 9 × 9 and 12 × 12 normal matrices AᵀA with a known null vector (200 trials each): with the default `tol`, the smallest eigenvalue's eigenvector moves from 8.4e-12 to 9.0e-16 rad (N = 9) and from 9.1e-12 to 1.1e-15 (N = 12), and the new default accounts for all of it. With `tol = 1e-10` passed explicitly, the new deflation test alone lowers the error from 8.4e-12 to 2.0e-12. With `tol = ε` it changes nothing measurable. Neither change helps when A's columns are scaled across 10⁶: the eigenvector error stays at 6.6e-7 (N = 9) and 1.9e-6 (N = 12), because tridiagonal QR is only accurate to ε‖A‖ in each eigenvalue. Closing that gap is the job of the Jacobi solver in #564. mtl5-python's `eigh` and `eigvalsh` pass `tol = 1e-10` explicitly, so only the deflation change reaches them. `spectral_properties` uses the default. New tests in `test_eigen_symmetric` fail against the old header: a 2 × 2 case with `tol = 1e-6`, where the old test returned the small eigenvalue 2.5e-5 relatively wrong, and a null-vector case at the default `tol`. A third test checks that exactly zero eigenvalues still deflate under the stricter test. A custom real without a `std::numeric_limits` specialization reports `epsilon()` as zero, which would deflate only exact zeros: about a third of random 10 × 10 matrices then ran out of `max_iter` with eigenvalues ~5e-8 off, unreported. For such a type the default is measured instead (the spacing at 1, found by halving), and a non-positive `tol` maps to the default, as in `svd`. Found by CodeRabbit on #568.

### Documentation and maintenance

- **CMake declares a `3.22...4.2` policy range** (#571), in `CMakeLists.txt` and `ppe/CMakeLists.txt`. 3.22 stays the oldest supported CMake; a newer CMake now applies new-style behavior for every policy up to 4.2 instead of the 3.22 defaults. It is the same range as mp-blas, mp-iterative, mp-ode, mp-spice and Universal. Configuring with CMake 4.2.1 before and after registers the same 210 tests, with identical `CMAKE_CXX_FLAGS*` and no warnings.

## [5.15.0] - 2026-10-11

The QR counterpart of 5.14.0's Cholesky opt-in: an opt-in textbook Householder reflector, so a port pinned to a hand-written textbook QR or LQ can reproduce it bit for bit. Reviewing it turned up a `qr_solve` fix that applies to the default QR too. No breaking changes. The default reflector, `qr_factor` and `lq_factor` compute exactly what they did in 5.14.0.

### Added

- **`qr_factor(A, tau, tag::textbook_reflector{})` and `lq_factor(A, tau, tag::textbook_reflector{})`, and the same tag on `householder`, `apply_householder_left` and `apply_householder_right`: an opt-in textbook Householder reflector for bit-reproducible ports** (#559). The default reflector is LAPACK's form: x scaled by max|x|, v(0) = 1, τ = 2v₀²/(σ + v₀²), and R's diagonal non-negative. Many hand-written QRs use the textbook (Golub & Van Loan) form instead: unscaled ‖x‖, α = −sign(x₀)·‖x‖, unnormalized v with v(0) = x₀ − α, and a per-column update `f = (2·s)/vᵀv; A(i,j) -= f·v(i)`. The two round differently and, when x₀ > 0, reflect onto opposite signs. branes-ai/cortex's filter port saw 10 of 117 stage outputs move, its null-space projection change at O(1), and 1 of 16,265 update decisions flip on EuRoC V2_03. `householder(x, tag)` returns `{v, vtv, alpha}`. `apply_householder_left(A, v, vtv, row, col, tag)` applies it, threaded over columns, and `apply_householder_right(A, v, vtv, row, col, tag)` applies it on the right, threaded over rows, so neither result depends on the thread count. Zero and NaN columns are skipped with a hand-written loop's own tests, `!(norm > 0)` and `!(vᵀv > 0)`. The tagged `qr_factor` never dispatches to LAPACK. Its R, on and above the diagonal, is bit-identical to a textbook QR, signs included. Below the diagonal and in `tau` it stores the same reflector in MTL5's packed form (v/v(0), τ = 2v(0)²/vᵀv), so `qr_extract_Q` and `qr_solve` work unchanged, with Q matching the textbook Q to rounding. The tagged `lq_factor` is its row mirror: L, on and below the diagonal, is bit-identical to a textbook LQ, and `lq_extract_Q` works unchanged. The default overloads are unchanged. Real element types only. The tag lives in `<mtl/tag/reflector_form.hpp>`. `test_householder_textbook` checks each tagged path against reference textbook loops with `==` on `double`, `float` and a class-typed scalar, including skipped zero and NaN columns and 300 × 2000 and 2000 × 300 updates split across 4 threads; it is built with `-ffp-contract=off`. `docs/numerical/householder-reflector-forms.md` covers the why, what and how.

### Fixed

- **`qr_solve` skips a reflector with τ = 0** (#559). τ = 0 is the identity reflection, and the column below the diagonal then holds the column's own entries, not a reflector. `qr_solve` applied it anyway as `y -= 0·v·(vᵀy)`, which is NaN as soon as one of those entries is NaN, so a skipped NaN column turned the whole solution into NaN. Both the default and the textbook `qr_factor` leave τ = 0 for such a column. `qr_extract_Q` already skipped it, since `apply_householder_left` returns early on a zero τ. Finite inputs are unaffected, except that a zero in y can no longer change sign through `y − 0`. Found by CodeRabbit on #560.

### Documentation and maintenance

- **The regression test tier is documented in Getting Started → Build Options** (#561). It covers `MTL5_BUILD_REGRESSION_TESTS`, how to run the tier with the `ci-regression` preset and the `regression` CTest label, and what each of the 14 programs in `tests/regression/` checks, with problem sizes and pass thresholds. It also gives the per-test time limits, and when CI runs the tier: non-draft PRs only, after the 8-platform `build` job.

## [5.14.0] - 2026-10-11

Three changes driven by branes-ai/cortex's port of a Kalman filter onto MTL5: two speed up `mult()` on the small, structured operands of filter covariance algebra, and one lets a port pinned to a hand-written Cholesky factorization reproduce it bit for bit. No breaking changes. `cholesky_factor`'s default results are unchanged except that a NaN pivot is now reported as an error instead of returning success.

### Performance

- **The generic dense GEMM runs as an i-k-j loop when B and C are row-major** (#549). `detail::mult_generic_rows` was an i-j-k dot product. Its inner loop walks B down a column, and its single accumulator is a sequential reduction the compiler cannot vectorize, so it ran 1.5–2.6× slower than an i-k-j loop. Those numbers are from 15–81-wide shapes in branes-ai/cortex's filter covariance algebra. The kernel now keeps C's row as the accumulator and adds `A(r,k) * B.row(k)` for each k. That inner loop is contiguous and independent, so it vectorizes. Each `C(r,c)` is still built as zero plus the products in ascending k with the same `generic_fma`, so **results are bit-identical** for every scalar type when the compiler does not contract `acc + a*b` into an FMA. That holds under `-ffp-contract=off`, and on targets without FMA such as baseline x86-64. Under contraction, the i-k-j loop fuses every term while the old loop fused only some, so the two agree to rounding but not to the bit. `test_mult_ikj` compares bits against the old loop, including -0 and infinities, and is built with `-ffp-contract=off` like the other bit-identity tests. Other layouts and the custom-`Accumulator` path keep the dot-product loop. Measured at `-O3`, gcc 15, no `-march`: P·P (81×81) 142 → 75 µs; P·Hᵀ (81×81·81×15) 30 → 18 µs; K·H (81×15·15×81) 25 → 14 µs.

### Added

- **`cholesky_factor(A, tag::subtract_term_by_term{})`: an opt-in summation order for bit-reproducible ports** (#556). `cholesky_factor` forms each entry as `a − (Σ products)`: it sums the products from zero, then subtracts once. Many hand-written factorizations instead start from the matrix entry and subtract term by term. Both forms are backward stable, but they round differently, so a port pinned to the term-by-term form couldn't move to MTL5 without changing bits. branes-ai/cortex's filter port saw 37 of 117 stage outputs move and 2 of 16,265 update decisions flip on EuRoC V2_03. The new overload selects the term-by-term form. It never dispatches to LAPACK, whose order is its own, and it keeps the same row-partitioned threading, so the result doesn't depend on the thread count. `cholesky_factor(A)` is unchanged, and `tag::subtract_sum` names the default explicitly. The tags live in `<mtl/tag/summation_order.hpp>`. `test_cholesky_ordering` checks the opt-in against a reference term-by-term loop with `==`, on `double`, `float` and a class-typed scalar up to n = 768 with 4 threads. It is built with `-ffp-contract=off`, like the other bit-identity tests. Neither order is more accurate across the board: term by term is ahead on ill-conditioned spectra and sum-then-subtract on well-conditioned ones, both within a small multiple of the unit roundoff. The new **Numerical Considerations** docs section, `docs/numerical/summation-order-in-cholesky.md`, covers the why, what and how with measurements and a worked example.

- **`mult(compressed2D A, dense2D B, dense2D C)`: a sparse × dense matrix product** (#550). It previously fell to the generic kernel, which reads `A(r,k)` by binary search for every (r, c, k). It now walks A's stored entries row by row (`detail::mult_sparse_crs_dense_par`, threaded over row bands like the sparse matvec): `C.row(r) = Σ v · B.row(k)` over A's entries in ascending k. That is the dense product's summation order with A's zero terms left out, so it equals the dense result bit for bit whenever those terms are exact zeros (with the same contraction caveat). With BLAS enabled, `mult()`'s BLAS gate no longer instantiates `is_row_major_v` for operands without an `orientation`. Before, that was a compile error for a `compressed2D` or `transposed_view` operand. The test checks this, and checks agreement with the column-by-column sparse matvec. B and C must be row-major dense; other layouts are unchanged.

### Fixed

- **`cholesky_factor` rejects a NaN pivot** (#556). The generic path tested `diag <= 0`, which is false for NaN, so a NaN in A returned 0 (success) with NaNs in L. It now tests `!(diag > 0)`, as `cholesky_h_factor` already did, and returns k+1 for a NaN pivot in either summation order. Finite inputs are unaffected. The LAPACK path's behaviour is `potrf`'s own.

### Documentation and maintenance

- **Performance analysis of #549 and #550**: `docs/performance/ikj-gemm-and-crs-dense.md`, which arrived with #552. It shows the filter operands' non-zero structure (F = Φ ⊕ I is 4.4 % non-zero; the Joseph factor I − KH ranges from 27 % to 100 %), explains why the i-k-j order vectorizes while keeping each element's summation order, and gives an interleaved before/after on an i7-12700K with hand-written control loops in both builds. Results: P·P (81×81) 137 → 76 µs at baseline x86-64 and 141 → 53 µs with AVX2; F·P 635 → 3.6 µs. The A/B source is `benchmarks/bench_mult_ikj.cpp` and the figures come from `benchmarks/fig_mult_ikj.cpp`. Both are registered under `MTL5_BUILD_BENCHMARKS`.
- **Session log for 2026-10-10 – 2026-10-11**: `docs/sessions/2026-10-11-true-under-the-flags-it-was-checked-with.md`. Covers #547, #548, the 5.13.2 release, mtl5-python's pin bump, and #552's performance page together with the three CI defects writing it uncovered: FP contraction against a bit-identity claim, a BLAS gate that instantiated `M::orientation` on types without one, and a test that assumed `mult()` never reaches BLAS. Its through-line is that each of the day's claims was true in the configuration it had been checked in, and stopped being true outside it.
- **CI skips docs-only changes and runs once per PR commit** (#555). `ci.yml` ran its whole matrix, unit and regression, for a commit that touched only `docs/`. It now has `paths-ignore` for `docs/`, `docs-site/`, Markdown, images, `LICENSE`, `.coderabbit.yaml` and `.nojekyll`; `docs.yml` still builds the site for those. A PR commit had also run the matrix twice, once for the branch push and once for the PR: pushes now trigger only on `main` and release tags, and a new commit on a PR cancels that PR's run in progress. Each PR commit went from 46 checks to 25. Feature branches without a PR can still be run with `gh workflow run ci.yml --ref <branch>`. No check is required by name, so a docs-only PR stays mergeable.
- CI action bump: `actions/setup-node` 7.1.0 (#553).

## [5.13.2] - 2026-10-11

A patch release: the scalar operators work with the custom number types MTL5 is built for, and the eigensolvers' accumulator tests can now tell the two policies apart.

### Fixed

- **`scalar * matrix`, `matrix * scalar`, `matrix / scalar` and their vector forms accept any non-container `Scalar`** (#548, resolves #538). The six operators were gated on `std::is_arithmetic_v<S>`, which rejected posits, `cfloat`, LNS, fixed-point and `std::complex`, even though all of them satisfy `mtl::Scalar` and `mtl::Field`. It turned up in a Kalman filter over posits: `K = P H^T / S` did not compile. The gate is now `!Collection<S> && Scalar<S>`. The `!Collection` check comes first and short-circuits, because evaluating `Scalar<S>` for a matrix or vector operand would recurse into these same operators. `matrix * matrix`, `matrix * vector` and built-in scalars resolve as before, and a new test checks that.
- **The eigensolver accumulator tests can tell the policies apart** (#547). This resolves the follow-up recorded in the 2026-10-10 session log below. In the earlier `power_iteration`, `lanczos` and `arnoldi` tests, a `float` accumulator and a `double` one both reached the 1e-4 tolerance floor, so a solver that ignored the accumulator would still pass. Each solver now has a test on a 1024×1024 diagonal (`2^20`, 1022 × `2^-5`, `-2^20`) whose Rayleigh quotient cancels. A `float` accumulator gets exactly 0, a `double` accumulator gets the exact value, and the test fails if the accumulator is ignored. Arnoldi's second Gram–Schmidt pass leaves its result 0.2% high, so it is checked to within 1%. The original tests are kept, renamed to say what they check: that both policies converge.

### Documentation and maintenance

- **Session log for 2026-10-09 – 2026-10-10**: `docs/sessions/2026-10-10-every-test-overrode-the-default.md`. Covers the leading-`Accumulator` convention (#539, #540, #542), the 5.13.0 and 5.13.1 releases, and the downstream bumps in mp-iterative, mp-spice and mtl5-python. Its through-line is the 5.13.0 regression: every test accumulator overrode `clear()`, the one function that was broken, so the suite never ran the default it fell back to. It also records an open follow-up: the restored Lanczos accumulator test (#540), and the Arnoldi test it was rewritten from, can't tell a `float` accumulator from a `double` one, since both only need to reach a 1e-4 floor. CodeRabbit noted this on #540.

## [5.13.1] - 2026-10-10

A patch for one regression in 5.13.0. **If you use Universal's `lns` types, or any arithmetic type whose value-initialized state is not zero, upgrade.**

### Fixed

- **`accumulator_traits::clear()` sets zero, not a value-initialized `Acc`** (#544). `clear()` reset with `a = Acc{}`, assuming value-initialization is zero. That holds for every built-in type but not in general. A logarithmic number system encodes 2⁰ in its all-zero bit pattern, so Universal's **`lns{}` is 1.0**, and every sum of products over an `lns` accumulator started at 1. 5.13.0 made this reachable without opting in: #537 routed `householder()`'s sum of squares through `clear()` on the **default** path, where 5.12.0 had started it at `mag_t(0)`. As a result **QR and LQ over `lns` were wrong outright** (Q orthogonality error 1.5, QR residual 0.53 for lns16 and lns32), and with them everything built on Householder reflectors. mtl5-python's suite caught it on the v5.13.0 bump. `clear()` now assigns `math::zero<Acc>()`. `fma_accumulator` had the same flaw in its `clear()` and in its member default `T sum{}`, and both are fixed. An audit found every other accumulator declaration and workspace is cleared or assigned before it is read. The suite had missed this because every test accumulator specialized `accumulator_traits`, so none exercised the primary template. The new regression test uses a mock type whose value-initialization is 1.

## [5.13.0] - 2026-10-10

One programme: **the accumulator policy reaches the rest of BLAS and the solvers** (#261 Part C). `accumulator_traits<Acc, Value>` lets a caller choose how a sum of products is rounded: wider IEEE, FMA, or a quire through the peer repos. Until this release that choice was available on `dot`, `mult`, `norms`, the Krylov solvers and four sparse factorizations. It now covers every BLAS L1/L2/L3 routine, the sparse Cholesky/LDLᵀ/QR factorizations, Householder reflectors, and the three iterative eigensolvers. The release then settles **one calling convention for all of them**: `Accumulator` is the first template parameter, so `op<Acc>(args...)` selects it and everything else is deduced.

Breaking changes, all in explicit template arguments; calls that deduce everything are unaffected. **Read the first entry before upgrading** — it is the one place an old call still compiles but means something different.

### Breaking

- **`axpy`, `scale`, `ger`, `symv`, `trmm`, `trsm`, `symm`, `syrk`, `syr2k`: the first explicit template argument is now the accumulator, not the scalar type** (#511, #515, #522–#526). Each gained a leading `Accumulator = void` in front of `Scalar S`. A 5.12 call that fixed the scalar type explicitly, e.g. `axpy<float>(0.1, x, y)` meaning "convert alpha to `float`", **still compiles** and now means "accumulate in `float`, alpha stays `double`". Results can differ with no diagnostic. To keep the old meaning, convert the argument instead: `axpy(float(0.1), x, y)`. Explicit lists on `trmv`, `trsv`, `lower_trisolve` and `upper_trisolve`, whose first parameter was the matrix type, fail to compile rather than change meaning.
- **Krylov solvers take a leading `Accumulator`** (#539). `cg`, `bicg`, `bicgstab`, `bicgstab_ell`, `cgs`, `gmres`, `minres`, `qmr`, `tfqmr` and `idr_s` had it *last*, after five deduced types, so it could only be set by restating all of them: `itl::cg<M, VX, VB, PC, Iter, Acc>(...)` is now `itl::cg<Acc>(...)`. Old full lists fail to compile. Downstream: mp-iterative updated in its #44.
- **Sparse numeric factorizations take a leading `Accumulator`, defaulting to `void`** (#542). `sparse_lu_numeric`, `native_klu_factor`, `supernodal_lu_numeric` and `supernodal_ldlt_numeric` had `Accumulator = Value` last, so a caller had to spell out the matrix's internal parameter type: `supernodal_lu_numeric<double, decltype(A)::param_type, float>(A, sym)` is now `supernodal_lu_numeric<float>(A, sym)`. A leading default cannot name `Value`, so the default is `void`, resolved to `Value` inside; default calls are byte-identical. Old full lists fail to compile. A single explicit `<Value>` still compiles and behaves as before. Downstream: mp-spice updated in its #18; **mtl5-python's five call sites in `mtl5_sparse_direct.cpp` need the same change when its pin moves past v5.11.0**.
- **`power_iteration`, `lanczos`, `arnoldi`: explicit `<LinearOp, T>` no longer compiles** (#540). These gained an accumulator in this release (#518, #528, #529), placed leading with a `void` default that means "accumulate in `T`". A 5.12 call that named the operator and value types explicitly now fails to compile; drop the arguments, both are deducible.
- **`sparse_cholesky_numeric`, `sparse_ldlt_numeric`, `sparse_qr_numeric`: explicit `<Value, Parameters>` no longer compiles** (#530, #531, #534, #542). The same shape as the entry above for the sparse factorizations that gained an accumulator in this release. A single explicit `<Value>` still works.

### Added

- **Accumulator policy for the BLAS L1 remainder: `axpy` and `scale`** (#511). `axpy` is a one-term sum of products seeded with `y(i)` rather than zero, so it is the **first caller of the contract's `assign`**. A test asserts the operation counts directly (axpy drives `assign` and never `clear`; scale the reverse), which turns #261 Part A's "audit the call sites" from a reading into a check. `scale` sums nothing; what a non-default accumulator buys it is widening, and the entry says so. The accumulator sees the scalar at its own precision: a wider alpha is no longer rounded to the element type before `add_product`.
- **Accumulator policy for BLAS L2: `ger`, `symv`, `trmv`, `trsv`** (#515, #516). `gemv` was already covered through `mult`. `trsv` delegates its reduction to `lower_trisolve`/`upper_trisolve`, so both trisolve headers carry the accumulator too. `trsv`'s BLAS dispatch is now gated on `accumulator_allows_blas_v`, which it previously was not.
- **Accumulator policy for BLAS L3: `trmm`, `trsm`, `symm`, `syrk`, `syr2k`** (#522–#526, sub-issue #521). In each, the reduction is accumulated and rounded out once; `alpha`/`beta` and the triangular division are applied afterwards, outside the accumulator. The upper-triangle mirror in `syrk`/`syr2k` is a plain copy, not a re-sum.
- **Accumulator policy for `sparse_cholesky`, `sparse_ldlt` and `sparse_qr`** (#530, #531, #534). This completes the sparse direct line alongside `sparse_lu`, `native_klu`, `supernodal_lu` and `supernodal_ldlt`. In `sparse_ldlt` the per-term square is still rounded in `Value` before reaching the accumulator, a limit documented at the call site.
- **Accumulator policy for Householder reflector construction and application** (#537). `householder`'s sum of squares and the per-column/per-row dot products in `apply_householder_left/right`. The default path keeps the threaded fast path untouched; a non-default accumulator runs a serial loop, since the threaded combiner does not reason about a caller's accumulator type. **Not yet reachable from `qr`/`lq`/`svd`**: `qr` calls `apply_householder_left` without forwarding an accumulator. Tracked in #261.
- **Accumulator policy for the iterative eigensolvers: `power_iteration`, `lanczos`, `arnoldi`** (#518, #528, #529, sub-issue #527). These route the Rayleigh quotient, Lanczos's α/β and Arnoldi's Hessenberg entries and residual norm through the accumulator. On the well-conditioned test problems the error is dominated by Krylov convergence, not accumulation, so the accuracy tests assert both configurations reach the tolerance floor rather than a strict ordering.
- **The eigensolvers' `tol` is non-deduced** (#540). It is now `std::type_identity_t<T>`, so `power_iteration(A, v_float, 1000, 1e-6)` compiles. `T` comes from the vector alone; before, a `double` literal tolerance conflicted with a `float` vector in deduction.

### Fixed

- **SIMD scalar tails round the way the vector body does** (#513, resolves #512). `reduce_dot`, `reduce_dot_widen`, `reduce_sum_squares` and `axpy` used `fma()` in the vector body and a plain multiply-add in the scalar tail, so an element's rounding depended on its index. For `axpy`, where every element is an independent output, the first `W·⌊n/W⌋` entries were computed differently from the rest. The tail now applies the body's own batch primitive to a broadcast and reads one lane back. Mirroring Highway's `MulAdd` branch instead failed on clang + Highway, and a decomposed `c + a*b` could be re-contracted under `-ffp-contract=fast`.
- **The Lanczos accumulator test is back** (#540). #529 rewrote it in place into the Arnoldi test instead of adding one alongside it, which left `lanczos`'s accumulator path untested; the suite's case count did not move because the whole file is one ctest entry.
- **`test_integer_wrapping_generic` builds on glibc 2.43** (#541). glibc now declares C2y's `uabs` in `<stdlib.h>`, which made the test's own `uabs` ambiguous on GCC and Clang. It is renamed `abs_as_u32` and the reference helpers moved into `mtl::test`.

### Documentation and maintenance

- **The release checklist starts from the commit range, not from memory** (#510), after the 5.12.0 CHANGELOG covered 7 of 28 PRs. The 5.12.0 entry was completed in #509.
- CI action bumps: `softprops/action-gh-release` 3.0.3 (#520), `actions/deploy-pages` 5.0.1 (#519).

## [5.12.0] - 2026-08-27

Two programmes. **On-node parallelism for emulated formats** — the threaded
kernels that the BLAS-scalar gate had been keeping them out of — together with the
completion of #450's integer exclusion through `itl/`. And **the nc model**: the
jc partition made measurable, timed on four microarchitectures, and then adopted
as the default on evidence rather than argument.

Two breaking changes, both narrow and both removing instantiations that already
returned wrong answers; see **Breaking** below before upgrading.

### Breaking

- **`mtl::itl` requires a `Field` element type — solvers, preconditioners and smoothers** (#503, #505). Every Krylov solver computes its step lengths as ratios in the element type: `cg`'s `beta = rho / rho_1` and `alpha = rho / dot(p, q)`, ten such divisions in `qmr`, eight in `tfqmr`, at least two in every one of the ten including `cgs` and `gmres`. On an integral type that division **truncates**, so the iteration was nonsense from the first step — it ran, it converged or it did not, and it returned a confident wrong answer with no assertion and no flag. The preconditioners and smoothers are a **separate entry point**, constructed before any solver sees them, so `pc::ilu_0<int> M(A)` truncated its factorization at construction and a solver gate would never have fired. This is #450's `lu_factor(dense2D<int>)` one and two levels up: ℤ is a ring, not a field. New `FieldVector` (the vector counterpart of `FieldMatrix`) gates the eleven solver entry points including `gmres_inner`; `FieldMatrix` and `Field<Value>` gate the eighteen preconditioner and smoother types. **What breaks downstream:** integral element types in `itl` no longer compile. Every affected call site was already wrong — for `diagonal`, `jacobi`, `gauss_seidel` and `sor` it was worse than truncation, since `value_type(1) / A(i, i)` is **0 whenever |A(i,i)| > 1**, making the preconditioner the *zero operator*. float, double, complex and the custom number types are unaffected
- **`ilut`'s threshold parameter is the real magnitude type, not the element type** (#505). `magnitude_t<Value>`, which **is** `Value` for every real element type, so real users see no change. It was `Value`, which made `abs(w[k]) < drop_tol` compare a `double` against a `complex<double>`: `ilut<complex<double>>` named a valid type whose `factorize()` did not compile

### Added

- **Threaded dense GEMV and GEMM for non-BLAS scalar types** (#446). `is_blas_scalar_v` gated two unrelated questions at once — *"may this go to OpenBLAS or a SIMD micro-kernel?"* and *"may these output rows be split across cores?"*. Only the first is about the scalar type; a row partition hands each worker a disjoint set of output elements and runs the same per-element code the serial loop would. Every software-emulated format — posit, cfloat, lns, the dd/qd cascades — therefore ran its dense matvec and matmul on **one core** regardless of `MTL5_NUM_THREADS`. New `ThreadableDenseMatrix` / `ThreadableDenseVector` carry the storage shape only, with no constraint on the element type, and gate a row-partitioned wrapper around the **generic** kernel — deliberately not a reroute into `gemm_blocked`, which earns its keep through a vectorized micro-kernel and measured ~3.4× *slower* for a type Highway cannot vectorize. Measured on an i7, GEMM n=384 on a class-typed scalar, min of 5: flat before (**0.120 / 0.177 / 0.113 / 0.117s** at 1, 2, 4 and 8 threads) against **0.115 / 0.062 / 0.031 / 0.049s** after — **3.7× at four threads**. Bit-identical at every thread count, asserted with `==` rather than a tolerance
- **Threaded sparse CRS matvec in `mult`** (#446 follow-up). `mat::operator*(compressed2D, dense_vector)` had threaded this traversal for any value type since #221, but `detail::mult_sparse_crs` — the accumulator-aware kernel `mult(compressed2D, x, y)` dispatches to, and the one a mixed-precision sweep calls — ran it serially. The gather from `x` is what makes the forward kernel safe to partition and its transpose not. **3.8× at four threads, 4.8× at eight** on a scalar whose multiply costs what an emulated format costs. The honest counterweight is recorded with it: on a *cheap* scalar the same kernel gains only **1.18×**, because a `double` SpMV is memory-bandwidth-bound and the cores have nothing to do
- **`parallel_chunk_units<T>` and `row_grain<T>`** (#446). The 65536-unit chunk budget is a wall-clock quantity counted in operations, so it only fits a type whose multiply-add is one instruction. Charging an emulated format the same costs **parallelism**, not overhead: `parallel_for` caps the team at `n / grain` chunks, so a posit GEMM at n=64 would form four and idle half an eight-way pool. Class types get 1024. Unchanged for float/double — `row_grain<double>(nn)` **is** `65536 / nn`

#### The nc model: making the jc partition measurable, then choosing one (#479, #492)

- **The prerequisites that need no hardware** (#480). `balanced_nc` (the jc counterpart of `balanced_mc`), the two mediators `grid_imbalance` and `packed_b_bytes` recorded per point by `bench_blocking_ab`, models M0–M5 as pure functions, and `sweep_nc_models` to enumerate offline *where they disagree*. `balanced_nc` is deliberately **not** wired into the nest here — measuring whether it should be is a separate step from applying it. The work caught a defect in itself: `balanced_nc` first rounded the balanced `nc` up to a multiple of `nr`, which **undid the balancing** — a pre-registered control caught `m4_per_sharer` at n=276681 going from a perfectly even partition to 1.0038, the balancing step making the imbalance *worse*
- **The harness arm that made the models timeable** (#484). `gemm_blocked` read its jc block size from a compile-time constant, so six candidate models could be enumerated but not timed. The nest now takes a model **per call**, defaulted to the process selection (`MTL5_NC_MODEL`, M0 when unset) — per call because six arms must run back-to-back in **one** process to share a thermal state and a warmed pool, or the machine rather than the model becomes the thing under test. M0 short-circuits to the shipped constant rather than recomputing it, so the baseline arm *is* the code that ships and the control cannot have moved
- **`m7_sharer_gated`, added as a candidate and explicitly not as a default** (#497). M4 (per-sharer budget) had the largest wins measured anywhere in this work — median ×1.769 — but was not shippable ungated: the win is confined to the shapes the sweep selects and it costs ~1.2% on **square GEMM, the common case**. The gate is **structural**, which is the point: `jc_nt` is read from the *baseline* grid before any model runs, and on four machines it separates the shape classes exactly — 105 of 105 jc-parallel arms have `jc_nt ≥ 2`, and all 35 control arms have `jc_nt == 1`. Gated, every control keeps M0's `nc` **by construction** and cannot move

#### Benchmark provenance, carried through to the whole fleet (#442 follow-through)

- **`bench_all` and `run_int_bench` now record their own provenance** (#475). #442's contract says every new sidecar carries `git_commit`, `git_dirty`, `cxx_flags`, `governor` and `pool_size`; half the fleet never did. Every CSV the integer suite had produced, on all four machines, could not be traced to a commit, a compiler flag or a machine state — **including the data the entire VNNI conclusion rests on**. That is the exact failure #442 was written to prevent, and its own text names the precedent: the first Zen 4 run was AVX2 when AVX-512 was intended, and nothing in the data could say so
- **CI fails when a committed CSV has no provenance sidecar** (#478). A check that fails rather than a person noticing — the 28 pre-existing files are listed in `benchmarks/data/.sidecar-exempt` and cost nothing; what the check forbids is **adding another**. Retro-fitting them is deliberately not attempted, since the information was never captured and inventing it would be worse than its absence. The list only ever shrinks, and the checker enforces that from both sides: it also fails when an exempt file *has* gained a sidecar, or names a CSV that no longer exists, so the exemption list cannot rot into a permanent amnesty

### Fixed

- **Integer overflow is no longer UB in the sparse and remaining L1 generic loops** (#461). #460 defined the wrapping contract for the dense path; these loops were outside it and still accumulated with a plain `+=` / `*=`. Routed through `detail::generic_fma` and two new siblings — `generic_add` for the loops that accumulate a term they did not form by multiplying, `generic_mul` for `scale` — across `mult_sparse_crs` and its transpose, `axpy`, `scale`, six accumulations in `norms`, and the eager `operator*` loops in `mat/operators.hpp`, which were not on the issue's list but are the same defect two lines from one that was. All are the plain expression for every non-integral type, so float, double, posit, LNS and fixpnt are unaffected
- **`std::abs` at the minimum of a signed type** (#461). UB — there is no positive 2^(N−1) — so `one_norm(dense_vector<int32_t>)` over full-range data was undefined *before any accumulation happened*, and it is reached by exactly the test the wrapping fix requires. New `generic_abs` returns the wrapping answer. The consequence is recorded rather than hidden: the wrapped |min| is negative, so it never wins `infinity_norm`'s max — an integer norm is **defined** and reduced mod 2^N, but it is only a *norm* when nothing overflowed
- **`ilut` could not be instantiated with a complex element type** (#505). Two causes: the threshold typing above, and two `std::sort(entries.begin(), entries.end())` calls that compared pairs lexicographically, requiring an ordered element type for a `.second` comparison that unique column indices meant never happened at runtime. Both fixed; the row 2-norm now accumulates |a|² rather than a², which agrees for real elements and is only a norm for complex ones
- **The ThreadSanitizer CI lane discovers its own targets** (#446). It built a hand-maintained list of `*_mt` targets but ran `ctest -R _mt`, which finds every `_mt` test whether or not it was built — so adding one failed the lane with `Could not find executable`, reported as a test failure inside a TSan job, which reads as a race and is not one
- **`balanced_mc` could return a block shorter than the register tile** (#488, fixed in #489). `plan_gemm_grid` floors `mc` at `mr` and says why in its own comment — "a block shorter than `mr` would waste the micro-kernel" — and `balanced_mc` then ran and lowered it straight back through that floor, because balancing works by *raising* the block count. At `mc=5` against `mr=6`, **every** ic block takes the micro-kernel's edge path, not just the trailing one it was written for. The argument for the change is not "sub-tile is wasteful": exhaustively over the 383,934 parameter combinations where the answer moves, the **padded** rows on the busiest thread are *identical* before and after — the old rule looked better balanced only in raw rows, and the padding erased exactly that difference. What did change is the total: the new answer does less work across all threads in **94.9%** of those cases, 2.28× less on average, 16× at best, and more in none
- **`packed_b_bytes` reported a panel larger than the nest builds, three ways** (#486, fixed in #496). It is the mediator #479 records per point and the left-hand side of M6's guard, so it has to be *true* rather than approximately true. It used the **accumulator** type where the panel is a `packed_buffer<TB>` (2× off for float operands into an fp64 accumulator, 4× for i8 into i32); it ignored the **column padding**, since `balanced_nc` deliberately does not round `nc` to a multiple of `nr` on the threaded path — so a ragged `nc` is the normal case, and this one was wrong even for `double`; and it ignored the **quad k-padding**. Resolved by answering #486's three questions rather than by making `nc` bigger, which a naive reading would have done and which the data says is the wrong direction
- **The benchmark harness measured warmup and called it convergence** (#493, fixed in #494). `bench_nc_models` printed "worst first-round excess over the minimum … (raise `--rounds`)" computed from round 0, which is a **warmup** question — raising `--rounds` cannot change round 0 at all. It misled in practice: on the Xeon session behind #485 it fired at 45.62% and advised doubling the machine time for a session whose 24 control arms agreed to within **1.48%**, and the false judgement was written into a committed sidecar. Now two numbers for two questions — convergence as the best time over all rounds against the best over the earlier two thirds, and warmup as a diagnostic only
- **The machine-identity guard never worked on ARM** (#487). `grep -m1 'model name' /proc/cpuinfo || tr -d '\0' < /proc/device-tree/model` — and `A || B` runs B only when A *fails*. On ARM the grep **succeeds**, returning a generic `ARMv8 Processor rev 1 (v8l)` with no board identity, so the device-tree fallback never ran on the one architecture that needs it. #439's protection — do not write one machine's numbers into another machine's directory — was silently off on the Jetson for every sweep already committed. It failed in the *safe* direction, refusing a machine that was an Orin, which is why it was noticed; had the expected substring been something the generic ARM string contained, it would have accepted anything

### Changed

- **`detail::mult_sparse_crs` keeps its own copy of the CSR traversal** rather than delegating to the row-range kernel the way the dense path does (#446 follow-up). Delegating measured **6.5% slower** — starting the loop at a parameter rather than a literal `0` costs the optimizer something on the `starts[r] / starts[r+1]` pair, and the restated assertions that recovered the dense case did not recover this one. That 6.5% would land on `double` SpMV at `MTL5_NUM_THREADS=1`, the default, and the inner loop of every Krylov iteration in `itl/`. A test pins the two bodies to each other
- **The default jc block size is `m6_guarded`, and then the shape-gated per-sharer budget `M7`** (#429 first half in #490, #492 in #499). `balanced_nc` became the default in #490 on 840 arms across four microarchitectures and two dtypes, every one verified bit-identical to the baseline: M6 (M1 + guard) took 42 of 44 arms, median ×1.161, worst ×1.0002, **zero regressions**, where M1 plain had median ×1.152 but two regressions to ×0.82–0.89. **The guard is the mechanism, not a curve fit**, and that is why it shipped where an earlier candidate did not: lowering `nc` raises `njb`, which can take `jc_nt` 2 → 4, and each team holds its own `kc × nc` panel — so the resident set moves 16 MB → 24 MB, which a 25 MB L3 absorbs (×1.02) and a 16 MB L3 does not (×0.82, reproduced across three sessions including one with a pinned governor). Both terms are load-bearing, measured rather than argued: `grew` alone catches both regressions but declines two gains, `exceeds L3` alone catches both but declines 33 gains, the conjunction catches both and declines nothing. #499 then adopted M7 — M4 applied **only** where the baseline grid is jc-parallel, M0 everywhere else — against M6 on 1280 arms, again all bit-identical: Xeon +74%, i7 +108–116%, Ryzen +73–76% (all decisive against both the noise floor and session instability), Jetson +15–22% (supportive, its sessions too noisy to count as independent confirmation, recorded rather than averaged in). **Zero arms worse than M6 anywhere, zero regressions against M0, all 40 control arms unchanged.** The gate was pre-registered on the issue *before* the confirming run
- **`wrap_add` / `wrap_sub` / `wrap_mul` are exempt from `-fsanitize=integer`** by name (#461). That group bundles `unsigned-integer-overflow`, which is not a UB check but a lint for *accidental* wrap-around, and it fires on the three helpers whose entire contract is deliberate unsigned wrapping. The exemption predates nothing — the acceptance criterion could not have been met on `main` either — and is narrow, so accidental wrap-around anywhere else stays caught

### Documentation and data

- **The nc-model sweeps and their tooling** (#481, #482, #483, #485). The Xeon sweep and the tool hardening it exposed, a committed profile and README section so nobody retypes the invocation, a restamp of the Xeon sweep through that profile, and the timing run whose headline is that **balance explains 92% of the variance**. Committed benchmark data for all four machines — Xeon E5-2420 v2, i7-12700K, Ryzen 9 8945HS, Jetson Orin Nano — across the nc sweep, the nc-model timings and the provenance re-runs
- **Figures refreshed against re-run data** (#473, #474, #476). The Zen 4 claim that the data "disagrees" was stale — it had been re-run — and the figures across all four machines now match the provenance re-runs rather than the pre-contract ones
- **Two documents that stopped describing fixed things as open** (#491, #495). The L3 tripwire is no longer waiting on `balanced_nc`, and the convergence metric is no longer a known defect
- **The BLIS five-loop GEMM, panels and micro-panels** (#498), written up in `docs/algorithms/`

## [5.11.0] - 2026-08-22

The integer-lane release. `batch<T>` gains 32-bit integer lanes, the two widening
dot kernels the hardware has instructions for, an integer GEMM, and the VNNI /
SDOT micro-kernel that puts those instructions inside a GEMM — measured on four
machines across two ISAs. **No breaking changes.**

**Two fixes here change results for existing `float`/`double` code** and are worth
reading before upgrading: a **GCC 13 miscompile** of AVX2 integer reductions, and
**strided vector views reaching contiguous fast paths** through ten operations —
`dot_real` over a stride-2 view returned 14 where the answer is 44, which
predates the integer work and affects a column of a row-major matrix. See
**Fixed**.

### Added

#### Integer lanes, and the widening dot kernels the epic was for (#451)
- **`batch<T>` accepts `int32_t` and `uint32_t` lanes**, so `dot` and both `gemv` orientations run the SIMD kernels for integer vectors instead of falling to the generic scalar loop (#460). The boundary is deliberate at both ends: 8- and 16-bit lanes are worth having only *with* the widening accumulate they exist for, and 64-bit integer multiply is emulated before AVX512DQ, so a `batch<int64_t>` would advertise a vector multiply that is a scalar loop in disguise. Integer arithmetic is **two's-complement wrapping** — what Highway specifies and what every target ISA does — which buys a property floating point cannot offer: addition mod 2³² is associative, so an integer reduction is **bit-identical across lane counts, unroll factors, backends and thread partitions**. The tests assert exact equality against a closed-form reference and never mention accumulation order. Division is not offered on integer lanes, matching the position #450 took one level up
- **`dot<int32_t>` over `int16_t` uses the hardware widening multiply-accumulate** (#463) — `vpmaddwd` on x86 (`pmaddwd` at SSE), `SMLAL`/`UMLAL` on NEON — one instruction for the widen, the multiply and the accumulate, verified at the instruction level rather than only by value. 16-bit types are **operands, not lanes**: `batch<int16_t>` deliberately does not exist, because a 16-bit lane's value *is* this accumulate. The overflow contract is the substance: products are always exact (|−2¹⁵·−2¹⁵| = 2³⁰ fits an int32), but the **sum wraps soon** — worst case at k = 3, ~36 for random signed data. The useful regime is small operands rather than short vectors: at *b* bits of operand magnitude the headroom is ~2^(31−2b) terms. This kernel may use an instruction the float one may not, because `ReorderWidenMulAccumulate` permutes which product lands in which lane and guarantees only the total — disqualifying for a floating accumulator, unobservable on integer lanes
- **`dot<int32_t>` over 8-bit operands uses the quad multiply-accumulate** (#464) — `vpdpbusd` on x86, `SDOT`/`UDOT` on NEON — four products into each 32-bit lane per instruction. Verified as **codegen** on icelake-server, sapphirerapids and znver4, which matters because Cascade Lake has AVX512-VNNI without Highway's full `HWY_AVX3_DL` set and so takes the decomposed path with identical results and more instructions. Eight bits is the width that matters for **headroom**, not lanes: halving the operand quarters the product, so the same int32 accumulator holds ~131 000 terms for `i8×i8` against 3 for `i16×i16` — four to five orders of magnitude, and the reason the quantized-inference instructions are 8-bit. Tested rather than asserted: 100 000 worst-case int8 terms sum exactly. The signedness asymmetry is handled at **two levels**: `simd::reduce_dot_widen` offers exactly the three pairings the instruction offers and rejects `(int8, uint8)` at compile time naming the fix, while `dot`/`dot_real` accept every pairing and stay fast by swapping the operands onto the native instruction — a dot product is symmetric, so refusing one for a hardware reason would break generic code and dropping to the generic loop would cost an order of magnitude unremarked
- **Integer GEMM: same-type int32, and 8/16-bit operands accumulated in int32** through the blocked nest's widening load (#468). The nest, the packing and the micro-kernel needed **no changes** — they were already generic over (accumulator, operand) from #176; what was missing was `batch::load_widen` for integers, which phase 0 had disabled pending the signedness convention and overflow contract that #463/#464 then supplied. The tests include one a float GEMM cannot make: the blocked nest must be **bit-identical** to the naive triple loop, because it reorders the k loop across `pc` blocks, partitions m across threads and accumulates in a register tile — all of which is addition mod 2³², which is associative

#### Benchmark integer arms, and the guard that is their substance (#465)
- **`--suite int`** runs fp64/fp32 baselines against int32, int16→int32, int8→int32 and uint8×int8→int32 for `dot`, and int32 for `gemv`, at identical sizes so the comparison lands in one CSV. The dot sweep is by **footprint** — 1K to 4M elements, L1 through DRAM — because a dot is a streaming reduction and two effects must be separated: at large *n* it is bandwidth-bound and int8 moves one byte per element against fp64's eight, so a ~8× speedup is expected on **any** machine, VNNI or not, while the instruction only shows at L1-resident sizes
- **`run_int_bench.sh` refuses to time a build without the instruction it claims to measure.** Nothing in a timing distinguishes `vpdpbusd` from the `vpmaddwd` decomposition, and having the hardware is not sufficient — Highway selects its VNNI target only on the full AVX3_DL conjunction (VNNI plus VBMI, VBMI2, BITALG, VPOPCNTDQ, VAES, VPCLMULQDQ), so an AVX-512 machine with VNNI can still compile to the slow path, and **MSVC defines none of those macros**, so the existing MSVC Zen 4 profile cannot produce a VNNI build. `--allow-decomposed` measures it anyway and labels the run so the CSV cannot be mistaken. Both guards were tested by firing them. `build_isa` now carries `AVX512VNNI`, `AVX3_DL`, `AVX10.2`, `DOTPROD` and `I8MM`, since it previously recorded `AVX512F` and stopped

#### The VNNI / SDOT GEMM micro-kernel (#469)
- **`mult_quad` drives the hardware quad multiply-accumulate** — `vpdpbusd` on x86, `SDOT`/`UDOT` on NEON — four k-values per instruction against the widening path's one. `vpdpbusd` consumes four k-values at once, so it needs a **quad-interleaved pack** (`Ap[…][i*4+q] == A(i, 4g+q)`, and the same for B, with k zero-padded to a multiple of four) and a micro-kernel whose left operand is a **broadcast quad** rather than a broadcast scalar: a 32-bit splat of four bytes, so lane *j* accumulates `sum_{q<4} A(i,p+q) · B(p+q,j)`. `gemm_blocked` gains `TA`/`TB` as separate operand types — `(u8,i8)` is VNNI's native shape and the two must differ — plus a `gemm_kernel` template argument; the five loops, cache blocks, thread grid, cooperative B-pack and exception handling are shared, since none of them depend on which micro-kernel runs. `(i8, u8)` is **rejected rather than reordered**: a dot product is symmetric so swapping fixes it there, but a GEMM is not, so column-major C — computed as `C^T = B^T A^T` — cannot take the asymmetric pairing and falls to the generic loop
- **The kernel selection is an explicit template argument, not inferred from the element types.** It was inferred at first, and since `(i8,i8)` is valid input to *both* kernels that silently rerouted `mult`'s widening path — through a **completely green test suite**, because the two kernels agree **bit for bit** and no result can tell them apart. The benchmark caught it: the two int8 arms began reporting the same number to three digits, so the arm meant to be the control had stopped being one. `gemm_kernel::widening` is the default, `mult` is unchanged, and a **structural** test pins the default since a result-based one provably cannot
- **`has_native_quad_dot_v<NA, NB>` reports quad support per operand pairing**, because the hardware is per pairing and the two ISAs implement **opposite** ones first: x86 gets `u8×i8` at AVX3_DL and the symmetric pairings only at AVX10.2; ARM gets `i8×i8`/`u8×u8` with FEAT_DotProd and `u8×i8` only with I8MM. A single flag mislabelled at least one arm on every machine measured, and a cross-machine comparison that pairs arms by *name* gets the sign of the effect wrong — the fastest arm inverts between Zen 4 and a Cortex-A78. `quad_dot_native_support` summarises as `none`/`partial`/`all`, and **`partial` is what every machine measured so far reports**. `has_native_quad_dot` keeps its original *any-pairing* meaning so no committed sidecar changes meaning. The gates now use Highway's own conditions (`HWY_TARGET <= HWY_AVX3_DL` is literally the gate in `x86_128-inl.h`) rather than a hand-reconstructed seven-macro AVX-512 conjunction
- **Committed int-suite run profiles for all four machines** (`benchmarks/machines/*-int.sh`), so the arch flag, pin list, output directory and `--allow-decomposed` decision live in the repository. The two decomposed profiles assert `--allow-decomposed` on the operator's behalf — on those parts the decomposition *is* the measurement — while the two native ones deliberately do not, so a build that misses its ISA stops. The Xeon pins `0,1,2,3,4,5` where every other profile pins `0,2,4,…`: its SMT siblings are blocked `(0,6)`, not adjacent pairs
- **`verify_gemm_int` checks every integer GEMM arm against a 64-bit reference**, outside the timed region, and **fails the run** rather than warning. `measure` only invokes the lambda and records elapsed time, so before this no GEMM arm ever *read* its output: a kernel returning nonsense produced a well-formed CSV row, and an unread output is also the shape of work a compiler may delete

### Changed

- **The integer-lane results are recorded in the living assessment, and the i7 corrected them** (#467). On a Zen 4 with native `vpdpbusd`, `dot` with `uint8 × int8` reaches **26×** over fp64 at n = 4M — almost all of it **bytes**, one per element against fp64's eight. The instruction's share looked like 1.42× from that machine alone (native `u8×i8` against emulated `i8×i8`, same run), but those two arms also take **different decompositions**: on the i7, where *both* are decomposed, the same pair still differs by 1.17×, putting the instruction at **~1.2×** net. Nothing in the Zen 4 data could have exposed it, and the claim stood for a day before the control arrived. The i7 also retires the 2013 Xeon as the bandwidth control — reaching 15.4× at n = 4M **without a usable VNNI instruction** is the clearest statement of the finding. §7 records the capability fact behind that: the i7 *has* AVX-VNNI silicon and MTL5 cannot reach it, because Highway implements the quad accumulate only in its AVX3_DL target, gated on AVX-512 macros Alder Lake does not have. Adds the hardware expansion plan — nine candidates written as experiments rather than a shopping list
- **The int8 GEMM claims are now measured on four machines, and the single-machine ones did not survive** (#470). #469 concluded from the Xeon alone that the quad kernel is worth "~1.25×" and that a VNNI purchase would be "buying something we already have". Both were wrong. The kernel effect ranges **1.27×–3.64×** — the Xeon is the low outlier by about a factor of three — and only the machines *with* the instruction beat fp32 by a margin worth having: the two decomposed parts land at 1.01× and 1.09× — beside fp32, not below it — while the two native parts reach 2.20× and 3.29×. The `native ÷ emulated` ratio is a **raw pairing ratio**, not the instruction's contribution: the pairings differ in signedness and decomposition path too, and netting the shape control (1.28× Xeon, 1.10× i7, measured where *both* pairings are emulated) puts Zen 4 at **1.74–2.02×** and the Jetson at 2.64–3.06×, the control acting in opposite directions because the machines implement opposite pairings. Against ~1.2× for the same instruction on a *dot*, this is the prediction the hardware plan made in direction and could not size — a dot is bandwidth-bound so instruction efficiency barely shows, a GEMM is compute-bound and shows it fully. The `best int8 ÷ fp32` column carries no pairing confound, comparing each machine's fastest int8 arm against its **own** fp32 GEMM, and is the one to quote when justifying hardware
- **The within-machine control for the instruction already existed.** The hardware plan said measuring it alone needs an AVX10.2 part or a Highway AVX-VNNI path, since forcing a decomposed Zen 4 build also drops AVX-512. Partial support **is** the control: native and emulated arms run in the same binary, on the same machine, in the same run. It is a control and not a clean one — the decomposition-path residue remains, which the fully-decomposed machines measure directly — so an ARM part that emulates *both* pairings is now worth as much as an AVX10.2 one

### Performance

- **`mc` is bounded at runtime by the strip of C the ic block accumulates into** (#457, #459). The L2 model sizes `mc` so the packed A block fills half of L2 and counts nothing else, while the same cache simultaneously holds that C strip. The obvious repair — adding the C term to the **compile-time** model — is falsified by its own calibration point rather than by a measurement: with *n* unknown there the strip must be `mc × nc`, and reproducing the shipped `mc = 64` then needs `mc·(kc+nc)·sizeof ≤ 8.5·L2`, which is not a residency statement, and the `nr = 4` family needs 2.5 rather than 8.5. What survives is the same idea in the right place — the strip is `mc × min(n, nc)` and *n* is known **at the call**, which is already where `mc` is capped for the thread budget
- **A is not charged against that budget, and the measurement decided it** (#459). Charging A+C fires whenever the pair exceeds L2, but on a Xeon E5-2420 (3 arms × 6 rounds, one session, with `mconly` holding as a null control) every **win** was a shape where C *alone* exceeded L2 (2048², 4096²: 1.151×, 1.158×) and every **loss** was a shape where C already fitted and the bound shrank `mc` for nothing (1024², 96×4096: 0.854×, 0.832×). A is streamed into the packed buffer and consumed once per jc block; C is read-modify-written across the whole kc loop and is the operand that has to stay resident. Shipped **off**, as the `ccap`/`ccap2` benchmark arms, so the bound is measured before it is adopted; #453 is falsified and #458 opened
- **The A/B analyzer was hiding a 15% effect and blaming the machine for it** (#459). It decided two arms were "identical" from their *configured* `kc`/`mc`, which are the same for all three arms on that machine — so it reported "null (identical blocking)" **and** raised an integrity failure against the same points. Identity now means the arms ran the same **plan** (`mc_used`, `ic_nt`, `jc_nt` per point, from #448), which is what it always meant to say; CSVs predating `mc_used` fall back to the old comparison, and every known case was re-verified

### Fixed

- **A GCC 13 miscompile on AVX2 integer reductions** (#460). The four interleaved accumulator chains are legal to reassociate on integers, and GCC 13 fuses them into one contiguous reduction while advancing three of them at half the required stride — silently wrong for **176 of the first 299** compile-time-constant lengths, `int32`/`uint32` only, Clang unaffected. Caught by CI's FP-contract lane; the emitted assembly accounts for the wrong value bit for bit. Integer reductions now run **one** accumulator, which is the right shape for them anyway — the loop-carried dependency is a 1-cycle add, so there is no latency to hide — and the floating-point path is byte-identical, verified
- **Strided vectors reached the contiguous fast paths** (#460). `strided_vector_ref` supplies `data()` and `size()`, which is all `BlasDenseVector` asked for, so **ten operations** accepted it and walked `data()` with unit stride: `dot_real` over a stride-2 view returned 14 where the answer is 44. This affected `float` and `double`, predates the integer work, and a column of a row-major matrix is exactly such a view
- **Integer overflow was undefined behaviour in the generic dense loops** (#460) — the path an integer `mult` takes in the **default** build, since `MTL5_NATIVE_FAST_GEMM` is off. The wrapping helpers were also not performed wide enough to be defined: integral promotion sends anything narrower than `int` to *signed* `int`, so `uint16` operands overflowed it, reachable as `dot_real` over a `dense_vector<int16_t>`
- **Shell scripts checked out with CRLF on Windows and could not run under WSL** (#466). There was no `.gitattributes` at all, which CLAUDE.md's cross-platform rules already required, so **all fifteen** tracked shell scripts were affected — `preflight.sh`, every `run_*` harness and every machine profile — meaning no part of the benchmark contract could be executed from a Windows checkout. `*.sh`/`*.bash` are pinned to `eol=lf`; `*.ps1`/`*.bat`/`*.cmd` keep CRLF since they only run on Windows; `.mtx`/`.csv` are pinned explicitly because the IO tests compare fixtures byte for byte. Repository content is unchanged (`git add --renormalize .` stages nothing) — only checkout behaviour, which is the whole defect
- **Undefined behaviour in the quad pack** (#469). Both pack routines hoisted a source pointer out of the padding guard, forming `A + (i0+i)·rs` for rows past the end of the source. The value is never loaded, but *forming* the pointer is already undefined. Neither sanitizer catches this — ASan sees no bad load because there is none, and UBSan's `pointer-overflow` check tests wraparound rather than escape from the object — so UBSan runs were clean before and after; it was found by reading
- **`mult_quad`'s documented generic fallback was a hard compile error** for any `Matrix` without an `orientation` alias (#469). `interface::is_row_major_v<MC>` was named at function scope, outside any discarded branch, and the concept does not require that alias — `compressed2D` and `transposed_view` both lack it — so the path that existed to keep the function "always correct, never merely fast" could not be reached by the types it existed for

## [5.10.0] - 2026-08-17

A benchmarking-infrastructure release, and the experiment it was built to run.
Two breaking changes, both narrow; see **Breaking** below before upgrading.

### Breaking

- **`Field<T>` is now false for integral `T`, and the factorizations require it** (#450). `lu_factor(dense2D<int>)` used to compile and return a **truncated factorization** — right shape, right type, wrong numbers, no diagnostic. `Field` asked only that `a / b` compile and yield a `T`, which `int` satisfies, so every algorithm meaning *"I will divide and expect the quotient back"* accepted a type that cannot give it one. ℤ is a ring, not a field: only 1 and −1 have inverses. `Field` now excludes `std::is_integral` types, the new `FieldMatrix` applies it, and the **25 entry points that divide** — LU, QR, LQ, Cholesky (real + Hermitian), LDLᵀ incl. Bunch-Kaufman, SVD, eigen (general + symmetric), `inv`, factor and solve alike — require it. Integers keep `Scalar`, which is the honest statement: they add and multiply, so dot/gemv/gemm remain open to them (a ring is all those need). Custom number types are unaffected — posit, LNS, fixpnt and rationals are not `is_integral`. **What breaks downstream:** `vec<int> / 2` and integer matrix/scalar division, deliberately, since truncating division is the same hazard one level down
- **Runtime cache detection is opt-in and off by default** (#433). Introduced in #426 on the assumption that real cache sizes must beat constants tuned for a Haswell-class core, it **lost** on every machine measured. Enable with `MTL5_ENABLE_CACHE_DETECTION` if you want to evaluate it on your own hardware; the shipped blocking is byte-identical to pre-#426

### Added

#### A measurement contract for every benchmark (#442)
Each guard below was added *after* the matching error had already produced a number someone believed — a Zen 4 run that deleted the i7's committed CSVs, an analyzer that called a 4.8% "win" between byte-identical arms, a Jetson that asked for eight threads on a six-core part. The contract is the first layer written before the error rather than after it.
- **`benchmarks/preflight.sh` / `.ps1`** (#444) — runs before any measurement and **fails**, not warns, on a dirty working tree, a competing build or benchmark, or a thread count above the available cpus. Emits `key=value` machine state either way, so it lands in the sidecar rather than in the operator's memory of the session. The thermal gate fails **only where a sensor and a limit are both readable** — Windows desktop firmware usually implements neither, and refusing to run there would make the machine unbenchmarkable while passing silently would hide the gap; it records `unavailable` out loud. Governor is recorded and warned about, never failed: every machine in `systems.md` runs a non-performance governor, and a hard gate would block all of them
- **Build provenance in every sidecar** (#443) — `git_commit`, `git_dirty`, `cxx_flags`, `cmake_type`, regenerated at **build** time rather than configure time, so a sidecar cannot name a commit it was not built from. Plus **`build_isa`** (`mtl::util::build_isa_list`), read from the compiler's own predefined macros: `cxx_flags` is the build's *intent* and can omit the flag that mattered (`MTL5_NATIVE_ARCH` adds `-march=native` through `target_compile_options` and appears in no `CMAKE_CXX_FLAGS` variable), while `build_isa` is the *effect*. This is what finally answered whether a Zen 4 session had been AVX-512 or AVX2
- **The plan the GEMM nest actually runs** (#448) — `detail::gemm_plan_for<T>()` returns `mc`, `nib`, `njb`, `ic_nt`, `jc_nt`, `budget`, and `gemm_blocked` now *uses* it rather than recomputing the same three steps inline. Benchmarks record `mc_used` per point, so the parameter under test is in the record of the experiment testing it: three stages separate the configured `mc` from the one the loops step by, and the CSVs previously reported the first
- **Four selectable A/B arms** (#449) — `default`, `detected` (L1+L2), `kconly` (L1 → kc), `mconly` (L2 → mc), all the same source, run in **one session** with the order rotated per round. `with_detected_caches` takes the levels as an argument rather than reading macros, so every combination is unit-testable without recompiling
- **Per-machine run profiles** (`benchmarks/machines/`) — the pin list, thread counts, ISA flag and output directory for the i7-12700K, Jetson Orin Nano and Ryzen 9 8945HS, committed instead of retyped. Each **refuses to run on a machine it does not recognise**, since the CSVs are named by arm and the runner clears them before writing. The Jetson's output directory follows its `nvpmodel` power mode, because a 15 W run and a MAXN run are not comparable and one directory is how they would end up averaged
- **`mtl::util::build_isa_list()`** (`util/system_info.hpp`) — the ISA the binary was compiled for, distinct from `cpu_simd` (what the machine supports). Emitted as `build_isa=` in every sidecar
- **The integer accumulation envelope, measured** (`tests/unit/simd/test_int_accumulation.cpp`) — how deep an integer dot product can go before an `int64` accumulator overflows, as a contract test rather than a rule of thumb. ≤16-bit operands are safe past a million terms in both the zero-mean and the offset regime; only full-range operands genuinely fail. Portable by construction: a product of two `int32` always fits an `int64`, so only the running sum can overflow and checked addition detects it without `__int128`

### Fixed
- **The GEMM thread grid is planned, not greedily filled** (#441). `ic_nt` was taken as `min(budget, nib)` and `jc_nt` as the integer quotient, which throws the remainder away: at budget 6 with `nib = 4` that is 4×1 = 4 of 6 threads, and with `njb = 1` (square problems) no `jc` parallelism compensates. `plan_gemm_grid` searches the legal factorizations and also caps `mc` so the ic partition can fill the machine. Measured: i7 1024³ at 8 threads 0.551 → 0.707, Zen 4 0.590 → 0.928, Jetson 0.760 → 0.938 relative to the shipped blocking
- **Cache detection is deterministic and shared-cache aware** (#436) — per-core budgets divide by the number of cores sharing a level, and SMT siblings no longer halve L1d/L2
- **Preflight no longer fails on the harness's own output** (#447) — the PowerShell driver builds before it measures and wrote its cmake logs beside the CSVs, so the run tripped over files it had just produced. Logs are gitignored, the dirty check excludes the harness's own `OUTDIR` (contained to `benchmarks/data/<machine>` so it cannot become a hole through the gate), and `-AllowDirty` exists because `set ALLOW_DIRTY=1` is cmd.exe syntax that silently does nothing in PowerShell
- **A per-machine `OUTDIR` is required, with no default** (#439) — the CSVs are named by arm and the runners delete them before writing, so a shared default destroys another machine's committed results. Which is exactly what happened once
- **The effective thread pool is recorded** (#440) — `thread_pool` clamps `MTL5_NUM_THREADS` to `hardware_concurrency`, so a request of 8 on a 6-core part measured 6 while the CSV said 8; the `pool` column records what ran
- **`CMakePresets.json` lowered to schema v3** so CMake 3.22 can read it (#435)
- **A wall-clock ratio no longer gates every PR** (#454). `sparse_test_native_klu` asserted `time_ratio < 13.0` on a ratio of two single timings, in the fast tier, on shared cloud runners — it failed on macOS on a PR that changed no C++ at all (14.997), and sampled three times on an *idle* machine the statistic itself moved 31% (5.24, 5.91, 6.87). Nothing algorithmic was lost by removing it, because the same test already asserts `fill_ratio < 8.0`, and fill is the **deterministic** observable of the same property: a sparse factorization's asymptotic cost is driven by fill growth, and the clock measures fill plus noise. The timing claim moves to `tests/regression/sparse/test_klu_scaling.cpp` in a **stricter** form — minimum of 3 samples per size, both refinement steps checked rather than only the last, and a floor requiring the baseline to exceed 1 ms so the ratio cannot degenerate into a timer-resolution artefact. The unit test drops from **10.19 s to 1.49 s**. `regression_itl_test_gmres` also gets the 600 s timeout `cg` and `bicgstab` already had: at 8m06s on a Xeon E5-2420 v2 it timed out at the 300 s default, making the regression tier unrunnable locally on any machine slower than a CI runner

### Performance
- **`run_scaling` and `run_sweeps` build every variant before measuring any of them** (#445) — each backend used to be built and then immediately measured, so every arm was timed on a machine still hot from compiling its own binary while the next compiled during the previous one's cooldown. MKL's `setvars.sh` is now sourced in a subshell for both configure and run, so oneAPI's `LD_LIBRARY_PATH` cannot leave the openblas and blis binaries resolving MKL's libraries while still labelled as themselves

### Changed
- **Performance studies are a top-level documentation section** (`docs/performance/`), lifted out of Design: they answer "what did the machine do", not "how is it built"
- **[Cache blocking A/B](docs/performance/cache-blocking-ab-study.md)** — the four-machine experiment written up with its hypothesis, exact sign and permutation tests, identical-binary calibration and verdict. The headline: **raising `mc` is the harm and it is visible with one thread; raising `kc` is free serially.** The earlier conclusion, which had it backwards, is corrected in place. Neither parameter is ever a win, which is why detection ships off
- **The analyzer fails identical-parameter arms that disagree systematically** — arms sometimes collapse onto each other (on Zen 4 `kconly` *is* `default`), and those pairs measure the session rather than the code. It disqualified a Jetson session whose round-to-round spread was larger than the effect under test
- `ROUNDS` is rounded up to a multiple of the arm count, so the rotation balances exactly

## [5.9.1] - 2026-08-13

### Performance

- **Sparse LU refactor 23% faster via `sparse_lu_refactor_in_place` / `supernodal_lu_refactor_in_place`** (#310). The reported defect was real: `*_refactor` installed through `set_factor`, which unconditionally rebuilds both level-solve schedules, even though a same-pattern refactor leaves `col_ptr`/`row_ind` byte-identical and the schedules are **value-agnostic** — they cache positions into the factor's value arrays, not the values. But fixing exactly that measured **~2%**. The value-returning API copies `prev`, and copying the schedules (two `nnz`-length `size_t` arrays each) costs about what rebuilding them costs, so removing the rebuild *moved* the O(nnz) work rather than removing it. The win needed the copy gone too: the in-place entry points replay the values on the installed pattern and install them without copying pattern, schedules, or permutations. Measured on a 6400-DOF 5-point grid (`nnz(L)+nnz(U)` = 390K, GCC -O2, min of 5 runs): **26.3 → 20.3 ms/refactor**, with markedly lower run-to-run variance since no large allocation remains on the path. `sparse_lu_refactor`/`supernodal_lu_refactor` keep their signatures as "copy `prev`, refactor in place", and `native_klu_refactor` inherits the change through its per-block call
  - **`set_factor_values`** (`lu_numeric`, `supernodal_lu_factor`) is the validated value-only install: it requires a factor already installed and re-checks the value counts against both the installed `nnz` **and** the schedules' `built_nnz` staleness guards — the same guards the solves assert on — so a pattern change cannot slip through silently. `set_factor` remains the entry point for that. The install is ordered first in both refactor paths because every member update after it is noexcept, which gives the whole operation a strong guarantee: values are computed into scratch arrays and installed only after the last column succeeds, so a zero pivot leaves the factorization untouched and still solvable with its previous values (asserted, not assumed)
- **Wide/short dense-matrix expressions now parallelize at all** (#313). The `dense2D` expression sweeps (ctor / `=` / `+=` / `-=`) made each **row** one `parallel_ewise` work unit, and `thread_pool::parallel_for` runs serially when `n < grain*2` — so a `1 x 300000` assignment had `n == 1` and could never split, however much work the row held. Same wide-shape gap #311 closed for GEMM. `detail::parallel_ewise_2d` flattens `(r, c)` to a linear element index `[0, rows*cols)` **before** chunking, so the split follows the element count and `1 x N` parallelizes exactly like `N x 1`. Two things worth stating because the obvious implementation gets them wrong: each chunk walks `(r, c)` incrementally from a single division at its start, so the per-element cost is an increment and a compare rather than the `t / cols`, `t % cols` a per-element decomposition would pay; and `work_per_elem = 1` yields `grain = 65536` **elements**, exactly the chunk size the row form's `65536 / num_cols` rows produced, so tall matrices see identical splitting behaviour and only the boundary alignment changes (row-aligned → element-aligned), which element-wise results cannot observe. Bit-identity holds by construction — row-major visit order is unchanged, each element is produced by exactly one chunk, and the per-element computation is thread-independent — and is asserted with `==` on wide shapes through all four sweeps. The split itself is **observed rather than inferred**: a probe expression records which thread evaluated each element, an assertion that fails on the row-per-unit sweep (`1 > 1`). TSan clean at `MTL5_NUM_THREADS=4`. The second half of #313 — the ~K× too-coarse grain for the opt-in lazy `mat_mat_times_expr`, whose `operator()(r,c)` is a length-K inner product — is split out to #424, since it needs a public per-element work-hint trait

## [5.9.0] - 2026-08-07

### Added

#### Complex (Hermitian) dense factorizations (#353)
`cholesky`, `qr` and `lq` did not compile for `std::complex`, failing first on relational operators applied to a complex where a *magnitude* was meant. Repairing only those comparisons would have produced routines that compile and compute the **wrong** result, by a different mechanism in each: `cholesky`'s unconjugated inner product yields `L·Lᵀ` rather than the `L·Lᴴ` a Hermitian matrix has, while `qr`/`lq` additionally need `Σ|z|²` in place of `Σz²` and a reflector written `I − τ·v·vᴴ` rather than `I − β·v·vᵀ`. Neither fix repairs a comparison.
- **`mtl::cholesky_h_factor` / `mtl::cholesky_h_solve`** (`operation/cholesky.hpp`) — `A = L·Lᴴ` for Hermitian positive definite input. The pivot is accumulated in the **magnitude** type rather than the element type, which is what makes the positivity test well-formed: an ordering is exactly what the element type lacks. Rejects a non-real diagonal with `CHOLESKY_NOT_HERMITIAN`. `cholesky_factor` is now restricted to real element types with a diagnostic naming the alternative — unlike `ldlt` there is no complex-symmetric variant to offer, since "positive definite" is a statement about an ordering (#360)
- **Complex Householder, QR and LQ** (`operation/householder.hpp`, `qr.hpp`, `lq.hpp`) — the reflector is now `H = I − τ·v·vᴴ` with `H·x = β·e₁` and β real, built as in LAPACK `zlarfg`. `H` is unitary but **not Hermitian** for complex τ, so `H⁻¹ = Hᴴ`; that lands as `conj(tau)` in `qr_extract_Q`, plain `tau` in `lq_extract_Q`, and a conjugated row plus `Hᴴ` on the LQ factor side. Verified `‖QᴴQ−I‖ ≤ 7.8e-16` and `‖QR−A‖ ≤ 7.0e-16` over square, tall and wide shapes (#361)
- `hessenberg_factor` and `eigen_symmetric` now **reject** complex element types. They apply `H·A·H`, a similarity transform only because a real reflector is Hermitian and involutory; making `householder()` complex-capable would otherwise have let them compute a non-similar matrix. The Hermitian reduction is tracked in #362 (#361)

#### Hermitian eigenproblem — unitary reduction (#362)
The guards above are lifted. `hessenberg_factor`/`hessenberg`/`tridiagonalize`, `eigenvalue_symmetric`(`_generic`) and `eigen_symmetric` now accept complex element types via the **unitary** reduction `A → H·A·Hᴴ` — the right factor passes `conj(τ)` to `apply_householder_right` (the same adjoint bookkeeping #361 worked out for `qr_extract_Q`), a genuine similarity since `H⁻¹ = Hᴴ`. For a real element type `conj` is the identity, so every real path stays **bit-identical**: the QR-iteration scalars are typed `magnitude_t<value_type>` (which *is* `value_type` there), and eigenvalues come back as that magnitude type (real for Hermitian).
- **The phase, and where it is actually exercised.** A Hermitian tridiagonal has a real diagonal but phased subdiagonals; making them real is a diagonal unitary similarity `Dᴴ·T·D` that preserves the spectrum, so `eigenvalue_symmetric` needs only `|T(i+1,i)|` while `eigen_symmetric` folds `D` into the eigenvectors so `A·v == λ·v` (skip it and the eigen**values** still look right — the silent-wrong shape #352/#353 kept hitting). But MTL5's `householder()` reflects to a **real β**, so for `n ≥ 3` the reduction yields real subdiagonals *for free* and the fold is a no-op ±1; the phase is genuinely complex only when the reduction is **skipped** (`n < 3`), where `T(1,0)` is the original off-diagonal. The `2×2` tests (`[[2,i],[-i,2]]`, and an off-axis `[[1,1+i],[1-i,2]]`) are therefore the cases that *pin* the fold — drop it and their eigenvectors come back real and fail the residual
- **The #361 guard had been covering nothing.** It sat on `eigenvalue_symmetric_generic`, which never calls `householder`; the compile-failure test matched its regex and passed while the actual reduction site, `eigen_symmetric`, stayed open. The two compile-failure pins are retired and the reduction site is what the new tests exercise. Invariants asserted self-consistently (no LAPACK dependency): real eigenvalues, `A·v == λ·v` per pair, `Qᴴ·Q == I`, and the reconstruction `V·diag(λ)·Vᴴ == A` — the check that catches a *non-similar* reduction, which a merely-unitary `Q` does not (#361's lesson). `eigenvalue_symmetric_generic` also gained a `0×0` guard before its `e(n-1)` sentinel write

#### LAPACK Hermitian eigensolver + native cross-validation (#415)
- **`cheev`/`zheev` bindings** (`interface/lapack.hpp`) and a **`BlasHermitianMatrix`** concept (`interface/dispatch_traits.hpp`); `eigenvalue_symmetric` routes a complex Hermitian matrix to `heev` under `MTL5_HAS_LAPACK`, mirroring the real `syev` path. Eigenvalues `W` are real, `heev` takes an extra real `rwork` of length `max(1, 3n−2)`, and the optimal `lwork` returns in the *real part* of the query's `work[0]`
- This gives the native complex reduction a **reference oracle**. The self-consistent #414 invariants catch a *phase* bug but not an algorithm that is self-consistently wrong; `test_lapack_dispatch` now cross-checks `eigenvalue_symmetric_generic` (native) against `zheev` and they agree to `1e-9` on known, degenerate (`{2,2,2,10}` from `2I + v·vᴴ`), and dense spectra

#### LAPACK dispatch for the default (row-major) matrix type (#417)
`dense2D` defaults to `tag::row_major`, and every LAPACK factorization/eigensolver dispatch guarded on `!is_row_major_v<M>` — so the **default matrix type never took the accelerated path**, and the pre-existing real `syev`/`geev` "dispatch" tests were silently running the generic path. Invisible because both paths return correct answers; the only decisive check is a **symbol assertion** — a row-major-only translation unit referenced *no* LAPACK symbols before and `dsyev_/zheev_/dgeev_/dgesdd_` (+ `dgetrf_/dgeqrf_/dpotrf_`) after.
- **Category A — the guard was redundant (#418).** `eigenvalue_symmetric` (`syev`+`heev`), `eigenvalue` (`geev`) and `svd` (`gesdd`) already build a column-major copy *through the `(i,j)` accessor*, so they are correct for either orientation; dropping `!is_row_major_v<M>` enables LAPACK for the default type at zero correctness risk
- **Category B — the guard was load-bearing (#419).** `lu`/`qr`/`cholesky` pass the raw `A.data()` buffer to Fortran, where a row-major buffer is the *transpose* of what LAPACK reads. Row-major now factors through a column-major scratch (copy in via `(i,j)`, LAPACK in place, copy the factor back via `(i,j)`), so the accessor-based solves read it unchanged. `cholesky_h_factor` **delegates to `cholesky_factor`** for real BLAS types — `L·Lᴴ` *is* `L·Lᵀ` there — which keeps the two entry points bit-identical (an invariant `test_cholesky.cpp` pins with `==`, which independent factoring would break once `cholesky_factor` uses `potrf`). A zero-dimension guard was added to all three (LAPACK rejects `lda == 0`)
- **The `#297` determinism tests move to a non-BLAS type.** They assert the threaded factorization is bit-identical to a serial *generic* reference — a property of the `parallel_for` kernel, not of LAPACK. Since the default `double` path now dispatches to LAPACK (a different algorithm), the LU/Cholesky determinism cases switch to `long double` (never `is_blas_scalar`), so `dense2D<det_t>` keeps exercising the generic parallel path in LAPACK and non-LAPACK builds alike; the `apply_householder_*` cases stay `double`, since those kernels never dispatch

#### Sparse × sparse product (SpGEMM)
- **`mtl::spgemm(A, B)`** (`operation/spgemm.hpp`) — Gustavson's row-by-row algorithm over the existing sparse accumulator (`sparse/util/scatter.hpp`, CSparse's `cs_scatter`), so work is proportional to the multiply-adds actually performed rather than `n³`. `compressed2D * compressed2D` previously fell through to the generic dense `operator*`, which both materialised an `n × n` dense intermediate *at the fine-grid size* and reached every element through `compressed2D::operator()(r, c)` — itself a binary search. The Galerkin triple product `A_coarse = R·A·P`, the one product a multigrid user most needs to stay sparse, was the one that did not. `operator*` on two `compressed2D` now returns `compressed2D`; verified before the change that no call site multiplied two sparse matrices, so nothing relied on the dense result. Single pass, no separate symbolic phase — that buys exact sizing and a reusable pattern only when the *same* structure is multiplied repeatedly, and multigrid setup builds each level once. Entries that cancel to exactly zero are kept, so a Galerkin hierarchy's pattern is stable across re-assembly (#402)
- The gathered indices are **sorted** before being written, because `compressed2D::operator()` uses `std::lower_bound` and ascending column indices are therefore a correctness invariant rather than a convention. Worth stating how invisible skipping it would be: measured with the sort removed, `nnz` is correct, row sums off the raw CSR arrays are correct to 4.4e-16, and a sparse matvec is correct *to rounding* — it sums `data[k]*x(indices[k])` over whatever order the row is in, and reordering preserves the set of products, so the sum is still right (not bit-identical, since floating-point addition is not associative, but wrong at eps rather than at all) — while element access is wrong by 3.2 absolute. The natural tests for a matrix product all pass on the corrupt result, so `test_spgemm.cpp` asserts the index structure directly instead of trusting a residual (#402)

#### Compile-failure test harness
- **`tests/unit/compile_fail/`** — sources that must *not* compile, built on demand by ctest (`EXCLUDE_FROM_ALL`) so ordinary builds are unaffected. Each declares an `// EXPECT-ERROR: <regex>` line and is matched with `PASS_REGULAR_EXPRESSION` rather than CMake's `WILL_FAIL`, which passes on *any* non-zero build exit and would go green on a typo in the test source. The distinction is not theoretical: removing the `cholesky` guard leaves the file still failing to compile via the old `operator<=` error, so `WILL_FAIL` would have been green while the regex catches the regression to the worse diagnostic (#358)

#### Platform Performance Engineering lab
- **`ppe/`** — a progression of GEMM implementations (naive → loop order → blocking/packing → register tiling → compile-time microtile) measured across `int8/16/32/64` and `fp16/32/64`, with hypotheses recorded before the experiments that test them. Documents the *vectorization cliff*: the compile-time-unrolled microtile is **5× slower** than a plain loop reorder for `fp32`, because full unrolling removes the loop structure the vectorizer needs and 32 scalar accumulators then spill — while being the *best* kernel for `int32`, whose SIMD headroom is small (#354)

### Fixed

#### Preconditioned Krylov solvers: three defects behind one blind spot
All three were invisible to the existing tests for the same structural reason: every preconditioned `bicg`/`qmr` case used `pc::identity`, the one preconditioner for which applying `M⁻¹` twice, or on the wrong side, or with the wrong adjoint, is indistinguishable from applying it once correctly. `tests/unit/itl/test_preconditioner_adjoint.cpp` now asserts the *defining* property — `⟨M⁻¹b, c⟩ == ⟨b, M⁻ᴴc⟩` — which is exact, cheap, and found two defects the reporting issue had not identified.
- **`bicg` computed `rho` from `z̃ᵀz` instead of `zᵀr̃`**, i.e. from two preconditioned vectors rather than one preconditioned and one raw. With a non-trivial preconditioner it converged to the wrong scaling or not at all; with `pc::diagonal` on a 144×144 SPD Laplacian it hit the 3000-iteration cap where `cg` took 33. Preconditioned BiCG reduces *exactly* to preconditioned CG when **both `A` and `M` are SPD** — the symmetry of the preconditioner is a separate requirement from that of the system, and is what makes the reduction hold — so the fix is asserted that way against `pc::diagonal`, which is symmetric whatever `A` is: same iteration count, not merely convergence (#392)
- **`qmr` applied the preconditioner twice, once on each side**, rather than the Freund–Nachtigal split `M = M₁·M₂` with `M₁ = M`, `M₂ = I`. The algorithm needs `w̃ᵀM⁻¹ṽ`; the old code produced `M⁻¹` on both the shadow and the primary vector. Fixed at the update sites, with `q` built from `z̃`. QMR minimizes a *quasi*-residual so it does not reduce exactly to CG; the test asserts it tracks within two iterations rather than pinning a coincidence of stopping criteria (#393)
- **`pc::ilu_0` and `pc::block_diagonal` had `adjoint_solve` stubs that delegated to `solve`**, which is correct only when `M` is self-adjoint. `M = L·U` is not, and a diagonal *block* of a non-symmetric `A` is not either, so `bicg`/`qmr` applied the wrong operator outright and did not converge at all. `ilu_0` now does `U⁻ᴴ` then `L⁻ᴴ` in scatter form over the existing row storage; `block_diagonal` routes each block through the new public `mtl::lu_adjoint_solve` (`operation/lu.hpp`), which applies `Uᴴ` forward, `Lᴴ` backward, and the inverse permutation as the same interchanges in reverse. `ic_0` and `ildl` were checked and are correct *by construction* — `L·Lᴴ` and `L·D·Lᵀ` are self-adjoint — so delegation there is right rather than lucky (#394)

#### Other
- **`itl/mg/multigrid.hpp` was not self-contained.** It used `mat::operators.hpp` without including it and compiled only because every existing consumer happened to include it first — `test_multigrid.cpp` supplied it at line 7 of a 16-line include list. A new translation unit including only `multigrid.hpp` failed. Added the include, plus `test_multigrid_self_contained.cpp`, whose include list is load-bearing and labelled as such so it is not "tidied" later (#401)
- **`fast_gemm`'s numeric test compared against a `long double` reference**, which is 80-bit on x86-64, 64-bit on Apple ARM64 and MSVC, and 128-bit on ARM64 Linux — so the *assertions inverted* by platform. Replaced with a portable double-double reference (Knuth two-sum + exact two-product via FMA, ~106 bits). The tolerance is now stated as **empirical** rather than derived: `4·k·eps` is not a tightening of a `k·eps` worst case, it is 4× wider, and the true worst-case relative error against the test's `(|ref|+1)` denominator is nearer `k^1.5·u` (#386)
- **`pc::ssor` applied the wrong operator**, because its sweeps started from `x = b` instead of `x = 0`. A stationary iteration and a preconditioner are the same splitting matrix `M` viewed two ways, and applying `M⁻¹` means running one sweep *from zero*; from any other start the result is `M⁻¹b + G·x₀` with `G = I − M⁻¹A` — fine for a solver, where the initial guess is arbitrary, wrong for a preconditioner. Run from zero the two sweeps are *exactly* the classical operator `M = ω/(2−ω)·(D/ω + L)·D⁻¹·(D/ω + U)` (Sheldon 1955), scalar factor included, so sweeps and triangular solves are the same operator rather than two competing formulations — now asserted against a dense LU of `M` at two ω. For Hermitian `A` that is `c·X·D⁻¹·Xᴴ`, self-adjoint by construction, which is why the symmetric variant exists at all; the adjoint identity violation goes from **1.1e-01 to 3.4e-16** and `adjoint_solve`'s delegation to `solve` becomes correct rather than a stub. On a symmetric 144×144 Laplacian every solver improves: cg 16 → **13** iterations, gmres 13 → **12**, bicg 16 → **13**, qmr 16 → **13**. SSOR of a non-Hermitian `A` remains non-self-adjoint (2.6e-01) — a property of the method, now asserted so it is not mistaken for a residual bug. The one configuration that gets *worse* is `cg` + `ssor` on a **non-symmetric** `A` (45 iterations → does not converge), which is outside CG's domain in the first place: its former convergence rested on the extra `G_B·G_F` term, not on the preconditioner (#398, #394)
- **`ldlt` returned a wrong answer for Hermitian complex input** under `info == 0`. Added `ldlt_h_factor` / `ldlt_h_solve` for `A = L·D·Lᴴ`, and guards in both directions: `LDLT_NOT_SYMMETRIC` when Hermitian input reaches the LDLᵀ form, `LDLT_NOT_HERMITIAN` when a non-real diagonal reaches the LDLᴴ form. Both tests are **scale-relative** (`n · eps · scale`, via LAPACK's `CABS1` to avoid an O(n²) sweep of `hypot`), because an exact test only catches matrices that are bit-exactly Hermitian — a one-ULP perturbation slipped past the first version and produced an answer wrong in the first significant digit. Shared thresholds live in `detail/structure_tol.hpp` (#352, #356)
- **`compressed2D` accepted `tag::col_major` and ignored it.** The container is CSR unconditionally, so a `col_major` instance was byte-for-byte a CSR matrix and genuine CSC input came back as its **transpose** while the constructor reported success. Now rejected at compile time; `ell_matrix` carried the same inert-orientation hole and is rejected too. `coordinate2D` is deliberately untouched — it stores explicit `(row, col, value)` triplets, so orientation cannot change a result (#355, #358)
- **`householder` broke its own real-β guarantee** for a complex vector with a vanishing tail and a complex leading entry, returning `tau = 0` and leaving a complex `R`/`L` diagonal — silent, since `Q` stayed unitary and `Q·R` still reproduced `A`. The identity shortcut is now taken only when it is exact (#361)

### Performance
- **Multi-core GEMM +27% at N=1024 and +10% at N=2048 on 8 P-cores**, recovering the scaling regression #382 introduced (#408). The cause was not cache pressure from the larger register tile, as first supposed, but that `mc` was rounded down to a multiple of `mr` — coupling a **cache** quantity to the **register tile**. The L2 budget yields exactly 64, which survives `mr=4` but drops to 60 under #382's `mr=6`; that moved the ic-block count at m=1024 from 16 (exactly 2.00 blocks per thread on 8 threads) to 18 (2.25), and since the threaded nest hands ic-blocks out round-robin, the most-loaded thread went from 128 rows to 180 — a **1.41× critical path** that turned a +21.5% single-thread win into a −7.4% eight-thread regression. `mc` now derives from the cache alone, and `detail::balanced_mc` chooses the block size against `m` and the thread count at runtime, where both are known; the serial path still rounds to whole `mr`-panels, since with nothing to balance that is strictly better. Measured interleaved against the same session's baseline, three reps, ranges non-overlapping: parallel efficiency 62.7% → **81.8%** at N=1024 and 77.5% → **85.8%** at N=2048, with T=1 unchanged (−2.5%/−0.4%, overlapping ranges). The multiple-of-`mr` constraint was never a correctness requirement — `pack_A` already handles a ragged final panel, since `m` is not generally a multiple of `mr`
- **Blocked GEMM parallel efficiency 79% → 91%** on 8 physical cores. The shared B panel was packed by each jc-team's leader while the rest of the team waited on the barrier — a serial region proportional to `kc·nc` per `pc` step (at N=2048 with a team of 8, one thread packed ~67 MB while seven idled). The team now splits the NR-column panels; packing is pure data movement into disjoint offsets, so the packed bytes and the result are unchanged (#348)

### Changed
- **i7-12700K GEMM scaling re-measured a second time after #410** (2026-08-05). Multi-core throughput is now the highest recorded on this machine — 470.9 GFLOP/s at N = 2048 on 8 P-cores against 429.4 before #410 and 401.8 before #382 — and the −7.4% regression at N = 1024 is gone (+22.0%). **The "native-fast is the worst scaler" finding is softened, not withdrawn**: efficiency is 85.5%, up from 79.2% but still short of the pre-#382 era's 90.5% and last of the four backends. Part of that is arithmetic — efficiency divides by a `T = 1` baseline #382 raised 22% — but not all: at 2 and 4 threads native-fast reaches 1.92×/3.72× where every vendor is at 1.97–1.99×/3.91–3.93×, so something remains in the parallel path and is not yet tracked by an issue. The page also retracts the *cause* it previously offered for the regression (cache pressure from the larger register tile, flagged there as untested) in favour of the coupling #410 actually found. The single-threaded BLAS sweep was deliberately not re-run — `balanced_mc` only engages when `ic_nt > 1` — which gives a control: native-fast's `T = 1` figure moved 67.81 → 68.82, inside the ~4% session band
- **i7-12700K benchmark data re-measured after #382** (2026-08-05). All five backends were re-run in one session rather than only `native-fast`, because the headline claim is a *ratio* to OpenBLAS and a ratio is only defensible when both sides come from the same session — and because the three untouched backends holding still (`native` ±0.3, `openblas` ±0.2, `blis` ±0.6 GFLOP/s) is what makes the `native-fast` move attributable rather than machine drift. GEMM at N = 1025: **59.44 → 69.81 GFLOP/s (+17.4%)**, and the epic #82 gate moves from 82.3% to **97.4%** of OpenBLAS (range 95.5–98.8%, previously 76.3–86.5%) — the single-core kernel is now at parity, not "inside the 10–20% target". The LAPACK sweep and sparse scoreboards were deliberately *not* re-run: `blocking.hpp` is gated behind `MTL5_NATIVE_FAST_GEMM`, so #382 cannot reach them
- **Three findings on the benchmark page are retracted in place rather than silently overwritten**, per its provenance discipline: (1) *"native-fast now scales better than OpenBLAS and MKL"* — it is now the **worst** of the four at 6.33× / 79.2% efficiency against BLIS 7.37×, MKL 7.21×, OpenBLAS 7.11%, because #382's single-thread gain decays with thread count and turns **negative at N = 1024 / 8 threads (−7.4%)**, filed as #408; (2) *"threading is no longer what separates native-fast from the tuned libraries"* — relative throughput is no longer flat, 91.5% of OpenBLAS at T=1 against 81.5% at T=8, so the differentiator moved to the parallel path; (3) *"MKL is remarkably weak at small N"* — 17.5 GFLOP/s at N = 65 did not reproduce, measuring 60.8–71.4 across four independent runs with the MKL version unchanged since 2026-07-07 and large-N identical. The obvious explanation for (3) — a cold P-core at its 800 MHz idle clock — was **tested and refuted** (60.8 cold vs 61.0 warm), so the cause is recorded as undetermined rather than replaced with an untested story. `axpy` also moved +37% with no commit in the window that touches it, likewise marked undetermined

- **`pc::ssor` is now the adapter over `smoother::symmetric_sor` it was already documented to be** (#405). It had been an independent reimplementation of the same two sweeps — its own loops and diagonal cache, duplicated across a generic and a `compressed2D` specialization — while `docs/design/smoothers-architecture.md` described it as a wrapper. Since #398 established that one symmetric-SOR application from a zeroed vector *is* `M⁻¹b`, the preconditioner collapses to three lines over the smoother: **−129 lines**, and the matrix-type specialization comes from `smoother::sor` so the O(nnz) sparse path is inherited rather than restated. Two consequences beyond the line count: `pc::ssor` gains the `Accumulator` template parameter (defaulted to `void`, so a widening rather than a break) — mixed-precision *preconditioning* was previously impossible while mixed-precision *smoothing* worked, with nothing in the API saying so; and the class of bug fixed in #398 becomes unrepresentable, since the duplicate was where it lived. The smoothers' sweeps are now `const` (they only ever mutated the caller's `x`), which is what lets the preconditioner hold one as a member and still expose a `const solve()` without `mutable`. Operator and iteration counts are unchanged — the adjoint violation moves 3.432e-16 → 3.545e-16, a last-ulp shift from the smoother's reciprocal-multiply against the old divide
- `docs/sparse-direct-solvers-design.md` no longer advertises a "zero-cost CSC view over `compressed2D` with col-major parameters" — never implemented; `sparse/util/csc.hpp` uses a standalone owning `csc_matrix`. `docs/architecture/aggregate-types.md` no longer claims "Full support (CSR, CSC, COO, ELLPACK)"; CSC exists only as a conversion utility (#358)

## [5.8.0] - 2026-08-02

### Added
- **`mtl::math::accumulator_round_type<Acc, Mag>`** (`math/accumulator_traits.hpp`) — names the arithmetic type an accumulator should be rounded out to before a scalar post-processing step such as `sqrt`: the accumulator itself for a plain arithmetic `Acc`, `T` for `fma_accumulator<T>`, and the magnitude type for a custom/quire accumulator. Lets the sum-of-squares norms accept all three configurations of the accumulator model without narrowing the sum before the root, and requires nothing new of external specializations (#324)

#### Dense mixed-precision iterative refinement (BLAS extraction from Universal)
- **`mtl::lu_iterative_refine<Working>(A, b, x, opt)`** (`operation/lu_iterative_refine.hpp`) — the dense counterpart of `sparse::iterative_refine`: factor A once in a low `Working` precision via `lu_factor`/`lu_solve`, then correct with a residual formed in the (deduced, higher) `Residual` precision. Universal-free and generic over the arithmetic type. Shares the sibling's `refine_options`/`refine_result` shape: best-iterate return, patience for a noisy low-precision residual, `rel_tol` convergence, and an opt-in `scaled` (scale-and-round) variant that carries the correction magnitude in `Residual` precision so narrow-exponent `Working` factors don't underflow.
- **`mtl::normwise_backward_error(A, x, b)`** (`operation/backward_error.hpp`) — the normwise backward error `||b - A x||_inf / (||A||_inf ||x||_inf + ||b||_inf)` (Higham, "Accuracy and Stability of Numerical Algorithms", Thm 7.1), the natural quality/termination metric for refinement.
- Ported (Universal-free) from Universal's `blas/ext/solvers/luir.hpp` (`SolveIRLU`) + `blas/utes/nbe.hpp` as the first library piece of the Universal->MTL5 linear-algebra extraction; the posit/precision *experiments* driving it live in mp-ir (Universal epic #1204, phase #1207).

#### Range and test-matrix generators (BLAS extraction from Universal)
- **`mtl::generators::{arange, linspace, logspace, geomspace}`** (`generators/ranges.hpp`) — NumPy-style spacing vectors returning `vec::dense_vector<T>`, generic over the scalar type (Universal-free). `geomspace` computes a true geometric progression between its endpoints, fixing the historical Universal implementation that aliased `logspace` and treated the endpoints as exponents (`geomspace(1, 1000, 4) == {1, 10, 100, 1000}`).
- **`mtl::generators::magic`** (`generators/magic.hpp`) — magic square of order N (odd via the Siamese method, doubly-even via the complement method); singly-even orders throw `std::invalid_argument` pending support.
- Migrated from Universal's `sw::blas` as the first step of extracting the linear-algebra layer into MTL5 (Universal epic #1204, phase #1206).

#### Matrix/vector/tensor property predicate module (#244)
A cohesive set of runtime property and predicate queries as free functions in `namespace mtl`, built on the existing primitives (cholesky/lu/svd/eigenvalue/norms) with no new dependencies. Consistent tolerance policy: structural checks are exact-by-default and NaN-safe (`!(dev <= tol)`), while norm/factorization/spectral-backed checks use relative or scale-aware tolerances; verified on both the in-house and LAPACK paths.
- **Structural + vector predicates** (`operation/matrix_properties.hpp`, `operation/vector_properties.hpp`) — `is_square`, `is_empty`, `is_symmetric`, `is_hermitian`, `is_upper/lower/is_triangular`, `is_diagonal`, `is_banded`, `is_diagonally_dominant`; `is_zero`, `is_finite`/`has_nan`/`has_inf`, `is_normalized`/`is_unit`, `is_orthogonal_to`. O(n)/O(nnz), no factorization (#245)
- **Factorization-backed predicates** (`operation/factorization_properties.hpp`) — `is_spd`/`is_positive_definite` (symmetric + Cholesky), `is_singular`/`is_nonsingular`/`is_invertible` and `determinant` (LU), each on a copy so the caller's matrix is unchanged (#246)
- **Spectral / condition / rank** (`operation/spectral_properties.hpp`) — `spectral_radius`, `condition_number`, `rcond`, `numerical_rank`, `nullity`, wrapping the dense SVD and eigensolver (#247)
- **Rank-2 tensor predicates** (`tensor/properties.hpp`) — `is_symmetric`, `is_antisymmetric` (#248)
- **Orthogonality + inertia** — `is_orthogonal`/`is_unitary` (`AᴴA == I`) and `is_normal` (`AAᴴ == AᴴA`), plus `inertia` (the congruence-invariant `(positive, negative, zero)` eigenvalue-sign triple, Sylvester's law) and `is_indefinite`; inertia is backed by the symmetric eigensolver so it is robust for singular/semidefinite inputs (#249)

#### On-node threading (#221)
- **`mtl::detail::thread_pool`** — a persistent worker pool (no OpenMP/TBB, just the C++ standard concurrency runtime) with `run`, `parallel_for` (bit-identical contiguous chunking), and `parallel_reduce` (chunked, deterministic-per-thread-count). Threading is **off by default**; `MTL5_NUM_THREADS` (read once, clamped to hardware concurrency) sizes the pool, and `=1`/unset creates no workers and runs the original serial paths (#239)
- **Threaded kernels** on the pool — blocked GEMM (#239), row-/col-major GEMV and `axpy`/`scal` (#240), `dot`/`nrm2` and column-major GEMV (#241), and sparse SpMV `compressed2D * vector` (#242). The iterative and eigensolvers inherit the SpMV/L1 threading with no solver-code changes. Every kernel except the reductions is bit-identical across thread counts
- **Documentation** — an on-node threading reference (`docs/algorithms/on-node-threading.md`) and a performance-engineering case study on multi-core scaling (`docs/design/multicore-scaling-investigation.md`), including the SMT-affinity measurement pitfall and the corrected 6.3–6.9× GEMM scaling on 8 physical cores (#243)

#### On-node threading — factorizations, triangular solves, multi-loop GEMM, element-wise (#297)
Extends the #221 pool from the BLAS kernels to **every substantial dense and sparse kernel**, each **bit-identical across thread counts** (the parallel result equals the serial one exactly, `==`, not to a tolerance) and serial-by-default. Rolled out in ten batches; validated per batch against the serial path and under ThreadSanitizer.
- **Dense factorizations** — parallel trailing/column updates in LU and Cholesky (#298); parallel Householder reflector application (apply-left over columns, apply-right over rows) in QR (#300)
- **Sparse triangular solves via level scheduling** — a reusable, **value-agnostic** schedule (`sparse/factorization/level_schedule.hpp`) that stores *positions* into the factor's arrays (not values), so it survives a same-pattern in-place refactorization and reproduces the serial accumulation order exactly. Applied to sparse Cholesky forward + transpose (#301, #302), sparse LU lower/upper (#304), sparse LDLᵀ unit-lower + transpose (#305), and the supernodal LDLᵀ (#306) and supernodal LU (#309) solves
- **BLIS multi-loop GEMM** — the blocked GEMM's ic-only parallelism generalized to a 2D `jc_nt × ic_nt` thread grid: each jc-team's leader packs the shared B panel once and the team splits the ic-blocks, synchronized by a per-team barrier. Scales tall, wide, and square shapes; every C macro-block gets the same FMAs in the same order regardless of grid shape. The per-team barrier keeps a throwing worker in the barrier protocol so a team can never hang, rethrowing after the region joins (#311)
- **Element-wise expression sweeps** — the dense vector/matrix expression-template assignments (`y = a + b`, `C += A + B`, construct-from-expression, `+=`/`-=`) route through a `detail::parallel_ewise` helper; each output element is independent, so contiguous chunking is bit-identical (#312)
- **Encapsulation** — the numeric factor types privatize `L`/`U`/`D` and their coupled solve schedules behind a validating, strongly-exception-safe `set_factor(...)` with read-only accessors, so the schedule can never drift from the factor pattern; `solve()` rejects a missing factor with `std::logic_error` (#305–#309, #307/#308)
- **CI** — `threaded` (GCC+Clang, `MTL5_NUM_THREADS=4`) and `ThreadSanitizer` lanes on push and PRs, plus the design field guide `docs/design/parallelization-patterns-and-pitfalls.md` (#299/#303, #301)

#### Iterative solvers
- **`cg` accumulator policy** — the conjugate-gradient solver routes its two `dot` calls and the `mult` through an optional `accumulator_traits` accumulator (#158); default (`void`) behavior is unchanged, while `posit32`+quire shows a consistent accuracy gain over naive `posit32` (#238)

#### Mixed-precision tensor operations (epic #157)
- **`mtl::math::accumulator_traits<Acc, Value>`** — a shared, cross-cutting accumulator policy with a generalized `value<Result>` round-out, expressing the three independent precisions of a mixed-precision op: element (storage), accumulator (compute), result (serialize). The accumulate→output conversion is fused into the final store (#158)
- **Accumulator/result policy on the dense operations**: `dot`/`dot_real` (#159), `gemm`/`mult` with the result type inferred from `C` (#161), `gemv` (#160), and the sum-of-squares norms `two_norm`/`frobenius_norm` (#162). E.g. `mult<float>(A_bf16, B_bf16, C_bf16)` accumulates in fp32 and writes bf16 once. Default `Accumulator = void` is byte-identical to prior behavior
- **Dispatch guarantee** `interface::accumulator_allows_blas_v` — any non-default accumulator forces the native kernel even for float/double (external BLAS cannot honor a custom accumulator); proven via a counting accumulator (#163)
- **`mtl::convert`** — standalone element-wise tensor re-quantization for non-fused re-typing (distinct from the fused accumulate→store epilogue) (#164)
- **SIMD widening dot** — `batch::load_widen` (Highway `Rebind`+`PromoteTo`) + `simd::reduce_dot_widen` for float→double; `dot` routes its mixed path to it (~2.6× over scalar) (#165)
- **SIMD widening GEMM** — the blocked GEMM generalized to `<TC accumulator, TAB operand>` (default `TAB = TC` ⇒ same-type path byte-identical): the micro-kernel widens narrow operands on load (`batch<TC>::load_widen<TAB>`) into `TC` accumulator registers. `mult<double>(A_float, B_float, C_double)` routes to it; **10–16× over the scalar generic kernel** (Highway), matching the wide-accumulator reference to rounding (#176)

#### Sparse direct solvers
- **`sparse_lu_refactor` + `native_klu_refactor`** — analyze/factor/refactor: refactorize a same-pattern matrix by reusing the symbolic structure + pivot sequence (no BTF/ordering/reach/pivot-search), ~2.2× faster than a full factor; the SPICE-transient path (#153, #154)
- **`mtl::sparse::iterative_refine`** — generic, Universal-free iterative refinement through any factorization, with a templated residual precision, an optional scaled variant (rescues narrow-exponent low-precision factors), patience-based termination, and best-iterate return (#119, #167)

#### Native supernodal LU (SuperLU epic #186)
- **`mtl::sparse::analysis::analyze_unsymmetric`** — column elimination tree (etree of AᵀA without forming AᵀA), column counts, and the unsymmetric supernode partition + LU fill bound, in the postorder that makes supernode columns contiguous (#181)
- **`supernodal_lu_numeric`** — native left-looking Gilbert–Peierls LU that groups columns into **supernodes** and applies each as a dense block update, with **threshold partial pivoting**, Eisenstat–Liu symmetric pruning, and dynamic supernode formation. Generic over the **`accumulator_traits` accumulator**, so a low-precision factor can accumulate in higher precision — the mixed-precision capability the fixed-precision SuiteSparse library cannot offer. Matches scalar `sparse_lu` to machine precision (#182)
- **`supernodal_lu_refactor`** — numeric-only recompute that reuses a prior factorization's order + pivot sequence + L/U pattern; **1.9–3.2× faster** than a full factor (the transient-SPICE / mp-spice path) (#184)
- **Row equilibration** — opt-in `scale=true` factors `R·A` (`r=1/max|row|`) for pivot stability in low/mixed precision; RHS row-scaled in `solve()`, `x` unchanged (#185)
- **`bench_superlu`** — native-vs-SuiteSparse-SuperLU scoreboard on an unsymmetric suite (#180)
- Mixed-precision iterative refinement integrates end-to-end via `iterative_refine` (low-precision supernodal factor + high-precision residual)
- **Note:** FP64 single-factor speed parity with SuiteSparse SuperLU is **out of scope / not planned** (#183). Profiling showed the panel GEMM is only ~14% of factor time (the bottleneck is scalar/serial work), so parity would require a full SuperLU-style reimplementation; MTL5's differentiator is mixed precision, which is delivered

#### Documentation
- **"Measuring Solver Accuracy"** algorithm page — residuals, norms, absolute vs relative error, and backward-vs-forward error / conditioning (#152)
- **"Mixed-Precision Kernels: Why, What, and How"** algorithm page — an introduction to mixed-precision algorithm design: store-narrow/accumulate-wide, the Element → Accumulate → Result model, and the SIMD widening GEMM as a worked optimization example (#200)

#### Benchmark suite
- **Size-N sweep** (`--sweep START:STOP:STEP` and `:xFACTOR`) plus BLAS-level suite groups `l1`/`l2`/`l3`/`blas`; default sizes now bracket powers of two with odd/1.5x neighbours to expose padding overhead (#77)
- **GFLOP/s-vs-N plotting** (`benchmarks/plot_results.py`, matplotlib) and committed example data + rendered plots under `benchmarks/data/` with provenance (#78, #79, #80)
- **One-executable-per-backend methodology** — `bench_all` calls only the public `mtl::` API; the build flags choose the backend (native / OpenBLAS / MKL); `run_sweeps.sh` builds all variants, pins to a P-core, and emits one CSV per backend (#81)
- **BLIS backend + expanded BLAS routine coverage** — `run_sweeps.sh`/`run_scaling.sh` gain a `blis` variant (CMake `BLA_VENDOR=FLAME`, auto-skipped if absent); the harness now benchmarks all core BLAS routines MTL5 implements (adds `axpy`/`scal` at L1, and L2/L3 as they land); `analyze_gate.py --reference` baselines against OpenBLAS, BLIS, or MKL (#227, #228)

#### Documentation & API
- **Capability assessment & expansion analysis** — `docs/design/capability-assessment-and-expansion.md`: a source-grounded assessment across functionality, performance (single/multi-thread), distributed-memory and hardware-accelerator readiness, with a maturity scorecard and a prioritized expansion roadmap (seeded the roadmap epic #220 and issues #221–#227) (#219)
- **Doxygen C++ API reference** generated into the docs site (`docs-site/Doxyfile`, `npm run api`, sidebar link, CI step) (#73)
- Public `eigenvalue_symmetric_generic()` — the generic (LAPACK-free) symmetric eigensolver, extracted so it can be called regardless of `MTL5_HAS_LAPACK` (#78)

#### Tooling / CI
- `.github/dependabot.yml` for the `github-actions` ecosystem (#64)

#### Eigenvalue/eigenvector solvers (epic #202)
- **`mtl::eigen`** — general (non-symmetric) eigenvalues **and right eigenvectors**, returned as a structured-bindable `{ eigenvalues, eigenvectors }` (complex), mirroring `eigen_symmetric`. In the in-house path, eigenvalues come from the general QR path and each eigenvector is recovered by **inverse iteration** on `A - lambda_k*I` (partial-pivot complex LU with a pivot floor); cluster-aware Gram-Schmidt deflation yields an **independent basis for repeated eigenvalues**. When LAPACK is available and the type qualifies, `eigen` instead dispatches to `geev` (which returns the eigenvectors directly — see #204). Eigenvectors are unit-norm with a canonical phase (#203)
- **LAPACK `geev` dispatch** for the general eigenproblem — `eigenvalue`/`eigen` route to `sgeev_`/`dgeev_` when `MTL5_HAS_LAPACK` is defined and the matrix is a column-major `dense2D<float/double>` (mirrors the symmetric `syev` dispatch); custom number types and other orientations use the in-house path (#204)
- **Matrix-free iterative eigensolvers** in `mtl::itl` (`include/mtl/itl/eigen/`), operating through the `LinearOperator` concept (`A * x`) so they apply to `dense2D`, `compressed2D`, and user matrix-free operators: `power_iteration` (dominant pair), `lanczos` (symmetric, k extremal Ritz pairs via a tridiagonal projection), `arnoldi` (general, k Ritz pairs via a Hessenberg projection). Each solves the small projected problem with the dense eigensolvers; an `eigen_which` selector picks the wanted end of the spectrum (#205)
- **Sparse eigensolver with shift-invert** in `mtl::sparse` — `sparse_eigs` (largest-magnitude, Arnoldi directly on the sparse operator), `sparse_eigs_shift_invert` (k eigenpairs nearest `sigma` via `(A - sigma*I)^{-1}` applied inside Arnoldi, mapping `lambda = sigma + 1/theta`), and the reusable `shift_invert_operator` (factor once with sparse LU, apply many; tiny pivots perturbed so a shift on an eigenvalue stays solvable) (#206)
- **Eigenvalue/eigenvector solver guide** — `docs/algorithms/eigenvalues.md`: a decision guide plus a runnable snippet for every public eigen API across dense/iterative/sparse, the LAPACK dispatch conditions, and the custom-number-type story (#203, #207)

#### Core BLAS Level-2 / Level-3 operators (#229)
- **Level 2**: `ger` (rank-1 update), `symv` (symmetric matrix-vector), `trmv` (triangular matrix-vector), `trsv` (triangular solve) (#230)
- **Level 3 triangular**: `trmm` (`B = alpha*A*B`), `trsm` (solve `A*X = alpha*B`) — left side, no transpose (#231)
- **Level 3 symmetric**: `symm` (`C = alpha*A*B + beta*C`, A symmetric), `syrk` (`C = alpha*A*Aᵀ + beta*C`), `syr2k` (`C = alpha*(A*Bᵀ + B*Aᵀ) + beta*C`); `syrk`/`syr2k` produce the full symmetric result (both triangles) (#232)
- Each is a generic templated function (any Matrix/Vector type and orientation, and custom number types) with optional external-BLAS dispatch for **column-major dense float/double**, mirroring the existing `gemv`/`gemm` gating. New `s/d` bindings added to `interface/blas.hpp` (`ger`, `symv`, `trmv`, `trmm`, `trsm`, `symm`, `syrk`, `syr2k`). BLAS leading dimensions are clamped to `max(1,m)` for empty inputs
- With this, MTL5 covers the core BLAS surface: **L1** dot/nrm2/axpy/scal, **L2** gemv/ger/symv/trmv/trsv, **L3** gemm/trmm/trsm/symm/syrk/syr2k

#### Benchmark results site, and CI coverage for code no runner compiled
- **Benchmark results site** (`docs/benchmarks/`) — a systems landing page indexing the machines (topology, vendor library versions, pinning policy and why it is mandatory on a hybrid P/E-core CPU) linking to a full per-system result page with figures and written assessments for the dense BLAS/LAPACK sweeps, the #82 gate, #108 GEMM scaling, the #297 kernel families and the sparse scoreboards. Adding a machine costs one page and one table row. The harness README is published alongside it at `/mtl5/benchmarks/` (#320)
- **CI: benchmark targets are now compiled on every push and PR** in two configurations — native, and with BLAS/LAPACK + KLU + SuperLU so the `#ifdef MTL5_HAS_KLU` / `MTL5_HAS_SUPERLU` comparison paths are exercised. `MTL5_BUILD_BENCHMARKS` defaults `OFF` and no workflow enabled it, so `benchmarks/*.cpp` was compiled by no runner; that is how the `lu_numeric` breakage below survived. Build-only: timed runs need pinned cores and a quiet machine, which shared runners cannot provide (#329)
- **CI: a Highway SIMD lane** (`-DMTL5_WITH_HIGHWAY=ON -DMTL5_NATIVE_FAST_GEMM=ON`, GCC + Clang) that builds *and runs* the suite. No workflow set `MTL5_WITH_HIGHWAY`, so every lane built the `size == 1` scalar fallback in `simd/batch.hpp` and the Highway specialization — the SIMD register type under the blocked GEMM — was compiled nowhere, while that flag is what the `native-fast` variant and every published benchmark number use. The fetched Highway build is cached on the pinned tag. Two guards against the lane passing while covering nothing: the workflow asserts a `libhwy` artifact was built, and `simd/test_batch.cpp` static-asserts `batch::size > 1` under `MTL5_HAS_HIGHWAY` on x86-64 (the previous assertion was `>= 1`, which passes in both configurations) (#330)

### Changed
- **The epic #82 acceptance gate now asserts the MEDIAN of the per-size ratios**, with a new `--floor` (default 0.70) that no individual size may fall below. It previously failed if *any* size fell under the threshold — gating on the minimum, the noisiest statistic available. Two runs of the identical protocol on the same idle machine failed at disjoint sets of sizes; the median is reproducible to 0.2 points where per-size values swing up to 6. Raising the iteration count does not help: within-run stddev is already 0.3–2.2%, so the variance is *between* runs, not within them (#327)
- **`run_scaling_297.sh` defaults to `SPARSE_SIZES=100,160`** (was `200,320`, which did not complete — a `T=1` run was killed after 3 h 28 min without finishing its first size). Sparse cost is dominated by the untimed factorization and grows steeply with the grid side: 11 s at 100, 3 m 38 s at 160, 8 m 46 s at 200, *per thread count*. The cost table is recorded next to the default so it is raised deliberately (#321)
- **CI runs when a draft PR is promoted to ready.** `pull_request` declared no `types`, so the default `[opened, synchronize, reopened]` applied and `ready_for_review` fired nothing. Since the Tier 2 `regression` job gates on `draft == false`, a PR opened as a draft only ever had runs in which it skipped — silently, because `gh pr checks` reports green when a job skips rather than fails (#333)
- **`cmake --preset release` builds something.** It set tests and examples `OFF` with benchmarks defaulting `OFF`, leaving a configured tree with zero buildable targets, since the only target is an `INTERFACE` header-only library (#319)
- **`mtl::svd` now uses one-sided Jacobi instead of an alternating-QR iteration, and its default `tol` is machine epsilon rather than `1e-10`.** Results change for existing callers: they are correct where they previously were not, and accurate to ~1e-15 against LAPACK rather than ~1e-10 at best. The old default would have capped accuracy several orders short of what the method achieves; pass `1e-10` explicitly for the previous looser behaviour. Singular values are non-negative and returned in descending order, and `U` is completed to a genuine orthogonal basis for rank-deficient or `m > n` input (#337)
- **`mtl::ldlt_bk_factor`'s stored factor now matches LAPACK `dsytrf` entry for entry.** Code reading the raw factor from a build before this release will see different values in the L columns whenever a pivot interchange occurred; `ipiv` is unchanged and was always LAPACK-compatible (#335)
- **`mtl::dot` / `dot_real` now dispatch to BLAS `?dot`** when types qualify (consistency with `two_norm`); both `dot` and `two_norm` BLAS paths guard the `int` length cast against overflow (#81)
- **Benchmarks rewritten** to the single-path public-API model; deleted the `Native/Blas/Lapack` policy-tag harness (#81)
- **CI hardening**: all GitHub Actions pinned to commit SHAs with `persist-credentials: false` (#64); sccache gated to trusted runs to prevent GHA cache poisoning (#74); Dependabot action bumps (#66–#71)
- Benchmark README: corrected CMake option names (`MTL5_WITH_BLAS/LAPACK`) and added Intel MKL (`BLA_VENDOR=Intel10_64lp`) instructions (#75)
- `.gitignore`: ignore Claude Code per-user/runtime files (#76)
- **CI now exercises the LAPACK dispatch paths** — a `lapack` job (Linux GCC + Clang, `-DMTL5_WITH_LAPACK=ON`) builds and runs the external-library `geev`/`syev` paths, which the default LAPACK-free matrix never compiled (#212)

### Fixed
- **`bench_klu` / `bench_superlu` did not compile** — they referenced `blk.L` / `blk.U` on `lu_numeric`, whose members are private (`L_` / `U_`). Nothing caught it because no CI job built the benchmark targets; they had not been compiled since `lu_numeric` was encapsulated. Now use the public `factorL()` / `factorU()` accessors (#319)
- **`bench_sparse`'s 3-D Laplacian grid is clamped.** `g3 = cbrt(g^2)` sized it so its DOF count matched the 2-D case, but `max(8, ...)` bounds `g3` only from *below* despite the comment claiming otherwise. Equal DOF is not equal cost — a 3-D Laplacian has far worse fill growth under Cholesky — so raising the 2-D size implicitly selected an intractable 3-D problem. Clamped to 32; grid side 200 went from *killed after 3 h 28 min* to 8 m 46 s (#322)
- **`mtl::svd` returned all-NaN singular values for ~30% of ordinary symmetric matrices**, and values wrong by up to several hundred percent for many of the rest; `condition_number`, `rcond`, `numerical_rank` and `nullity` all inherited it through `detail::singular_values`. Two independent defects. (a) `householder` formed `sum(x(i)^2)` unscaled and guarded only *exact* zero, so a tiny sigma reached `beta = 2*v0*v0/(sigma + v0*v0)` with both terms flushed to zero (0/0), while `v(i) /= v0` overflowed; `apply_householder_left/right` then evaluated `beta * v(i) * w` as `0 * inf`. Since `qr_factor` stores `v` below the diagonal, the poison spread into the factor. (b) The alternating-QR iteration converged to ~1e-9 and then **corrupted its own answer** — 136% wrong by iteration 1000 on a 10×10 SPD case — while its convergence test (off-diagonal mass / diagonal mass) kept shrinking and so read as converged; `max_iter = 100*max(m,n)` meant the corrupted value was the one returned. Replaced with **one-sided Jacobi**. Verified against LAPACK `dgesvd` over 1800 random matrices: 0 NaN, worst relative deviation 3.0e-15 (#337)
- **`mtl::itl::pc::ilu_0::solve` counted the diagonal in its back-substitution off-diagonal sum**, computing `x(i) = (y(i) - sum_{j>=i} U(i,j)*x(j)) / U(i,i)` — subtracting `U(i,i)*x(i)` and then dividing the difference by that same `U(i,i)`. Wrong for every input: on a diagonal matrix, where ILU(0) is exact, it returned `(b - d*b)/d` instead of `b/d`. The diagonal is now stored only in `u_diag_`, making `u_rows` strictly upper by construction so no consumer can forget to skip it. On a tridiagonal system where the factorization is exact, preconditioned BiCGSTAB now converges in 1 iteration instead of 11 (#323)
- **`mtl::ldlt_bk_factor` produced a wrong solution whenever a pivot interchange occurred**, under `info == 0` — normwise backward error ~1e-1 instead of ~1e-16, in 4560 of 5700 random symmetric matrices. `symmetric_swap` permuted the L columns written by *earlier* steps, putting the stored factor in the "single global P" convention while `ldlt_bk_solve` replays the interchanges one step at a time (as LAPACK's `dsytrs` does); the two agree only when nothing is interchanged, which is why the n=2 and n=3 tests passed. The swap is now restricted to columns `>= k`. The pivot *search* was always correct — `ipiv` matched `dsytrf` before and after — and the stored factor now matches `dsytrf` entry for entry (#335)
- **`mtl::two_norm<Acc>` / `frobenius_norm<Acc>` did not compile for either non-trivial accumulator configuration.** They rounded the accumulator out to the *accumulator type* and took its square root — a no-op for a plain arithmetic accumulator, which is why `two_norm<double>` worked and hid it, but an `fma_accumulator<T>` or a quire for configurations 2 and 3, neither of which has a `sqrt`. Now rounds out to the accumulator's own arithmetic precision via the new `accumulator_round_type` (#324)
- **`mtl::eigenvalue` single-shift QR stalled on strongly non-normal matrices** whose complex eigenvalues need a double-shift (Francis) step — it fell through to reading the diagonal and **silently returned wrong eigenvalues** (e.g. the Forsythe companion matrix returned all shift value, which the old trace-only test accepted). Replaced with the **Francis implicit double-shift QR** (EISPACK `hqr`): real Schur form via 1×1/2×2 block deflation, exceptional shifts to break stagnation, and a `std::runtime_error` on non-convergence instead of a wrong result. Discovered while implementing the eigenvector generator (#203); tightened the Forsythe test to compare the full spectrum (#209)
- AMD/COLAMD minimum-degree garbage-collection compaction mis-restored each element's first entry, corrupting the quotient-graph pointers once fill exhausted the elbow room (e.g. the AᵀA pattern of a 2-D 5-point grid at n ≥ 64); it now follows the CSparse compaction order. Surfaced while validating the supernodal-LU column ordering; regression test added (#189, #191)
- `antisymmetric_tensor::set` wrote out of bounds for diagonal indices (`i == j`) under `NDEBUG`, where the guarding `assert` is compiled out; now a safe no-op (#63)
- Benchmark `native` eigenvalue backend was silently dispatching to LAPACK; it now uses the generic C++ solver so `native` vs `lapack` is a genuine comparison (#78)

### Planned
- **Epic #82 — native dense BLAS performance** (sub-issues #83–#93, milestone v0.6): bring the native GEMM/GEMV/L1 kernels to within 10–20% of OpenBLAS/MKL via a SIMD abstraction layer, register-blocked micro-kernel, GotoBLAS/BLIS-style cache blocking + packing, and multithreading

## [5.2.0] — 2026-03-16

### Added

#### Sparse Direct Solver Infrastructure (Phases 1-6)
- **Phase 1: Infrastructure** — CSC format (`csc_matrix`), permutation utilities, sparse accumulator, elimination tree (O(nnz) via path compression), postorder traversal, sparse/dense triangular solves (Gilbert-Peierls reach + solve), Reverse Cuthill-McKee ordering, `FillReducingOrdering` and `SparseDirectSolver` concepts
- **Phase 2: Sparse Cholesky** (`sparse_cholesky.hpp`) — Up-looking LL^T factorization for SPD matrices with symbolic/numeric phase separation, pluggable fill-reducing orderings, automatic permutation handling in solve
- **Phase 3: Sparse LU** (`sparse_lu.hpp`) — Left-looking PA=LU factorization with threshold partial pivoting, `requires OrderedField<Value>` concept constraint, sparse workspace tracking for efficient column processing
- **Phase 4: Sparse QR** (`sparse_qr.hpp`) — Householder QR for square and overdetermined systems, least-squares solve (min ||Ax-b||), compact V+beta storage, handles rectangular matrices (m >= n)
- **Phase 5: AMD/COLAMD orderings** — Approximate Minimum Degree for symmetric fill reduction (Cholesky), Column AMD for unsymmetric fill reduction (LU/QR) via A^T*A column intersection graph
- **Phase 6: External solver interfaces** — RAII wrappers for SuperLU (`superlu_solver`), KLU (`klu_solver`), CHOLMOD (`cholmod_solver`), SPQR (`spqr_solver`), with CMake find logic, `#ifdef` guards, and CRS-to-CCS conversion

#### Development Workflow
- Conventional commit format (`feat:`, `fix:`, `test:`, `docs:`, `chore:`)
- CodeRabbit AI review configuration (`.coderabbit.yaml`) with C++20-specific review instructions
- Branch protection on `main` (PRs required, CI must pass)

#### Documentation
- Sparse direct solvers design document (`docs/sparse-direct-solvers-design.md`)
- Position paper: MTL5 + Universal for accelerated mixed-precision linear algebra (`docs/position-mixed-precision-acceleration.md`)

#### Testing
- Exhaustive cross-solver validation: Cholesky/LU/QR consistency on systems up to 100x100
- UMFPACK vs native solver comparison
- Edge cases: block diagonal, permutation matrices, identity, rectangular CSC, 1x1
- 90 total tests, all passing across GCC, Clang, Apple Clang, MSVC

### Changed
- `include/mtl/mtl.hpp` — added sparse solver and external interface umbrella includes
- `CMakeLists.txt` — added `MTL5_ENABLE_SUPERLU`, `MTL5_ENABLE_KLU`, `MTL5_ENABLE_CHOLMOD`, `MTL5_ENABLE_SPQR` options
- `CLAUDE.md` — documented `sparse/` namespace, conventional commits, branch workflow, PR process
