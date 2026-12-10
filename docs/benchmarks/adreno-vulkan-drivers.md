# The Adreno 623 on two Vulkan drivers: Turnip and Qualcomm's own

Measured on 2026-12-09, after the faster `strsm.comp` (issue 1088, PR #1093). The two boards
have the same SoC, a QCS8275 with an Adreno 623 GPU, but run different Vulkan drivers.

| Board | OS | Vulkan driver |
|---|---|---|
| arduino-ventuno | Ubuntu 24.04.5 LTS (6.8.0-1089-qcom) | Mesa Turnip (open source) |
| evk-iq8275 | Qualcomm Linux Reference Distro 2.1 (6.18.44) | Qualcomm's proprietary driver |

## How it was run

```bash
MTL5_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 taskset -c 0-3 \
  ./mtl5_bench --class large --filter f32 --label vulkan
```

- Both boards ran the same binary, `mtl5_bench` at commit `ec3258e`.
  - It was built on the Ventuno with `-DMTL5_WITH_VULKAN=ON -DMTL5_WITH_BLAS=ON -DMTL5_WITH_LAPACK=ON`.
  - It was linked with `-static-libstdc++ -static-libgcc`.
  - On the evk, OpenBLAS (`libopenblas.so.0`) and `libgfortran.so.5` were copied next to it and found through `LD_LIBRARY_PATH`.
- The CPU rows use OpenBLAS on 4 threads, pinned to cores 0–3.
- The GPU rows use MTL5's own Vulkan shaders.

## Results

Times are the median, in milliseconds, with the rate in GFLOP/s in brackets. The GPU columns
are for operands already in GPU memory (`device` space).

| Operation | n | Ventuno CPU | Ventuno GPU | evk CPU | evk GPU |
|---|---:|---:|---:|---:|---:|
| gemm | 1024 | 17.7 (121) | 31.4 (68) | 17.2 (125) | 44.7 (48) |
| gemm | 2048 | 140 (123) | 241 (71) | 137 (125) | 350 (49) |
| gemm | 4096 | 1112 (124) | 2221 (62) | 1094 (126) | 3019 (46) |
| gemv | 4096 | 2.59 (13.0) | 6.05 (5.5) | 2.57 (13.1) | 7.14 (4.7) |
| LU | 1024 | 14.4 (50) | 54.6 (13) | 13.8 (52) | 57.8 (12) |
| LU | 2048 | 79.4 (72) | 235 (24) | 77.3 (74) | 241 (24) |
| LU | 4096 | 566 (81) | 1178 (39) | 538 (85) | 1213 (38) |
| Cholesky | 1024 | 5.27 (68) | 45.6 (7.9) | 5.09 (70) | 42.1 (8.5) |
| Cholesky | 2048 | 31.7 (90) | 174 (16) | 30.8 (93) | 177 (16) |
| Cholesky | 4096 | 218 (105) | 832 (28) | 214 (107) | 829 (28) |

Other ways of handing data to the GPU at n = 4096, in ms:

| Operation at 4096 | Ventuno, shared memory | Ventuno, copy in and out | evk, shared memory | evk, copy in and out |
|---|---:|---:|---:|---:|
| gemm | 2200 | 2298 | 2990 | 3196 |
| LU | 1119 | 1218 | 1212 | 1260 |
| Cholesky | 755 | 888 | 831 | 917 |

- **Shared memory:** shared (managed) memory, including any page migration.
- **Copy in and out:** copies host operands to the GPU, runs the operation, and copies the
  result back. The GPU buffers are allocated once, untimed.

## Analysis

- **The two CPUs perform the same.** Both chips are the same QCS8275 CPU, and the evk is 1–5%
  faster on every CPU operation.
- **The GPU still loses to 4 CPU cores everywhere.**
  - The gap is smallest for LU at 4096, where the GPU takes about 2.1× as long.
  - It is largest for Cholesky, where the GPU takes about 3.9× as long.
  - Shared memory narrows the gap a little on the Ventuno.
- **For matrix multiply, Turnip is faster.**
  - Its GPU gemm runs at 62–71 GFLOP/s against 46–49 on Qualcomm's driver, about 1.4× faster.
  - Copying in and out costs more on Qualcomm's driver. It gives the GPU a memory type the CPU
    can't map, so every copy goes through a staging buffer. At n = 1024 this halves its gemm
    rate (24 GFLOP/s, against 48 in GPU memory).
- **For the factorizations, the two drivers are within 3% of each other.** Matrix multiply is
  only part of their work.
- **Matrix multiply has improved a lot since the last published Ventuno session.** That session
  (`benchmarks/data/arduino-ventuno-q/mtl5_bench/20261204T231653Z`, class `medium`) measured GPU
  gemm at about 17 GFLOP/s at n = 2048; it is now 71. That session measured no GPU
  factorizations, so it gives no comparison point for LU and Cholesky.

## Sizes the GPU can't run

`gemv.n8192` failed in all three GPU memory spaces on both boards in these runs:

```
runtime::vulkan: mtl5_vulkan_sgemv: an operand's buffer (268435456 bytes) exceeds the device's maxStorageBufferRange (134217728)
```

- The 8192 × 8192 matrix needs a 256 MiB buffer, and both Adreno drivers cap a storage buffer
  at 128 MiB.
- This is a limit of the device, not a wrong result.
- Since PR #1097, the benchmark lists such sizes as skipped, with the reason:

  ```
  gemv.n8192@device  f32  skipped: the 268435456-byte matrix exceeds vulkan's largest buffer (134217728 bytes)
  ```

- It was checked on both drivers:
  - on the Ventuno (Turnip) with the gemv entries of class `large`;
  - on the evk (Qualcomm's driver) on 2026-12-10 with the whole run above. All 55 other
    checks passed. The median per-entry time was within 0.3% of the first run.

## Raw output

- **evk-iq8275, committed** under `benchmarks/data/evk-iq8275/mtl5_bench/`:
  - `20261209T221824Z`: the run in the tables above, at commit `ec3258e`;
  - `20261210T125208Z`: the rerun with PR #1097, where `gemv.n8192` is skipped. Its sidecar
    names commit `ae3d677`, the head of that PR, which has the same tree as the merged `f5cb29d`.
  - Each session has the JSON, its `.sysinfo` sidecar, the card (`.md`) and the console log.
  - Both runs called `mtl5_bench` directly, not through `platform.sh`. The sidecars' preflight
    keys (governor, pinning and so on) were added at publish time from `preflight.sh
    --report-only` on the same board.
- **arduino-ventuno, committed** under `benchmarks/data/arduino-ventuno-q/mtl5_bench/`:
  - `20261209T221808Z`: the run in the tables above, at commit `ec3258e`;
  - `20261210T161240Z`: the rerun with PR #1097 (commit `ae3d677`), where `gemv.n8192` is
    skipped. All 55 other checks passed, and the median per-entry time was within 0.3% of the
    first run.
  - The sessions hold the same files, and their sidecars were completed the same way.
