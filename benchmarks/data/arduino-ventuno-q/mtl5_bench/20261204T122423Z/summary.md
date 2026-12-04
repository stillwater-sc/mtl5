# mtl5_bench platform characterization

Class `medium`, variants vulkan, threads 1,4, CPUs 0,1,2,3, clock policy not applied (NO_CLOCK_POLICY=1), 2026-12-04T12:29:03Z.

## arduino-ventuno-q -- vulkan, 1 thread, class medium

| | |
|---|---|
| CPU | 0xd4b (aarch64, 8 logical cores) |
| OS | Linux Ubuntu 24.04.5 LTS (6.8.0-1089-qcom) |
| compiler | GCC 13.3.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `9b53c07c1a0a` |
| FMA peak (ceiling) | f64 16.4 GFLOP/s, f32 32.8 GFLOP/s |
| ... hardware, NEON | f64 16.4, f32 32.8 GFLOP/s |
| ... this build, scalar | f64 8.2, f32 8.2 GFLOP/s |
| bandwidth | read 17.7, update 20.1, triad 18.8 GB/s (ceiling 20.1) |
| last-level cache | 0 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| accel | 51 | 81% | 109% | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| accel | gemm.n256@host | f32 | 256x256x256 | 1.181 ms | 28.40 | 0.67 | 87% | ok |
| accel | gemm.n512@host | f32 | 512x512x512 | 9.545 ms | 28.12 | 0.33 | 86% | ok |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 69.884 ms | 30.73 | 0.18 | 94% | ok |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 550.472 ms | 31.21 | 0.09 | 95% | ok |
| accel | gemv.n1024@host | f32 | n=1024 | 0.191 ms | 10.96 | 21.97 | 109% | ok |
| accel | gemv.n2048@host | f32 | n=2048 | 0.845 ms | 9.93 | 19.88 | 99% | ok |
| accel | gemv.n4096@host | f32 | n=4096 | 3.661 ms | 9.16 | 18.34 | 91% | ok |
| accel | lu.n256@host | f32 | 256x256 | 0.796 ms | 14.04 | 0.66 | 43% | ok |
| accel | lu.n512@host | f32 | 512x512 | 5.091 ms | 17.58 | 0.41 | 54% | ok |
| accel | lu.n1024@host | f32 | 1024x1024 | 34.640 ms | 20.66 | 0.24 | 63% | ok |
| accel | lu.n2048@host | f32 | 2048x2048 | 233.990 ms | 24.47 | 0.14 | 75% | ok |
| accel | cholesky.n256@host | f32 | 256x256 | 0.399 ms | 14.00 | 1.31 | 43% | ok |
| accel | cholesky.n512@host | f32 | 512x512 | 2.321 ms | 19.27 | 0.90 | 59% | ok |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 15.557 ms | 23.01 | 0.54 | 70% | ok |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 107.454 ms | 26.65 | 0.31 | 81% | ok |
| accel | gemm.n256@device | f32 | 256x256x256 | 3.097 ms | 10.83 | 0.25 | n/a | ok |
| accel | gemm.n512@device | f32 | 512x512x512 | 16.811 ms | 15.97 | 0.19 | n/a | ok |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 120.480 ms | 17.82 | 0.10 | n/a | ok |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 989.220 ms | 17.37 | 0.05 | n/a | ok |
| accel | gemv.n1024@device | f32 | n=1024 | 0.925 ms | 2.27 | 4.54 | n/a | ok |
| accel | gemv.n2048@device | f32 | n=2048 | 2.506 ms | 3.35 | 6.70 | n/a | ok |
| accel | gemv.n4096@device | f32 | n=4096 | 6.039 ms | 5.56 | 11.12 | n/a | ok |
| accel | gemm.n256@shared | f32 | 256x256x256 | 3.155 ms | 10.63 | 0.25 | n/a | ok |
| accel | gemm.n512@shared | f32 | 512x512x512 | 16.665 ms | 16.11 | 0.19 | n/a | ok |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 123.363 ms | 17.41 | 0.10 | n/a | ok |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 989.570 ms | 17.36 | 0.05 | n/a | ok |
| accel | gemv.n1024@shared | f32 | n=1024 | 0.898 ms | 2.34 | 4.68 | n/a | ok |
| accel | gemv.n2048@shared | f32 | n=2048 | 2.465 ms | 3.40 | 6.81 | n/a | ok |
| accel | gemv.n4096@shared | f32 | n=4096 | 5.869 ms | 5.72 | 11.44 | n/a | ok |
| accel | gemm.n256@copy | f32 | 256x256x256 | 3.433 ms | 9.77 | 0.23 | n/a | ok |
| accel | gemm.n512@copy | f32 | 512x512x512 | 16.573 ms | 16.20 | 0.19 | n/a | ok |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 126.395 ms | 16.99 | 0.10 | n/a | ok |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 1007.681 ms | 17.05 | 0.05 | n/a | ok |
| accel | gemv.n1024@copy | f32 | n=1024 | 1.807 ms | 1.16 | 2.33 | n/a | ok |
| accel | gemv.n2048@copy | f32 | n=2048 | 4.785 ms | 1.75 | 3.51 | n/a | ok |
| accel | gemv.n4096@copy | f32 | n=4096 | 14.028 ms | 2.39 | 4.79 | n/a | ok |
| accel | gemm.n256@host | f64 | 256x256x256 | 2.211 ms | 15.17 | 0.71 | 93% | ok |
| accel | gemm.n512@host | f64 | 512x512x512 | 17.950 ms | 14.95 | 0.35 | 91% | ok |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 142.432 ms | 15.08 | 0.18 | 92% | ok |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 1131.219 ms | 15.19 | 0.09 | 93% | ok |
| accel | gemv.n1024@host | f64 | n=1024 | 0.497 ms | 4.22 | 16.91 | 84% | ok |
| accel | gemv.n2048@host | f64 | n=2048 | 2.134 ms | 3.93 | 15.74 | 78% | ok |
| accel | gemv.n4096@host | f64 | n=4096 | 9.029 ms | 3.72 | 14.87 | 74% | ok |
| accel | lu.n256@host | f64 | 256x256 | 1.279 ms | 8.74 | 0.82 | 53% | ok |
| accel | lu.n512@host | f64 | 512x512 | 8.919 ms | 10.03 | 0.47 | 61% | ok |
| accel | lu.n1024@host | f64 | 1024x1024 | 62.052 ms | 11.54 | 0.27 | 70% | ok |
| accel | lu.n2048@host | f64 | 2048x2048 | 445.510 ms | 12.85 | 0.15 | 78% | ok |
| accel | cholesky.n256@host | f64 | 256x256 | 0.526 ms | 10.63 | 1.99 | 65% | ok |
| accel | cholesky.n512@host | f64 | 512x512 | 3.651 ms | 12.25 | 1.15 | 75% | ok |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 26.734 ms | 13.39 | 0.63 | 82% | ok |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 201.045 ms | 14.24 | 0.33 | 87% | ok |

Skipped in this build:

- vulkan has no device factorizations yet: `accel/lu.n256@device/f32`, `accel/lu.n512@device/f32`, `accel/lu.n1024@device/f32`, `accel/lu.n2048@device/f32`, `accel/cholesky.n256@device/f32`, `accel/cholesky.n512@device/f32`, `accel/cholesky.n1024@device/f32`, `accel/cholesky.n2048@device/f32`, `accel/lu.n256@shared/f32`, `accel/lu.n512@shared/f32`, `accel/lu.n1024@shared/f32`, `accel/lu.n2048@shared/f32`, `accel/cholesky.n256@shared/f32`, `accel/cholesky.n512@shared/f32`, `accel/cholesky.n1024@shared/f32`, `accel/cholesky.n2048@shared/f32`, `accel/lu.n256@copy/f32`, `accel/lu.n512@copy/f32`, `accel/lu.n1024@copy/f32`, `accel/lu.n2048@copy/f32`, `accel/cholesky.n256@copy/f32`, `accel/cholesky.n512@copy/f32`, `accel/cholesky.n1024@copy/f32`, `accel/cholesky.n2048@copy/f32`
- vulkan does not compute in f64: `accel/gemm.n256@device/f64`, `accel/gemm.n512@device/f64`, `accel/gemm.n1024@device/f64`, `accel/gemm.n2048@device/f64`, `accel/gemv.n1024@device/f64`, `accel/gemv.n2048@device/f64`, `accel/gemv.n4096@device/f64`, `accel/lu.n256@device/f64`, `accel/lu.n512@device/f64`, `accel/lu.n1024@device/f64`, `accel/lu.n2048@device/f64`, `accel/cholesky.n256@device/f64`, `accel/cholesky.n512@device/f64`, `accel/cholesky.n1024@device/f64`, `accel/cholesky.n2048@device/f64`, `accel/gemm.n256@shared/f64`, `accel/gemm.n512@shared/f64`, `accel/gemm.n1024@shared/f64`, `accel/gemm.n2048@shared/f64`, `accel/gemv.n1024@shared/f64`, `accel/gemv.n2048@shared/f64`, `accel/gemv.n4096@shared/f64`, `accel/lu.n256@shared/f64`, `accel/lu.n512@shared/f64`, `accel/lu.n1024@shared/f64`, `accel/lu.n2048@shared/f64`, `accel/cholesky.n256@shared/f64`, `accel/cholesky.n512@shared/f64`, `accel/cholesky.n1024@shared/f64`, `accel/cholesky.n2048@shared/f64`, `accel/gemm.n256@copy/f64`, `accel/gemm.n512@copy/f64`, `accel/gemm.n1024@copy/f64`, `accel/gemm.n2048@copy/f64`, `accel/gemv.n1024@copy/f64`, `accel/gemv.n2048@copy/f64`, `accel/gemv.n4096@copy/f64`, `accel/lu.n256@copy/f64`, `accel/lu.n512@copy/f64`, `accel/lu.n1024@copy/f64`, `accel/lu.n2048@copy/f64`, `accel/cholesky.n256@copy/f64`, `accel/cholesky.n512@copy/f64`, `accel/cholesky.n1024@copy/f64`, `accel/cholesky.n2048@copy/f64`

## arduino-ventuno-q -- vulkan, 4 threads, class medium

| | |
|---|---|
| CPU | 0xd4b (aarch64, 8 logical cores) |
| OS | Linux Ubuntu 24.04.5 LTS (6.8.0-1089-qcom) |
| compiler | GCC 13.3.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `9b53c07c1a0a` |
| FMA peak (ceiling) | f64 66.3 GFLOP/s, f32 133.0 GFLOP/s |
| ... hardware, NEON | f64 66.3, f32 133.0 GFLOP/s |
| ... this build, scalar | f64 33.1, f32 33.1 GFLOP/s |
| bandwidth | read 22.5, update 24.2, triad 22.1 GB/s (ceiling 24.2) |
| last-level cache | 0 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| accel | 51 | 72% | 136% | 0 | 40% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| accel | gemm.n256@host | f32 | 256x256x256 | 0.340 ms | 98.78 | 2.32 | 74% | ok | 3.5x (87%) |
| accel | gemm.n512@host | f32 | 512x512x512 | 2.453 ms | 109.42 | 1.28 | 82% | ok | 3.9x (97%) |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 17.937 ms | 119.73 | 0.70 | 90% | ok | 3.9x (97%) |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 140.355 ms | 122.40 | 0.36 | 92% | ok | 3.9x (98%) |
| accel | gemv.n1024@host | f32 | n=1024 | 0.128 ms | 16.39 | 32.85 | 136% | ok | 1.5x (37%) |
| accel | gemv.n2048@host | f32 | n=2048 | 0.633 ms | 13.26 | 26.54 | 109% | ok | 1.3x (33%) |
| accel | gemv.n4096@host | f32 | n=4096 | 2.612 ms | 12.85 | 25.71 | 106% | ok | 1.4x (35%) |
| accel | lu.n256@host | f32 | 256x256 | 0.504 ms | 22.18 | 1.04 | 17% | ok | 1.6x (39%) |
| accel | lu.n512@host | f32 | 512x512 | 2.724 ms | 32.85 | 0.77 | 25% | ok | 1.9x (47%) |
| accel | lu.n1024@host | f32 | 1024x1024 | 14.943 ms | 47.91 | 0.56 | 36% | ok | 2.3x (58%) |
| accel | lu.n2048@host | f32 | 2048x2048 | 78.774 ms | 72.70 | 0.43 | 55% | ok | 3.0x (74%) |
| accel | cholesky.n256@host | f32 | 256x256 | 0.185 ms | 30.31 | 2.84 | 23% | ok | 2.2x (54%) |
| accel | cholesky.n512@host | f32 | 512x512 | 0.906 ms | 49.37 | 2.31 | 37% | ok | 2.6x (64%) |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 5.305 ms | 67.47 | 1.58 | 51% | ok | 2.9x (73%) |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 32.041 ms | 89.37 | 1.05 | 67% | ok | 3.4x (84%) |
| accel | gemm.n256@device | f32 | 256x256x256 | 3.172 ms | 10.58 | 0.25 | n/a | ok | 1.0x (24%) |
| accel | gemm.n512@device | f32 | 512x512x512 | 16.610 ms | 16.16 | 0.19 | n/a | ok | 1.0x (25%) |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 123.307 ms | 17.42 | 0.10 | n/a | ok | 1.0x (24%) |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 968.423 ms | 17.74 | 0.05 | n/a | ok | 1.0x (26%) |
| accel | gemv.n1024@device | f32 | n=1024 | 0.938 ms | 2.24 | 4.48 | n/a | ok | 1.0x (25%) |
| accel | gemv.n2048@device | f32 | n=2048 | 2.501 ms | 3.35 | 6.72 | n/a | ok | 1.0x (25%) |
| accel | gemv.n4096@device | f32 | n=4096 | 6.041 ms | 5.55 | 11.11 | n/a | ok | 1.0x (25%) |
| accel | gemm.n256@shared | f32 | 256x256x256 | 3.154 ms | 10.64 | 0.25 | n/a | ok | 1.0x (25%) |
| accel | gemm.n512@shared | f32 | 512x512x512 | 16.893 ms | 15.89 | 0.19 | n/a | ok | 1.0x (25%) |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 123.219 ms | 17.43 | 0.10 | n/a | ok | 1.0x (25%) |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 977.177 ms | 17.58 | 0.05 | n/a | ok | 1.0x (25%) |
| accel | gemv.n1024@shared | f32 | n=1024 | 0.945 ms | 2.22 | 4.45 | n/a | ok | 0.9x (24%) |
| accel | gemv.n2048@shared | f32 | n=2048 | 2.417 ms | 3.47 | 6.95 | n/a | ok | 1.0x (25%) |
| accel | gemv.n4096@shared | f32 | n=4096 | 5.840 ms | 5.75 | 11.50 | n/a | ok | 1.0x (25%) |
| accel | gemm.n256@copy | f32 | 256x256x256 | 3.317 ms | 10.11 | 0.24 | n/a | ok | 1.0x (26%) |
| accel | gemm.n512@copy | f32 | 512x512x512 | 16.431 ms | 16.34 | 0.19 | n/a | ok | 1.0x (25%) |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 123.250 ms | 17.42 | 0.10 | n/a | ok | 1.0x (26%) |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 965.478 ms | 17.79 | 0.05 | n/a | ok | 1.0x (26%) |
| accel | gemv.n1024@copy | f32 | n=1024 | 2.318 ms | 0.90 | 1.81 | n/a | ok | 0.8x (19%) |
| accel | gemv.n2048@copy | f32 | n=2048 | 4.701 ms | 1.78 | 3.57 | n/a | ok | 1.0x (25%) |
| accel | gemv.n4096@copy | f32 | n=4096 | 11.606 ms | 2.89 | 5.79 | n/a | ok | 1.2x (30%) |
| accel | gemm.n256@host | f64 | 256x256x256 | 0.583 ms | 57.55 | 2.70 | 87% | ok | 3.8x (95%) |
| accel | gemm.n512@host | f64 | 512x512x512 | 4.687 ms | 57.28 | 1.34 | 86% | ok | 3.8x (96%) |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 36.751 ms | 58.43 | 0.68 | 88% | ok | 3.9x (97%) |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 294.165 ms | 58.40 | 0.34 | 88% | ok | 3.8x (96%) |
| accel | gemv.n1024@host | f64 | n=1024 | 0.274 ms | 7.66 | 30.69 | 127% | ok | 1.8x (45%) |
| accel | gemv.n2048@host | f64 | n=2048 | 1.323 ms | 6.34 | 25.39 | 105% | ok | 1.6x (40%) |
| accel | gemv.n4096@host | f64 | n=4096 | 5.092 ms | 6.59 | 26.37 | 109% | ok | 1.8x (44%) |
| accel | lu.n256@host | f64 | 256x256 | 0.798 ms | 14.01 | 1.31 | 21% | ok | 1.6x (40%) |
| accel | lu.n512@host | f64 | 512x512 | 3.876 ms | 23.08 | 1.08 | 35% | ok | 2.3x (58%) |
| accel | lu.n1024@host | f64 | 1024x1024 | 22.313 ms | 32.08 | 0.75 | 48% | ok | 2.8x (70%) |
| accel | lu.n2048@host | f64 | 2048x2048 | 141.667 ms | 40.42 | 0.47 | 61% | ok | 3.1x (79%) |
| accel | cholesky.n256@host | f64 | 256x256 | 0.265 ms | 21.13 | 3.96 | 32% | ok | 2.0x (50%) |
| accel | cholesky.n512@host | f64 | 512x512 | 1.406 ms | 31.83 | 2.98 | 48% | ok | 2.6x (65%) |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 9.098 ms | 39.34 | 1.84 | 59% | ok | 2.9x (73%) |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 59.718 ms | 47.95 | 1.12 | 72% | ok | 3.4x (84%) |

Skipped in this build:

- vulkan has no device factorizations yet: `accel/lu.n256@device/f32`, `accel/lu.n512@device/f32`, `accel/lu.n1024@device/f32`, `accel/lu.n2048@device/f32`, `accel/cholesky.n256@device/f32`, `accel/cholesky.n512@device/f32`, `accel/cholesky.n1024@device/f32`, `accel/cholesky.n2048@device/f32`, `accel/lu.n256@shared/f32`, `accel/lu.n512@shared/f32`, `accel/lu.n1024@shared/f32`, `accel/lu.n2048@shared/f32`, `accel/cholesky.n256@shared/f32`, `accel/cholesky.n512@shared/f32`, `accel/cholesky.n1024@shared/f32`, `accel/cholesky.n2048@shared/f32`, `accel/lu.n256@copy/f32`, `accel/lu.n512@copy/f32`, `accel/lu.n1024@copy/f32`, `accel/lu.n2048@copy/f32`, `accel/cholesky.n256@copy/f32`, `accel/cholesky.n512@copy/f32`, `accel/cholesky.n1024@copy/f32`, `accel/cholesky.n2048@copy/f32`
- vulkan does not compute in f64: `accel/gemm.n256@device/f64`, `accel/gemm.n512@device/f64`, `accel/gemm.n1024@device/f64`, `accel/gemm.n2048@device/f64`, `accel/gemv.n1024@device/f64`, `accel/gemv.n2048@device/f64`, `accel/gemv.n4096@device/f64`, `accel/lu.n256@device/f64`, `accel/lu.n512@device/f64`, `accel/lu.n1024@device/f64`, `accel/lu.n2048@device/f64`, `accel/cholesky.n256@device/f64`, `accel/cholesky.n512@device/f64`, `accel/cholesky.n1024@device/f64`, `accel/cholesky.n2048@device/f64`, `accel/gemm.n256@shared/f64`, `accel/gemm.n512@shared/f64`, `accel/gemm.n1024@shared/f64`, `accel/gemm.n2048@shared/f64`, `accel/gemv.n1024@shared/f64`, `accel/gemv.n2048@shared/f64`, `accel/gemv.n4096@shared/f64`, `accel/lu.n256@shared/f64`, `accel/lu.n512@shared/f64`, `accel/lu.n1024@shared/f64`, `accel/lu.n2048@shared/f64`, `accel/cholesky.n256@shared/f64`, `accel/cholesky.n512@shared/f64`, `accel/cholesky.n1024@shared/f64`, `accel/cholesky.n2048@shared/f64`, `accel/gemm.n256@copy/f64`, `accel/gemm.n512@copy/f64`, `accel/gemm.n1024@copy/f64`, `accel/gemm.n2048@copy/f64`, `accel/gemv.n1024@copy/f64`, `accel/gemv.n2048@copy/f64`, `accel/gemv.n4096@copy/f64`, `accel/lu.n256@copy/f64`, `accel/lu.n512@copy/f64`, `accel/lu.n1024@copy/f64`, `accel/lu.n2048@copy/f64`, `accel/cholesky.n256@copy/f64`, `accel/cholesky.n512@copy/f64`, `accel/cholesky.n1024@copy/f64`, `accel/cholesky.n2048@copy/f64`

