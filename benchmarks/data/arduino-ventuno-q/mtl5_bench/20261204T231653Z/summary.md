# mtl5_bench platform characterization

Class `medium`, variants vulkan, threads 1,4, CPUs 0,1,2,3, clock policy not applied (NO_CLOCK_POLICY=1), 2026-12-04T23:21:31Z.

## arduino-ventuno-q -- vulkan, 1 thread, class medium

| | |
|---|---|
| CPU | 0xd4b (aarch64, 8 logical cores) |
| OS | Linux Ubuntu 24.04.5 LTS (6.8.0-1089-qcom) |
| compiler | GCC 13.3.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `00be0014881c` |
| FMA peak (ceiling) | f64 16.4 GFLOP/s, f32 32.7 GFLOP/s |
| ... hardware, NEON | f64 16.4, f32 32.7 GFLOP/s |
| ... this build, scalar | f64 8.2, f32 8.2 GFLOP/s |
| bandwidth | read 18.1, update 20.0, triad 18.8 GB/s (ceiling 20.0) |
| last-level cache | 0 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| accel | 51 | 82% | 108% | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| accel | gemm.n256@host | f32 | 256x256x256 | 1.184 ms | 28.34 | 0.66 | 87% | ok |
| accel | gemm.n512@host | f32 | 512x512x512 | 9.459 ms | 28.38 | 0.33 | 87% | ok |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 68.973 ms | 31.14 | 0.18 | 95% | ok |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 551.390 ms | 31.16 | 0.09 | 95% | ok |
| accel | gemv.n1024@host | f32 | n=1024 | 0.195 ms | 10.77 | 21.58 | 108% | ok |
| accel | gemv.n2048@host | f32 | n=2048 | 0.796 ms | 10.54 | 21.11 | 106% | ok |
| accel | gemv.n4096@host | f32 | n=4096 | 3.789 ms | 8.86 | 17.72 | 89% | ok |
| accel | lu.n256@host | f32 | 256x256 | 0.808 ms | 13.85 | 0.65 | 42% | ok |
| accel | lu.n512@host | f32 | 512x512 | 5.117 ms | 17.49 | 0.41 | 54% | ok |
| accel | lu.n1024@host | f32 | 1024x1024 | 34.718 ms | 20.62 | 0.24 | 63% | ok |
| accel | lu.n2048@host | f32 | 2048x2048 | 233.735 ms | 24.50 | 0.14 | 75% | ok |
| accel | cholesky.n256@host | f32 | 256x256 | 0.399 ms | 14.02 | 1.31 | 43% | ok |
| accel | cholesky.n512@host | f32 | 512x512 | 2.319 ms | 19.30 | 0.90 | 59% | ok |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 15.479 ms | 23.12 | 0.54 | 71% | ok |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 107.330 ms | 26.68 | 0.31 | 82% | ok |
| accel | gemm.n256@device | f32 | 256x256x256 | 3.097 ms | 10.84 | 0.25 | n/a | ok |
| accel | gemm.n512@device | f32 | 512x512x512 | 16.131 ms | 16.64 | 0.20 | n/a | ok |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 119.640 ms | 17.95 | 0.11 | n/a | ok |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 950.075 ms | 18.08 | 0.05 | n/a | ok |
| accel | gemv.n1024@device | f32 | n=1024 | 0.915 ms | 2.29 | 4.59 | n/a | ok |
| accel | gemv.n2048@device | f32 | n=2048 | 2.498 ms | 3.36 | 6.72 | n/a | ok |
| accel | gemv.n4096@device | f32 | n=4096 | 5.997 ms | 5.60 | 11.20 | n/a | ok |
| accel | gemm.n256@shared | f32 | 256x256x256 | 3.139 ms | 10.69 | 0.25 | n/a | ok |
| accel | gemm.n512@shared | f32 | 512x512x512 | 15.974 ms | 16.80 | 0.20 | n/a | ok |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 122.523 ms | 17.53 | 0.10 | n/a | ok |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 958.530 ms | 17.92 | 0.05 | n/a | ok |
| accel | gemv.n1024@shared | f32 | n=1024 | 0.517 ms | 4.05 | 8.12 | n/a | ok |
| accel | gemv.n2048@shared | f32 | n=2048 | 2.441 ms | 3.44 | 6.88 | n/a | ok |
| accel | gemv.n4096@shared | f32 | n=4096 | 5.895 ms | 5.69 | 11.39 | n/a | ok |
| accel | gemm.n256@copy | f32 | 256x256x256 | 3.422 ms | 9.80 | 0.23 | n/a | ok |
| accel | gemm.n512@copy | f32 | 512x512x512 | 16.338 ms | 16.43 | 0.19 | n/a | ok |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 124.390 ms | 17.26 | 0.10 | n/a | ok |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 983.204 ms | 17.47 | 0.05 | n/a | ok |
| accel | gemv.n1024@copy | f32 | n=1024 | 1.554 ms | 1.35 | 2.70 | n/a | ok |
| accel | gemv.n2048@copy | f32 | n=2048 | 4.639 ms | 1.81 | 3.62 | n/a | ok |
| accel | gemv.n4096@copy | f32 | n=4096 | 12.740 ms | 2.63 | 5.27 | n/a | ok |
| accel | gemm.n256@host | f64 | 256x256x256 | 2.213 ms | 15.16 | 0.71 | 93% | ok |
| accel | gemm.n512@host | f64 | 512x512x512 | 17.706 ms | 15.16 | 0.36 | 93% | ok |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 142.207 ms | 15.10 | 0.18 | 92% | ok |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 1128.855 ms | 15.22 | 0.09 | 93% | ok |
| accel | gemv.n1024@host | f64 | n=1024 | 0.490 ms | 4.28 | 17.16 | 86% | ok |
| accel | gemv.n2048@host | f64 | n=2048 | 2.106 ms | 3.98 | 15.95 | 80% | ok |
| accel | gemv.n4096@host | f64 | n=4096 | 8.874 ms | 3.78 | 15.13 | 76% | ok |
| accel | lu.n256@host | f64 | 256x256 | 1.283 ms | 8.72 | 0.82 | 53% | ok |
| accel | lu.n512@host | f64 | 512x512 | 8.837 ms | 10.13 | 0.47 | 62% | ok |
| accel | lu.n1024@host | f64 | 1024x1024 | 61.197 ms | 11.70 | 0.27 | 71% | ok |
| accel | lu.n2048@host | f64 | 2048x2048 | 443.937 ms | 12.90 | 0.15 | 79% | ok |
| accel | cholesky.n256@host | f64 | 256x256 | 0.526 ms | 10.63 | 1.99 | 65% | ok |
| accel | cholesky.n512@host | f64 | 512x512 | 3.653 ms | 12.25 | 1.15 | 75% | ok |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 26.621 ms | 13.44 | 0.63 | 82% | ok |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 200.490 ms | 14.28 | 0.33 | 87% | ok |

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
| commit | `00be0014881c` |
| FMA peak (ceiling) | f64 66.0 GFLOP/s, f32 132.0 GFLOP/s |
| ... hardware, NEON | f64 66.0, f32 132.0 GFLOP/s |
| ... this build, scalar | f64 33.2, f32 33.1 GFLOP/s |
| bandwidth | read 23.3, update 24.7, triad 22.4 GB/s (ceiling 24.7) |
| last-level cache | 0 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| accel | 51 | 73% | 150% | 0 | 40% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| accel | gemm.n256@host | f32 | 256x256x256 | 0.338 ms | 99.18 | 2.32 | 75% | ok | 3.5x (87%) |
| accel | gemm.n512@host | f32 | 512x512x512 | 2.444 ms | 109.84 | 1.29 | 83% | ok | 3.9x (97%) |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 17.907 ms | 119.92 | 0.70 | 91% | ok | 3.9x (96%) |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 139.457 ms | 123.19 | 0.36 | 93% | ok | 4.0x (99%) |
| accel | gemv.n1024@host | f32 | n=1024 | 0.113 ms | 18.56 | 37.18 | 150% | ok | 1.7x (43%) |
| accel | gemv.n2048@host | f32 | n=2048 | 0.623 ms | 13.46 | 26.94 | 109% | ok | 1.3x (32%) |
| accel | gemv.n4096@host | f32 | n=4096 | 2.598 ms | 12.92 | 25.85 | 105% | ok | 1.5x (36%) |
| accel | lu.n256@host | f32 | 256x256 | 0.504 ms | 22.18 | 1.04 | 17% | ok | 1.6x (40%) |
| accel | lu.n512@host | f32 | 512x512 | 2.720 ms | 32.89 | 0.77 | 25% | ok | 1.9x (47%) |
| accel | lu.n1024@host | f32 | 1024x1024 | 14.815 ms | 48.32 | 0.57 | 37% | ok | 2.3x (59%) |
| accel | lu.n2048@host | f32 | 2048x2048 | 78.880 ms | 72.60 | 0.43 | 55% | ok | 3.0x (74%) |
| accel | cholesky.n256@host | f32 | 256x256 | 0.184 ms | 30.37 | 2.85 | 23% | ok | 2.2x (54%) |
| accel | cholesky.n512@host | f32 | 512x512 | 0.919 ms | 48.70 | 2.28 | 37% | ok | 2.5x (63%) |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 5.288 ms | 67.68 | 1.59 | 51% | ok | 2.9x (73%) |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 31.890 ms | 89.79 | 1.05 | 68% | ok | 3.4x (84%) |
| accel | gemm.n256@device | f32 | 256x256x256 | 3.152 ms | 10.65 | 0.25 | n/a | ok | 1.0x (25%) |
| accel | gemm.n512@device | f32 | 512x512x512 | 16.910 ms | 15.87 | 0.19 | n/a | ok | 1.0x (24%) |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 121.694 ms | 17.65 | 0.10 | n/a | ok | 1.0x (25%) |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 985.662 ms | 17.43 | 0.05 | n/a | ok | 1.0x (24%) |
| accel | gemv.n1024@device | f32 | n=1024 | 0.866 ms | 2.42 | 4.85 | n/a | ok | 1.1x (26%) |
| accel | gemv.n2048@device | f32 | n=2048 | 2.157 ms | 3.89 | 7.78 | n/a | ok | 1.2x (29%) |
| accel | gemv.n4096@device | f32 | n=4096 | 6.007 ms | 5.59 | 11.18 | n/a | ok | 1.0x (25%) |
| accel | gemm.n256@shared | f32 | 256x256x256 | 3.133 ms | 10.71 | 0.25 | n/a | ok | 1.0x (25%) |
| accel | gemm.n512@shared | f32 | 512x512x512 | 16.906 ms | 15.88 | 0.19 | n/a | ok | 0.9x (24%) |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 123.898 ms | 17.33 | 0.10 | n/a | ok | 1.0x (25%) |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 984.766 ms | 17.45 | 0.05 | n/a | ok | 1.0x (24%) |
| accel | gemv.n1024@shared | f32 | n=1024 | 0.927 ms | 2.26 | 4.53 | n/a | ok | 0.6x (14%) |
| accel | gemv.n2048@shared | f32 | n=2048 | 2.493 ms | 3.36 | 6.74 | n/a | ok | 1.0x (24%) |
| accel | gemv.n4096@shared | f32 | n=4096 | 5.892 ms | 5.69 | 11.39 | n/a | ok | 1.0x (25%) |
| accel | gemm.n256@copy | f32 | 256x256x256 | 3.383 ms | 9.92 | 0.23 | n/a | ok | 1.0x (25%) |
| accel | gemm.n512@copy | f32 | 512x512x512 | 16.710 ms | 16.06 | 0.19 | n/a | ok | 1.0x (24%) |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 125.899 ms | 17.06 | 0.10 | n/a | ok | 1.0x (25%) |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 986.638 ms | 17.41 | 0.05 | n/a | ok | 1.0x (25%) |
| accel | gemv.n1024@copy | f32 | n=1024 | 2.331 ms | 0.90 | 1.80 | n/a | ok | 0.7x (17%) |
| accel | gemv.n2048@copy | f32 | n=2048 | 4.717 ms | 1.78 | 3.56 | n/a | ok | 1.0x (25%) |
| accel | gemv.n4096@copy | f32 | n=4096 | 12.048 ms | 2.79 | 5.57 | n/a | ok | 1.1x (26%) |
| accel | gemm.n256@host | f64 | 256x256x256 | 0.581 ms | 57.77 | 2.71 | 87% | ok | 3.8x (95%) |
| accel | gemm.n512@host | f64 | 512x512x512 | 4.629 ms | 57.99 | 1.36 | 88% | ok | 3.8x (96%) |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 36.824 ms | 58.32 | 0.68 | 88% | ok | 3.9x (97%) |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 293.820 ms | 58.47 | 0.34 | 89% | ok | 3.8x (96%) |
| accel | gemv.n1024@host | f64 | n=1024 | 0.270 ms | 7.78 | 31.18 | 126% | ok | 1.8x (45%) |
| accel | gemv.n2048@host | f64 | n=2048 | 1.304 ms | 6.43 | 25.76 | 104% | ok | 1.6x (40%) |
| accel | gemv.n4096@host | f64 | n=4096 | 5.087 ms | 6.60 | 26.40 | 107% | ok | 1.7x (44%) |
| accel | lu.n256@host | f64 | 256x256 | 0.813 ms | 13.76 | 1.29 | 21% | ok | 1.6x (39%) |
| accel | lu.n512@host | f64 | 512x512 | 4.025 ms | 22.23 | 1.04 | 34% | ok | 2.2x (55%) |
| accel | lu.n1024@host | f64 | 1024x1024 | 21.913 ms | 32.67 | 0.77 | 49% | ok | 2.8x (70%) |
| accel | lu.n2048@host | f64 | 2048x2048 | 142.997 ms | 40.05 | 0.47 | 61% | ok | 3.1x (78%) |
| accel | cholesky.n256@host | f64 | 256x256 | 0.262 ms | 21.31 | 4.00 | 32% | ok | 2.0x (50%) |
| accel | cholesky.n512@host | f64 | 512x512 | 1.403 ms | 31.89 | 2.99 | 48% | ok | 2.6x (65%) |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 9.079 ms | 39.42 | 1.85 | 60% | ok | 2.9x (73%) |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 59.325 ms | 48.26 | 1.13 | 73% | ok | 3.4x (84%) |

Skipped in this build:

- vulkan has no device factorizations yet: `accel/lu.n256@device/f32`, `accel/lu.n512@device/f32`, `accel/lu.n1024@device/f32`, `accel/lu.n2048@device/f32`, `accel/cholesky.n256@device/f32`, `accel/cholesky.n512@device/f32`, `accel/cholesky.n1024@device/f32`, `accel/cholesky.n2048@device/f32`, `accel/lu.n256@shared/f32`, `accel/lu.n512@shared/f32`, `accel/lu.n1024@shared/f32`, `accel/lu.n2048@shared/f32`, `accel/cholesky.n256@shared/f32`, `accel/cholesky.n512@shared/f32`, `accel/cholesky.n1024@shared/f32`, `accel/cholesky.n2048@shared/f32`, `accel/lu.n256@copy/f32`, `accel/lu.n512@copy/f32`, `accel/lu.n1024@copy/f32`, `accel/lu.n2048@copy/f32`, `accel/cholesky.n256@copy/f32`, `accel/cholesky.n512@copy/f32`, `accel/cholesky.n1024@copy/f32`, `accel/cholesky.n2048@copy/f32`
- vulkan does not compute in f64: `accel/gemm.n256@device/f64`, `accel/gemm.n512@device/f64`, `accel/gemm.n1024@device/f64`, `accel/gemm.n2048@device/f64`, `accel/gemv.n1024@device/f64`, `accel/gemv.n2048@device/f64`, `accel/gemv.n4096@device/f64`, `accel/lu.n256@device/f64`, `accel/lu.n512@device/f64`, `accel/lu.n1024@device/f64`, `accel/lu.n2048@device/f64`, `accel/cholesky.n256@device/f64`, `accel/cholesky.n512@device/f64`, `accel/cholesky.n1024@device/f64`, `accel/cholesky.n2048@device/f64`, `accel/gemm.n256@shared/f64`, `accel/gemm.n512@shared/f64`, `accel/gemm.n1024@shared/f64`, `accel/gemm.n2048@shared/f64`, `accel/gemv.n1024@shared/f64`, `accel/gemv.n2048@shared/f64`, `accel/gemv.n4096@shared/f64`, `accel/lu.n256@shared/f64`, `accel/lu.n512@shared/f64`, `accel/lu.n1024@shared/f64`, `accel/lu.n2048@shared/f64`, `accel/cholesky.n256@shared/f64`, `accel/cholesky.n512@shared/f64`, `accel/cholesky.n1024@shared/f64`, `accel/cholesky.n2048@shared/f64`, `accel/gemm.n256@copy/f64`, `accel/gemm.n512@copy/f64`, `accel/gemm.n1024@copy/f64`, `accel/gemm.n2048@copy/f64`, `accel/gemv.n1024@copy/f64`, `accel/gemv.n2048@copy/f64`, `accel/gemv.n4096@copy/f64`, `accel/lu.n256@copy/f64`, `accel/lu.n512@copy/f64`, `accel/lu.n1024@copy/f64`, `accel/lu.n2048@copy/f64`, `accel/cholesky.n256@copy/f64`, `accel/cholesky.n512@copy/f64`, `accel/cholesky.n1024@copy/f64`, `accel/cholesky.n2048@copy/f64`

