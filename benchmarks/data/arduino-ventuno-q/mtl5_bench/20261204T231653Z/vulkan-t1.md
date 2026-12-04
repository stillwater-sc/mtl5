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

