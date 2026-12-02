## mac-mini-m2 -- metal, 1 thread, class medium

| | |
|---|---|
| CPU | Apple M2 (aarch64, 8 logical cores) |
| OS | macOS 26.4.1 |
| compiler | Apple Clang 21.0.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `3ebe7cdbe9e1` |
| FMA peak (ceiling) | f64 55.0 GFLOP/s, f32 110.0 GFLOP/s |
| ... hardware, NEON | f64 55.0, f32 110.0 GFLOP/s |
| ... this build, scalar | f64 27.7, f32 27.6 GFLOP/s |
| bandwidth | read 36.8, update 77.1, triad 73.5 GB/s (ceiling 77.1) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| accel | 75 | 97% | 1263% | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| accel | gemm.n256@host | f32 | 256x256x256 | 0.031 ms | 1076.60 | 25.23 | 979% | ok |
| accel | gemm.n512@host | f32 | 512x512x512 | 0.196 ms | 1371.90 | 16.08 | 1247% | ok |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 1.546 ms | 1389.17 | 8.14 | 1263% | ok |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 14.686 ms | 1169.83 | 3.43 | 1064% | ok |
| accel | gemv.n1024@host | f32 | n=1024 | 0.018 ms | 117.32 | 235.10 | 305%\* | ok |
| accel | gemv.n2048@host | f32 | n=2048 | 0.125 ms | 67.29 | 134.71 | 175% ! | ok |
| accel | gemv.n4096@host | f32 | n=4096 | 1.174 ms | 28.58 | 57.19 | 74% | ok |
| accel | lu.n256@host | f32 | 256x256 | 0.223 ms | 50.05 | 2.35 | 46% | ok |
| accel | lu.n512@host | f32 | 512x512 | 1.381 ms | 64.79 | 1.52 | 59% | ok |
| accel | lu.n1024@host | f32 | 1024x1024 | 7.853 ms | 91.16 | 1.07 | 83% | ok |
| accel | lu.n2048@host | f32 | 2048x2048 | 64.635 ms | 88.60 | 0.52 | 81% | ok |
| accel | cholesky.n256@host | f32 | 256x256 | 0.124 ms | 45.05 | 4.22 | 41% | ok |
| accel | cholesky.n512@host | f32 | 512x512 | 0.948 ms | 47.19 | 2.21 | 43% | ok |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 4.765 ms | 75.11 | 1.76 | 68% | ok |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 29.651 ms | 96.57 | 1.13 | 88% | ok |
| accel | gemm.n256@device | f32 | 256x256x256 | 0.277 ms | 121.19 | 2.84 | n/a | ok |
| accel | gemm.n512@device | f32 | 512x512x512 | 0.357 ms | 752.09 | 8.81 | n/a | ok |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 1.048 ms | 2048.47 | 12.00 | n/a | ok |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 6.367 ms | 2698.36 | 7.91 | n/a | ok |
| accel | gemv.n1024@device | f32 | n=1024 | 0.283 ms | 7.40 | 14.83 | n/a | ok |
| accel | gemv.n2048@device | f32 | n=2048 | 0.396 ms | 21.18 | 42.40 | n/a | ok |
| accel | gemv.n4096@device | f32 | n=4096 | 0.953 ms | 35.19 | 70.42 | n/a | ok |
| accel | lu.n256@device | f32 | 256x256 | 3.850 ms | 2.90 | 0.14 | n/a | ok |
| accel | lu.n512@device | f32 | 512x512 | 7.485 ms | 11.95 | 0.28 | n/a | ok |
| accel | lu.n1024@device | f32 | 1024x1024 | 14.946 ms | 47.90 | 0.56 | n/a | ok |
| accel | lu.n2048@device | f32 | 2048x2048 | 38.574 ms | 148.46 | 0.87 | n/a | ok |
| accel | cholesky.n256@device | f32 | 256x256 | 5.440 ms | 1.03 | 0.10 | n/a | ok |
| accel | cholesky.n512@device | f32 | 512x512 | 24.308 ms | 1.84 | 0.09 | n/a | ok |
| accel | cholesky.n1024@device | f32 | 1024x1024 | 110.793 ms | 3.23 | 0.08 | n/a | ok |
| accel | cholesky.n2048@device | f32 | 2048x2048 | 483.625 ms | 5.92 | 0.07 | n/a | ok |
| accel | gemm.n256@shared | f32 | 256x256x256 | 0.245 ms | 137.10 | 3.21 | n/a | ok |
| accel | gemm.n512@shared | f32 | 512x512x512 | 0.356 ms | 754.56 | 8.84 | n/a | ok |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 1.051 ms | 2043.92 | 11.98 | n/a | ok |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 6.363 ms | 2699.79 | 7.91 | n/a | ok |
| accel | gemv.n1024@shared | f32 | n=1024 | 0.282 ms | 7.44 | 14.90 | n/a | ok |
| accel | gemv.n2048@shared | f32 | n=2048 | 0.391 ms | 21.43 | 42.90 | n/a | ok |
| accel | gemv.n4096@shared | f32 | n=4096 | 0.960 ms | 34.96 | 69.95 | n/a | ok |
| accel | lu.n256@shared | f32 | 256x256 | 3.711 ms | 3.01 | 0.14 | n/a | ok |
| accel | lu.n512@shared | f32 | 512x512 | 7.347 ms | 12.18 | 0.29 | n/a | ok |
| accel | lu.n1024@shared | f32 | 1024x1024 | 15.059 ms | 47.53 | 0.56 | n/a | ok |
| accel | lu.n2048@shared | f32 | 2048x2048 | 39.447 ms | 145.17 | 0.85 | n/a | ok |
| accel | cholesky.n256@shared | f32 | 256x256 | 5.390 ms | 1.04 | 0.10 | n/a | ok |
| accel | cholesky.n512@shared | f32 | 512x512 | 24.055 ms | 1.86 | 0.09 | n/a | ok |
| accel | cholesky.n1024@shared | f32 | 1024x1024 | 110.413 ms | 3.24 | 0.08 | n/a | ok |
| accel | cholesky.n2048@shared | f32 | 2048x2048 | 484.576 ms | 5.91 | 0.07 | n/a | ok |
| accel | gemm.n256@copy | f32 | 256x256x256 | 0.976 ms | 34.40 | 0.81 | n/a | ok |
| accel | gemm.n512@copy | f32 | 512x512x512 | 1.207 ms | 222.43 | 2.61 | n/a | ok |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 3.093 ms | 694.23 | 4.07 | n/a | ok |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 13.457 ms | 1276.67 | 3.74 | n/a | ok |
| accel | gemv.n1024@copy | f32 | n=1024 | 1.150 ms | 1.82 | 3.65 | n/a | ok |
| accel | gemv.n2048@copy | f32 | n=2048 | 2.901 ms | 2.89 | 5.79 | n/a | ok |
| accel | gemv.n4096@copy | f32 | n=4096 | 10.695 ms | 3.14 | 6.28 | n/a | ok |
| accel | lu.n256@copy | f32 | 256x256 | 4.448 ms | 2.51 | 0.12 | n/a | ok |
| accel | lu.n512@copy | f32 | 512x512 | 8.216 ms | 10.89 | 0.26 | n/a | ok |
| accel | lu.n1024@copy | f32 | 1024x1024 | 16.388 ms | 43.68 | 0.51 | n/a | ok |
| accel | lu.n2048@copy | f32 | 2048x2048 | 43.573 ms | 131.43 | 0.77 | n/a | ok |
| accel | cholesky.n256@copy | f32 | 256x256 | 6.075 ms | 0.92 | 0.09 | n/a | ok |
| accel | cholesky.n512@copy | f32 | 512x512 | 25.142 ms | 1.78 | 0.08 | n/a | ok |
| accel | cholesky.n1024@copy | f32 | 1024x1024 | 112.216 ms | 3.19 | 0.07 | n/a | ok |
| accel | cholesky.n2048@copy | f32 | 2048x2048 | 489.476 ms | 5.85 | 0.07 | n/a | ok |
| accel | gemm.n256@host | f64 | 256x256x256 | 0.099 ms | 339.22 | 15.90 | 617% | ok |
| accel | gemm.n512@host | f64 | 512x512x512 | 0.756 ms | 355.17 | 8.32 | 646% | ok |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 7.244 ms | 296.44 | 3.47 | 539% | ok |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 69.583 ms | 246.90 | 1.45 | 449% | ok |
| accel | gemv.n1024@host | f64 | n=1024 | 0.027 ms | 78.40 | 314.21 | 408%\* | ok |
| accel | gemv.n2048@host | f64 | n=2048 | 0.451 ms | 18.60 | 74.49 | 97% | ok |
| accel | gemv.n4096@host | f64 | n=4096 | 2.219 ms | 15.12 | 60.53 | 79% | ok |
| accel | lu.n256@host | f64 | 256x256 | 0.377 ms | 29.66 | 2.78 | 54% | ok |
| accel | lu.n512@host | f64 | 512x512 | 1.995 ms | 44.86 | 2.10 | 82% | ok |
| accel | lu.n1024@host | f64 | 1024x1024 | 10.790 ms | 66.34 | 1.55 | 121% | ok |
| accel | lu.n2048@host | f64 | 2048x2048 | 83.605 ms | 68.50 | 0.80 | 125% | ok |
| accel | cholesky.n256@host | f64 | 256x256 | 0.248 ms | 22.53 | 4.22 | 41% | ok |
| accel | cholesky.n512@host | f64 | 512x512 | 1.298 ms | 34.46 | 3.23 | 63% | ok |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 7.707 ms | 46.44 | 2.18 | 84% | ok |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 52.489 ms | 54.55 | 1.28 | 99% | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

Skipped in this build:

- metal does not compute in f64: `accel/gemm.n256@device/f64`, `accel/gemm.n512@device/f64`, `accel/gemm.n1024@device/f64`, `accel/gemm.n2048@device/f64`, `accel/gemv.n1024@device/f64`, `accel/gemv.n2048@device/f64`, `accel/gemv.n4096@device/f64`, `accel/lu.n256@device/f64`, `accel/lu.n512@device/f64`, `accel/lu.n1024@device/f64`, `accel/lu.n2048@device/f64`, `accel/cholesky.n256@device/f64`, `accel/cholesky.n512@device/f64`, `accel/cholesky.n1024@device/f64`, `accel/cholesky.n2048@device/f64`, `accel/gemm.n256@shared/f64`, `accel/gemm.n512@shared/f64`, `accel/gemm.n1024@shared/f64`, `accel/gemm.n2048@shared/f64`, `accel/gemv.n1024@shared/f64`, `accel/gemv.n2048@shared/f64`, `accel/gemv.n4096@shared/f64`, `accel/lu.n256@shared/f64`, `accel/lu.n512@shared/f64`, `accel/lu.n1024@shared/f64`, `accel/lu.n2048@shared/f64`, `accel/cholesky.n256@shared/f64`, `accel/cholesky.n512@shared/f64`, `accel/cholesky.n1024@shared/f64`, `accel/cholesky.n2048@shared/f64`, `accel/gemm.n256@copy/f64`, `accel/gemm.n512@copy/f64`, `accel/gemm.n1024@copy/f64`, `accel/gemm.n2048@copy/f64`, `accel/gemv.n1024@copy/f64`, `accel/gemv.n2048@copy/f64`, `accel/gemv.n4096@copy/f64`, `accel/lu.n256@copy/f64`, `accel/lu.n512@copy/f64`, `accel/lu.n1024@copy/f64`, `accel/lu.n2048@copy/f64`, `accel/cholesky.n256@copy/f64`, `accel/cholesky.n512@copy/f64`, `accel/cholesky.n1024@copy/f64`, `accel/cholesky.n2048@copy/f64`

