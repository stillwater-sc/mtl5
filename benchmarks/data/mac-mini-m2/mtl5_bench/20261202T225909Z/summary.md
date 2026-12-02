# mtl5_bench platform characterization

Class `medium`, variants metal, threads 1,8, CPUs unpinned, clock policy not applied, 2026-12-02T22:59:09Z.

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

## mac-mini-m2 -- metal, 8 threads, class medium

| | |
|---|---|
| CPU | Apple M2 (aarch64, 8 logical cores) |
| OS | macOS 26.4.1 |
| compiler | Apple Clang 21.0.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `3ebe7cdbe9e1` |
| FMA peak (ceiling) | f64 269.4 GFLOP/s, f32 544.4 GFLOP/s |
| ... hardware, NEON | f64 269.4, f32 544.4 GFLOP/s |
| ... this build, scalar | f64 136.6, f32 137.0 GFLOP/s |
| bandwidth | read 62.1, update 75.6, triad 60.7 GB/s (ceiling 75.6) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| accel | 75 | 26% | 419% | 0 | 13% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| accel | gemm.n256@host | f32 | 256x256x256 | 0.031 ms | 1069.46 | 25.07 | 196% | ok | 1.0x (12%) |
| accel | gemm.n512@host | f32 | 512x512x512 | 0.196 ms | 1371.32 | 16.07 | 252% | ok | 1.0x (12%) |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 1.544 ms | 1391.27 | 8.15 | 256% | ok | 1.0x (13%) |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 14.714 ms | 1167.57 | 3.42 | 214% | ok | 1.0x (12%) |
| accel | gemv.n1024@host | f32 | n=1024 | 0.018 ms | 118.99 | 238.44 | 315%\* | ok | 1.0x (13%) |
| accel | gemv.n2048@host | f32 | n=2048 | 0.140 ms | 59.81 | 119.74 | 158% ! | ok | 0.9x (11%) |
| accel | gemv.n4096@host | f32 | n=4096 | 1.164 ms | 28.81 | 57.66 | 76% | ok | 1.0x (13%) |
| accel | lu.n256@host | f32 | 256x256 | 0.223 ms | 50.12 | 2.35 | 9% | ok | 1.0x (13%) |
| accel | lu.n512@host | f32 | 512x512 | 1.381 ms | 64.78 | 1.52 | 12% | ok | 1.0x (12%) |
| accel | lu.n1024@host | f32 | 1024x1024 | 7.842 ms | 91.28 | 1.07 | 17% | ok | 1.0x (13%) |
| accel | lu.n2048@host | f32 | 2048x2048 | 64.348 ms | 88.99 | 0.52 | 16% | ok | 1.0x (13%) |
| accel | cholesky.n256@host | f32 | 256x256 | 0.124 ms | 45.07 | 4.23 | 8% | ok | 1.0x (13%) |
| accel | cholesky.n512@host | f32 | 512x512 | 0.947 ms | 47.25 | 2.21 | 9% | ok | 1.0x (13%) |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 4.792 ms | 74.68 | 1.75 | 14% | ok | 1.0x (12%) |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 29.913 ms | 95.72 | 1.12 | 18% | ok | 1.0x (12%) |
| accel | gemm.n256@device | f32 | 256x256x256 | 0.256 ms | 131.05 | 3.07 | n/a | ok | 1.1x (14%) |
| accel | gemm.n512@device | f32 | 512x512x512 | 0.361 ms | 742.56 | 8.70 | n/a | ok | 1.0x (12%) |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 1.052 ms | 2041.98 | 11.96 | n/a | ok | 1.0x (12%) |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 6.362 ms | 2700.25 | 7.91 | n/a | ok | 1.0x (13%) |
| accel | gemv.n1024@device | f32 | n=1024 | 0.285 ms | 7.37 | 14.76 | n/a | ok | 1.0x (12%) |
| accel | gemv.n2048@device | f32 | n=2048 | 0.399 ms | 21.04 | 42.13 | n/a | ok | 1.0x (12%) |
| accel | gemv.n4096@device | f32 | n=4096 | 0.958 ms | 35.04 | 70.11 | n/a | ok | 1.0x (12%) |
| accel | lu.n256@device | f32 | 256x256 | 3.925 ms | 2.85 | 0.13 | n/a | ok | 1.0x (12%) |
| accel | lu.n512@device | f32 | 512x512 | 7.457 ms | 12.00 | 0.28 | n/a | ok | 1.0x (13%) |
| accel | lu.n1024@device | f32 | 1024x1024 | 15.085 ms | 47.45 | 0.56 | n/a | ok | 1.0x (12%) |
| accel | lu.n2048@device | f32 | 2048x2048 | 38.975 ms | 146.93 | 0.86 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n256@device | f32 | 256x256 | 5.576 ms | 1.00 | 0.09 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n512@device | f32 | 512x512 | 24.389 ms | 1.83 | 0.09 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n1024@device | f32 | 1024x1024 | 110.665 ms | 3.23 | 0.08 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n2048@device | f32 | 2048x2048 | 482.325 ms | 5.94 | 0.07 | n/a | ok | 1.0x (13%) |
| accel | gemm.n256@shared | f32 | 256x256x256 | 0.219 ms | 153.22 | 3.59 | n/a | ok | 1.1x (14%) |
| accel | gemm.n512@shared | f32 | 512x512x512 | 0.339 ms | 791.07 | 9.27 | n/a | ok | 1.0x (13%) |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 1.031 ms | 2082.91 | 12.20 | n/a | ok | 1.0x (13%) |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 6.375 ms | 2694.86 | 7.90 | n/a | ok | 1.0x (12%) |
| accel | gemv.n1024@shared | f32 | n=1024 | 0.288 ms | 7.29 | 14.61 | n/a | ok | 1.0x (12%) |
| accel | gemv.n2048@shared | f32 | n=2048 | 0.394 ms | 21.32 | 42.67 | n/a | ok | 1.0x (12%) |
| accel | gemv.n4096@shared | f32 | n=4096 | 0.952 ms | 35.26 | 70.56 | n/a | ok | 1.0x (13%) |
| accel | lu.n256@shared | f32 | 256x256 | 3.712 ms | 3.01 | 0.14 | n/a | ok | 1.0x (12%) |
| accel | lu.n512@shared | f32 | 512x512 | 7.339 ms | 12.19 | 0.29 | n/a | ok | 1.0x (13%) |
| accel | lu.n1024@shared | f32 | 1024x1024 | 15.077 ms | 47.48 | 0.56 | n/a | ok | 1.0x (12%) |
| accel | lu.n2048@shared | f32 | 2048x2048 | 39.428 ms | 145.24 | 0.85 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n256@shared | f32 | 256x256 | 5.386 ms | 1.04 | 0.10 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n512@shared | f32 | 512x512 | 24.206 ms | 1.85 | 0.09 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n1024@shared | f32 | 1024x1024 | 110.900 ms | 3.23 | 0.08 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n2048@shared | f32 | 2048x2048 | 484.706 ms | 5.91 | 0.07 | n/a | ok | 1.0x (12%) |
| accel | gemm.n256@copy | f32 | 256x256x256 | 0.990 ms | 33.91 | 0.79 | n/a | ok | 1.0x (12%) |
| accel | gemm.n512@copy | f32 | 512x512x512 | 1.464 ms | 183.32 | 2.15 | n/a | ok | 0.8x (10%) |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 3.099 ms | 693.01 | 4.06 | n/a | ok | 1.0x (12%) |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 13.093 ms | 1312.16 | 3.84 | n/a | ok | 1.0x (13%) |
| accel | gemv.n1024@copy | f32 | n=1024 | 1.214 ms | 1.73 | 3.46 | n/a | ok | 0.9x (12%) |
| accel | gemv.n2048@copy | f32 | n=2048 | 2.890 ms | 2.90 | 5.81 | n/a | ok | 1.0x (13%) |
| accel | gemv.n4096@copy | f32 | n=4096 | 11.570 ms | 2.90 | 5.80 | n/a | ok | 0.9x (12%) |
| accel | lu.n256@copy | f32 | 256x256 | 4.402 ms | 2.54 | 0.12 | n/a | ok | 1.0x (13%) |
| accel | lu.n512@copy | f32 | 512x512 | 8.126 ms | 11.01 | 0.26 | n/a | ok | 1.0x (13%) |
| accel | lu.n1024@copy | f32 | 1024x1024 | 16.197 ms | 44.20 | 0.52 | n/a | ok | 1.0x (13%) |
| accel | lu.n2048@copy | f32 | 2048x2048 | 43.151 ms | 132.71 | 0.78 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n256@copy | f32 | 256x256 | 6.040 ms | 0.93 | 0.09 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n512@copy | f32 | 512x512 | 24.764 ms | 1.81 | 0.08 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n1024@copy | f32 | 1024x1024 | 110.720 ms | 3.23 | 0.08 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n2048@copy | f32 | 2048x2048 | 488.184 ms | 5.87 | 0.07 | n/a | ok | 1.0x (13%) |
| accel | gemm.n256@host | f64 | 256x256x256 | 0.099 ms | 339.36 | 15.91 | 126% | ok | 1.0x (13%) |
| accel | gemm.n512@host | f64 | 512x512x512 | 0.757 ms | 354.72 | 8.31 | 132% | ok | 1.0x (12%) |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 6.729 ms | 319.14 | 3.74 | 118% | ok | 1.1x (13%) |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 68.694 ms | 250.09 | 1.47 | 93% | ok | 1.0x (13%) |
| accel | gemv.n1024@host | f64 | n=1024 | 0.027 ms | 79.02 | 316.68 | 419%\* | ok | 1.0x (13%) |
| accel | gemv.n2048@host | f64 | n=2048 | 0.462 ms | 18.16 | 72.69 | 96% | ok | 1.0x (12%) |
| accel | gemv.n4096@host | f64 | n=4096 | 2.358 ms | 14.23 | 56.95 | 75% | ok | 0.9x (12%) |
| accel | lu.n256@host | f64 | 256x256 | 0.381 ms | 29.35 | 2.75 | 11% | ok | 1.0x (12%) |
| accel | lu.n512@host | f64 | 512x512 | 1.975 ms | 45.29 | 2.12 | 17% | ok | 1.0x (13%) |
| accel | lu.n1024@host | f64 | 1024x1024 | 10.855 ms | 65.95 | 1.55 | 24% | ok | 1.0x (12%) |
| accel | lu.n2048@host | f64 | 2048x2048 | 83.263 ms | 68.78 | 0.81 | 26% | ok | 1.0x (13%) |
| accel | cholesky.n256@host | f64 | 256x256 | 0.253 ms | 22.14 | 4.15 | 8% | ok | 1.0x (12%) |
| accel | cholesky.n512@host | f64 | 512x512 | 1.281 ms | 34.92 | 3.27 | 13% | ok | 1.0x (13%) |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 7.797 ms | 45.91 | 2.15 | 17% | ok | 1.0x (12%) |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 52.238 ms | 54.81 | 1.28 | 20% | ok | 1.0x (13%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

Skipped in this build:

- metal does not compute in f64: `accel/gemm.n256@device/f64`, `accel/gemm.n512@device/f64`, `accel/gemm.n1024@device/f64`, `accel/gemm.n2048@device/f64`, `accel/gemv.n1024@device/f64`, `accel/gemv.n2048@device/f64`, `accel/gemv.n4096@device/f64`, `accel/lu.n256@device/f64`, `accel/lu.n512@device/f64`, `accel/lu.n1024@device/f64`, `accel/lu.n2048@device/f64`, `accel/cholesky.n256@device/f64`, `accel/cholesky.n512@device/f64`, `accel/cholesky.n1024@device/f64`, `accel/cholesky.n2048@device/f64`, `accel/gemm.n256@shared/f64`, `accel/gemm.n512@shared/f64`, `accel/gemm.n1024@shared/f64`, `accel/gemm.n2048@shared/f64`, `accel/gemv.n1024@shared/f64`, `accel/gemv.n2048@shared/f64`, `accel/gemv.n4096@shared/f64`, `accel/lu.n256@shared/f64`, `accel/lu.n512@shared/f64`, `accel/lu.n1024@shared/f64`, `accel/lu.n2048@shared/f64`, `accel/cholesky.n256@shared/f64`, `accel/cholesky.n512@shared/f64`, `accel/cholesky.n1024@shared/f64`, `accel/cholesky.n2048@shared/f64`, `accel/gemm.n256@copy/f64`, `accel/gemm.n512@copy/f64`, `accel/gemm.n1024@copy/f64`, `accel/gemm.n2048@copy/f64`, `accel/gemv.n1024@copy/f64`, `accel/gemv.n2048@copy/f64`, `accel/gemv.n4096@copy/f64`, `accel/lu.n256@copy/f64`, `accel/lu.n512@copy/f64`, `accel/lu.n1024@copy/f64`, `accel/lu.n2048@copy/f64`, `accel/cholesky.n256@copy/f64`, `accel/cholesky.n512@copy/f64`, `accel/cholesky.n1024@copy/f64`, `accel/cholesky.n2048@copy/f64`

