# mtl5_bench platform characterization

Class `medium`, variants metal, threads 1,8, CPUs unpinned, clock policy not applied (macOS manages clocks), 2026-12-04T23:18:36Z.

## mac-mini-m2 -- metal, 1 thread, class medium

| | |
|---|---|
| CPU | Apple M2 (aarch64, 8 logical cores) |
| OS | macOS 26.4.1 |
| compiler | Apple Clang 21.0.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `00be0014881c` |
| FMA peak (ceiling) | f64 55.2 GFLOP/s, f32 110.7 GFLOP/s |
| ... hardware, NEON | f64 55.2, f32 110.7 GFLOP/s |
| ... this build, scalar | f64 27.5, f32 27.6 GFLOP/s |
| bandwidth | read 36.9, update 77.2, triad 73.3 GB/s (ceiling 77.2) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| accel | 75 | 290% | 1258% | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| accel | gemm.n256@host | f32 | 256x256x256 | 0.031 ms | 1088.23 | 25.51 | 983% | ok |
| accel | gemm.n512@host | f32 | 512x512x512 | 0.196 ms | 1371.32 | 16.07 | 1238% | ok |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 1.542 ms | 1392.47 | 8.16 | 1258% | ok |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 16.470 ms | 1043.10 | 3.06 | 942% | ok |
| accel | gemv.n1024@host | f32 | n=1024 | 0.018 ms | 118.99 | 238.44 | 309%\* | ok |
| accel | gemv.n2048@host | f32 | n=2048 | 0.137 ms | 61.27 | 122.66 | 159% ! | ok |
| accel | gemv.n4096@host | f32 | n=4096 | 1.177 ms | 28.50 | 57.03 | 74% | ok |
| accel | lu.n256@host | f32 | 256x256 | 0.166 ms | 67.56 | 3.17 | 61% | ok |
| accel | lu.n512@host | f32 | 512x512 | 0.690 ms | 129.66 | 3.04 | 117% | ok |
| accel | lu.n1024@host | f32 | 1024x1024 | 4.386 ms | 163.22 | 1.91 | 147% | ok |
| accel | lu.n2048@host | f32 | 2048x2048 | 43.249 ms | 132.41 | 0.78 | 120% | ok |
| accel | cholesky.n256@host | f32 | 256x256 | 0.027 ms | 206.48 | 19.36 | 186% | ok |
| accel | cholesky.n512@host | f32 | 512x512 | 0.103 ms | 436.30 | 20.45 | 394% | ok |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 1.114 ms | 321.31 | 7.53 | 290% | ok |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 4.969 ms | 576.28 | 6.75 | 520% | ok |
| accel | gemm.n256@device | f32 | 256x256x256 | 0.249 ms | 135.03 | 3.16 | n/a | ok |
| accel | gemm.n512@device | f32 | 512x512x512 | 0.336 ms | 800.01 | 9.38 | n/a | ok |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 1.052 ms | 2041.82 | 11.96 | n/a | ok |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 6.370 ms | 2697.21 | 7.90 | n/a | ok |
| accel | gemv.n1024@device | f32 | n=1024 | 0.284 ms | 7.39 | 14.81 | n/a | ok |
| accel | gemv.n2048@device | f32 | n=2048 | 0.396 ms | 21.19 | 42.42 | n/a | ok |
| accel | gemv.n4096@device | f32 | n=4096 | 0.962 ms | 34.89 | 69.81 | n/a | ok |
| accel | lu.n256@device | f32 | 256x256 | 3.864 ms | 2.89 | 0.14 | n/a | ok |
| accel | lu.n512@device | f32 | 512x512 | 7.524 ms | 11.89 | 0.28 | n/a | ok |
| accel | lu.n1024@device | f32 | 1024x1024 | 15.026 ms | 47.64 | 0.56 | n/a | ok |
| accel | lu.n2048@device | f32 | 2048x2048 | 38.605 ms | 148.34 | 0.87 | n/a | ok |
| accel | cholesky.n256@device | f32 | 256x256 | 0.338 ms | 16.55 | 1.55 | n/a | ok |
| accel | cholesky.n512@device | f32 | 512x512 | 0.586 ms | 76.33 | 3.58 | n/a | ok |
| accel | cholesky.n1024@device | f32 | 1024x1024 | 2.387 ms | 149.97 | 3.52 | n/a | ok |
| accel | cholesky.n2048@device | f32 | 2048x2048 | 9.639 ms | 297.07 | 3.48 | n/a | ok |
| accel | gemm.n256@shared | f32 | 256x256x256 | 0.243 ms | 137.85 | 3.23 | n/a | ok |
| accel | gemm.n512@shared | f32 | 512x512x512 | 0.364 ms | 737.37 | 8.64 | n/a | ok |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 1.045 ms | 2055.01 | 12.04 | n/a | ok |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 6.351 ms | 2705.26 | 7.93 | n/a | ok |
| accel | gemv.n1024@shared | f32 | n=1024 | 0.282 ms | 7.43 | 14.89 | n/a | ok |
| accel | gemv.n2048@shared | f32 | n=2048 | 0.396 ms | 21.20 | 42.45 | n/a | ok |
| accel | gemv.n4096@shared | f32 | n=4096 | 0.951 ms | 35.29 | 70.62 | n/a | ok |
| accel | lu.n256@shared | f32 | 256x256 | 3.713 ms | 3.01 | 0.14 | n/a | ok |
| accel | lu.n512@shared | f32 | 512x512 | 7.341 ms | 12.19 | 0.29 | n/a | ok |
| accel | lu.n1024@shared | f32 | 1024x1024 | 15.100 ms | 47.41 | 0.56 | n/a | ok |
| accel | lu.n2048@shared | f32 | 2048x2048 | 39.671 ms | 144.35 | 0.85 | n/a | ok |
| accel | cholesky.n256@shared | f32 | 256x256 | 0.038 ms | 146.69 | 13.75 | n/a | ok |
| accel | cholesky.n512@shared | f32 | 512x512 | 0.145 ms | 308.28 | 14.45 | n/a | ok |
| accel | cholesky.n1024@shared | f32 | 1024x1024 | 1.294 ms | 276.54 | 6.48 | n/a | ok |
| accel | cholesky.n2048@shared | f32 | 2048x2048 | 5.752 ms | 497.82 | 5.83 | n/a | ok |
| accel | gemm.n256@copy | f32 | 256x256x256 | 0.838 ms | 40.04 | 0.94 | n/a | ok |
| accel | gemm.n512@copy | f32 | 512x512x512 | 1.121 ms | 239.52 | 2.81 | n/a | ok |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 3.012 ms | 712.87 | 4.18 | n/a | ok |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 13.288 ms | 1292.87 | 3.79 | n/a | ok |
| accel | gemv.n1024@copy | f32 | n=1024 | 1.220 ms | 1.72 | 3.44 | n/a | ok |
| accel | gemv.n2048@copy | f32 | n=2048 | 2.938 ms | 2.86 | 5.72 | n/a | ok |
| accel | gemv.n4096@copy | f32 | n=4096 | 11.040 ms | 3.04 | 6.08 | n/a | ok |
| accel | lu.n256@copy | f32 | 256x256 | 4.448 ms | 2.51 | 0.12 | n/a | ok |
| accel | lu.n512@copy | f32 | 512x512 | 8.302 ms | 10.78 | 0.25 | n/a | ok |
| accel | lu.n1024@copy | f32 | 1024x1024 | 16.475 ms | 43.45 | 0.51 | n/a | ok |
| accel | lu.n2048@copy | f32 | 2048x2048 | 43.568 ms | 131.44 | 0.77 | n/a | ok |
| accel | cholesky.n256@copy | f32 | 256x256 | 0.723 ms | 7.73 | 0.72 | n/a | ok |
| accel | cholesky.n512@copy | f32 | 512x512 | 1.163 ms | 38.46 | 1.80 | n/a | ok |
| accel | cholesky.n1024@copy | f32 | 1024x1024 | 3.794 ms | 94.33 | 2.21 | n/a | ok |
| accel | cholesky.n2048@copy | f32 | 2048x2048 | 14.321 ms | 199.94 | 2.34 | n/a | ok |
| accel | gemm.n256@host | f64 | 256x256x256 | 0.099 ms | 339.22 | 15.90 | 615% | ok |
| accel | gemm.n512@host | f64 | 512x512x512 | 0.756 ms | 355.21 | 8.33 | 644% | ok |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 7.122 ms | 301.53 | 3.53 | 546% | ok |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 68.082 ms | 252.34 | 1.48 | 457% | ok |
| accel | gemv.n1024@host | f64 | n=1024 | 0.026 ms | 79.64 | 319.18 | 414%\* | ok |
| accel | gemv.n2048@host | f64 | n=2048 | 0.453 ms | 18.50 | 74.07 | 96% | ok |
| accel | gemv.n4096@host | f64 | n=4096 | 2.252 ms | 14.90 | 59.63 | 77% | ok |
| accel | lu.n256@host | f64 | 256x256 | 0.218 ms | 51.37 | 4.82 | 93% | ok |
| accel | lu.n512@host | f64 | 512x512 | 1.121 ms | 79.79 | 3.74 | 145% | ok |
| accel | lu.n1024@host | f64 | 1024x1024 | 6.445 ms | 111.07 | 2.60 | 201% | ok |
| accel | lu.n2048@host | f64 | 2048x2048 | 56.143 ms | 102.00 | 1.20 | 185% | ok |
| accel | cholesky.n256@host | f64 | 256x256 | 0.051 ms | 108.68 | 20.38 | 197% | ok |
| accel | cholesky.n512@host | f64 | 512x512 | 0.262 ms | 171.01 | 16.03 | 310% | ok |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 2.445 ms | 146.38 | 6.86 | 265% | ok |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 15.694 ms | 182.45 | 4.28 | 331% | ok |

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
| commit | `00be0014881c` |
| FMA peak (ceiling) | f64 271.5 GFLOP/s, f32 543.9 GFLOP/s |
| ... hardware, NEON | f64 271.5, f32 543.9 GFLOP/s |
| ... this build, scalar | f64 137.2, f32 136.7 GFLOP/s |
| bandwidth | read 62.4, update 76.1, triad 60.7 GB/s (ceiling 76.1) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| accel | 75 | 76% | 408% | 0 | 13% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| accel | gemm.n256@host | f32 | 256x256x256 | 0.031 ms | 1078.05 | 25.27 | 198% | ok | 1.0x (12%) |
| accel | gemm.n512@host | f32 | 512x512x512 | 0.196 ms | 1370.44 | 16.06 | 252% | ok | 1.0x (12%) |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 1.544 ms | 1391.08 | 8.15 | 256% | ok | 1.0x (12%) |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 14.937 ms | 1150.13 | 3.37 | 211% | ok | 1.1x (14%) |
| accel | gemv.n1024@host | f32 | n=1024 | 0.018 ms | 118.15 | 236.76 | 311%\* | ok | 1.0x (12%) |
| accel | gemv.n2048@host | f32 | n=2048 | 0.136 ms | 61.49 | 123.11 | 162% ! | ok | 1.0x (13%) |
| accel | gemv.n4096@host | f32 | n=4096 | 1.158 ms | 28.98 | 57.99 | 76% | ok | 1.0x (13%) |
| accel | lu.n256@host | f32 | 256x256 | 0.166 ms | 67.56 | 3.17 | 12% | ok | 1.0x (12%) |
| accel | lu.n512@host | f32 | 512x512 | 0.688 ms | 129.98 | 3.05 | 24% | ok | 1.0x (13%) |
| accel | lu.n1024@host | f32 | 1024x1024 | 4.366 ms | 163.97 | 1.92 | 30% | ok | 1.0x (13%) |
| accel | lu.n2048@host | f32 | 2048x2048 | 43.411 ms | 131.92 | 0.77 | 24% | ok | 1.0x (12%) |
| accel | cholesky.n256@host | f32 | 256x256 | 0.027 ms | 206.17 | 19.33 | 38% | ok | 1.0x (12%) |
| accel | cholesky.n512@host | f32 | 512x512 | 0.102 ms | 436.48 | 20.46 | 80% | ok | 1.0x (13%) |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 1.129 ms | 317.07 | 7.43 | 58% | ok | 1.0x (12%) |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 5.001 ms | 572.55 | 6.71 | 105% | ok | 1.0x (12%) |
| accel | gemm.n256@device | f32 | 256x256x256 | 0.223 ms | 150.27 | 3.52 | n/a | ok | 1.1x (14%) |
| accel | gemm.n512@device | f32 | 512x512x512 | 0.339 ms | 792.04 | 9.28 | n/a | ok | 1.0x (12%) |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 1.021 ms | 2103.49 | 12.33 | n/a | ok | 1.0x (13%) |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 6.322 ms | 2717.40 | 7.96 | n/a | ok | 1.0x (13%) |
| accel | gemv.n1024@device | f32 | n=1024 | 0.217 ms | 9.67 | 19.37 | n/a | ok | 1.3x (16%) |
| accel | gemv.n2048@device | f32 | n=2048 | 0.382 ms | 21.93 | 43.90 | n/a | ok | 1.0x (13%) |
| accel | gemv.n4096@device | f32 | n=4096 | 0.950 ms | 35.33 | 70.69 | n/a | ok | 1.0x (13%) |
| accel | lu.n256@device | f32 | 256x256 | 3.785 ms | 2.95 | 0.14 | n/a | ok | 1.0x (13%) |
| accel | lu.n512@device | f32 | 512x512 | 7.513 ms | 11.91 | 0.28 | n/a | ok | 1.0x (13%) |
| accel | lu.n1024@device | f32 | 1024x1024 | 15.083 ms | 47.46 | 0.56 | n/a | ok | 1.0x (12%) |
| accel | lu.n2048@device | f32 | 2048x2048 | 38.696 ms | 147.99 | 0.87 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n256@device | f32 | 256x256 | 0.350 ms | 15.99 | 1.50 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n512@device | f32 | 512x512 | 0.618 ms | 72.38 | 3.39 | n/a | ok | 0.9x (12%) |
| accel | cholesky.n1024@device | f32 | 1024x1024 | 2.416 ms | 148.17 | 3.47 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n2048@device | f32 | 2048x2048 | 9.550 ms | 299.83 | 3.51 | n/a | ok | 1.0x (13%) |
| accel | gemm.n256@shared | f32 | 256x256x256 | 0.220 ms | 152.61 | 3.58 | n/a | ok | 1.1x (14%) |
| accel | gemm.n512@shared | f32 | 512x512x512 | 0.355 ms | 755.98 | 8.86 | n/a | ok | 1.0x (13%) |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 1.044 ms | 2056.73 | 12.05 | n/a | ok | 1.0x (13%) |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 6.367 ms | 2698.21 | 7.90 | n/a | ok | 1.0x (12%) |
| accel | gemv.n1024@shared | f32 | n=1024 | 0.283 ms | 7.40 | 14.84 | n/a | ok | 1.0x (12%) |
| accel | gemv.n2048@shared | f32 | n=2048 | 0.397 ms | 21.15 | 42.35 | n/a | ok | 1.0x (12%) |
| accel | gemv.n4096@shared | f32 | n=4096 | 0.957 ms | 35.05 | 70.12 | n/a | ok | 1.0x (12%) |
| accel | lu.n256@shared | f32 | 256x256 | 3.712 ms | 3.01 | 0.14 | n/a | ok | 1.0x (13%) |
| accel | lu.n512@shared | f32 | 512x512 | 7.275 ms | 12.30 | 0.29 | n/a | ok | 1.0x (13%) |
| accel | lu.n1024@shared | f32 | 1024x1024 | 14.960 ms | 47.85 | 0.56 | n/a | ok | 1.0x (13%) |
| accel | lu.n2048@shared | f32 | 2048x2048 | 39.403 ms | 145.33 | 0.85 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n256@shared | f32 | 256x256 | 0.038 ms | 145.73 | 13.66 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n512@shared | f32 | 512x512 | 0.146 ms | 305.91 | 14.34 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n1024@shared | f32 | 1024x1024 | 1.294 ms | 276.60 | 6.48 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n2048@shared | f32 | 2048x2048 | 5.679 ms | 504.23 | 5.91 | n/a | ok | 1.0x (13%) |
| accel | gemm.n256@copy | f32 | 256x256x256 | 0.997 ms | 33.65 | 0.79 | n/a | ok | 0.8x (11%) |
| accel | gemm.n512@copy | f32 | 512x512x512 | 1.190 ms | 225.49 | 2.64 | n/a | ok | 0.9x (12%) |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 3.088 ms | 695.42 | 4.07 | n/a | ok | 1.0x (12%) |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 13.278 ms | 1293.86 | 3.79 | n/a | ok | 1.0x (13%) |
| accel | gemv.n1024@copy | f32 | n=1024 | 1.210 ms | 1.73 | 3.47 | n/a | ok | 1.0x (13%) |
| accel | gemv.n2048@copy | f32 | n=2048 | 2.901 ms | 2.89 | 5.79 | n/a | ok | 1.0x (13%) |
| accel | gemv.n4096@copy | f32 | n=4096 | 11.391 ms | 2.95 | 5.89 | n/a | ok | 1.0x (12%) |
| accel | lu.n256@copy | f32 | 256x256 | 4.441 ms | 2.52 | 0.12 | n/a | ok | 1.0x (13%) |
| accel | lu.n512@copy | f32 | 512x512 | 8.286 ms | 10.80 | 0.25 | n/a | ok | 1.0x (13%) |
| accel | lu.n1024@copy | f32 | 1024x1024 | 16.318 ms | 43.87 | 0.51 | n/a | ok | 1.0x (13%) |
| accel | lu.n2048@copy | f32 | 2048x2048 | 42.796 ms | 133.81 | 0.78 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n256@copy | f32 | 256x256 | 0.645 ms | 8.68 | 0.81 | n/a | ok | 1.1x (14%) |
| accel | cholesky.n512@copy | f32 | 512x512 | 1.129 ms | 39.62 | 1.86 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n1024@copy | f32 | 1024x1024 | 3.780 ms | 94.68 | 2.22 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n2048@copy | f32 | 2048x2048 | 14.992 ms | 190.99 | 2.24 | n/a | ok | 1.0x (12%) |
| accel | gemm.n256@host | f64 | 256x256x256 | 0.099 ms | 339.36 | 15.91 | 125% | ok | 1.0x (13%) |
| accel | gemm.n512@host | f64 | 512x512x512 | 0.756 ms | 354.96 | 8.32 | 131% | ok | 1.0x (12%) |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 6.753 ms | 317.99 | 3.73 | 117% | ok | 1.1x (13%) |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 64.847 ms | 264.93 | 1.55 | 98% | ok | 1.0x (13%) |
| accel | gemv.n1024@host | f64 | n=1024 | 0.027 ms | 77.43 | 310.33 | 408%\* | ok | 1.0x (12%) |
| accel | gemv.n2048@host | f64 | n=2048 | 0.490 ms | 17.12 | 68.53 | 90% | ok | 0.9x (12%) |
| accel | gemv.n4096@host | f64 | n=4096 | 2.883 ms | 11.64 | 46.57 | 61% | ok | 0.8x (10%) |
| accel | lu.n256@host | f64 | 256x256 | 0.218 ms | 51.31 | 4.81 | 19% | ok | 1.0x (12%) |
| accel | lu.n512@host | f64 | 512x512 | 1.115 ms | 80.22 | 3.76 | 30% | ok | 1.0x (13%) |
| accel | lu.n1024@host | f64 | 1024x1024 | 6.621 ms | 108.11 | 2.53 | 40% | ok | 1.0x (12%) |
| accel | lu.n2048@host | f64 | 2048x2048 | 59.233 ms | 96.68 | 1.13 | 36% | ok | 0.9x (12%) |
| accel | cholesky.n256@host | f64 | 256x256 | 0.051 ms | 108.68 | 20.38 | 40% | ok | 1.0x (12%) |
| accel | cholesky.n512@host | f64 | 512x512 | 0.262 ms | 171.01 | 16.03 | 63% | ok | 1.0x (12%) |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 2.457 ms | 145.64 | 6.83 | 54% | ok | 1.0x (12%) |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 17.181 ms | 166.66 | 3.91 | 61% | ok | 0.9x (11%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

Skipped in this build:

- metal does not compute in f64: `accel/gemm.n256@device/f64`, `accel/gemm.n512@device/f64`, `accel/gemm.n1024@device/f64`, `accel/gemm.n2048@device/f64`, `accel/gemv.n1024@device/f64`, `accel/gemv.n2048@device/f64`, `accel/gemv.n4096@device/f64`, `accel/lu.n256@device/f64`, `accel/lu.n512@device/f64`, `accel/lu.n1024@device/f64`, `accel/lu.n2048@device/f64`, `accel/cholesky.n256@device/f64`, `accel/cholesky.n512@device/f64`, `accel/cholesky.n1024@device/f64`, `accel/cholesky.n2048@device/f64`, `accel/gemm.n256@shared/f64`, `accel/gemm.n512@shared/f64`, `accel/gemm.n1024@shared/f64`, `accel/gemm.n2048@shared/f64`, `accel/gemv.n1024@shared/f64`, `accel/gemv.n2048@shared/f64`, `accel/gemv.n4096@shared/f64`, `accel/lu.n256@shared/f64`, `accel/lu.n512@shared/f64`, `accel/lu.n1024@shared/f64`, `accel/lu.n2048@shared/f64`, `accel/cholesky.n256@shared/f64`, `accel/cholesky.n512@shared/f64`, `accel/cholesky.n1024@shared/f64`, `accel/cholesky.n2048@shared/f64`, `accel/gemm.n256@copy/f64`, `accel/gemm.n512@copy/f64`, `accel/gemm.n1024@copy/f64`, `accel/gemm.n2048@copy/f64`, `accel/gemv.n1024@copy/f64`, `accel/gemv.n2048@copy/f64`, `accel/gemv.n4096@copy/f64`, `accel/lu.n256@copy/f64`, `accel/lu.n512@copy/f64`, `accel/lu.n1024@copy/f64`, `accel/lu.n2048@copy/f64`, `accel/cholesky.n256@copy/f64`, `accel/cholesky.n512@copy/f64`, `accel/cholesky.n1024@copy/f64`, `accel/cholesky.n2048@copy/f64`

