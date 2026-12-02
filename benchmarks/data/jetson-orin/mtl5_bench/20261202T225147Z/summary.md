# mtl5_bench platform characterization

Class `medium`, variants cuda, threads 1,6, CPUs 0,1,2,3,4,5, clock policy nvpmodel 25W (mode 1), jetson_clocks; schedutil 1344-1344 MHz on cpus 0,1,2,3,4,5, 2026-12-02T22:51:47Z.

## jetson-orin -- cuda, 1 thread, class medium

| | |
|---|---|
| CPU | ARMv8 Processor rev 1 (v8l) (aarch64, 6 logical cores) |
| OS | Linux Ubuntu 22.04.5 LTS (5.15.148-tegra) |
| compiler | GCC 11.4.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `3ebe7cdbe9e1` |
| FMA peak (ceiling) | f64 10.7 GFLOP/s, f32 21.5 GFLOP/s |
| ... hardware, NEON | f64 10.7, f32 21.5 GFLOP/s |
| ... this build, scalar | f64 5.4, f32 5.4 GFLOP/s |
| bandwidth | read 11.5, update 16.2, triad 14.8 GB/s (ceiling 16.2) |
| last-level cache | 2 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| accel | 120 | 72% | 101% | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| accel | gemm.n256@host | f32 | 256x256x256 | 1.671 ms | 20.08 | 0.47 | 94% | ok |
| accel | gemm.n512@host | f32 | 512x512x512 | 13.130 ms | 20.44 | 0.24 | 95% | ok |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 104.986 ms | 20.45 | 0.12 | 95% | ok |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 832.956 ms | 20.63 | 0.06 | 96% | ok |
| accel | gemv.n1024@host | f32 | n=1024 | 0.257 ms | 8.16 | 16.36 | 101% | ok |
| accel | gemv.n2048@host | f32 | n=2048 | 1.243 ms | 6.75 | 13.51 | 84% | ok |
| accel | gemv.n4096@host | f32 | n=4096 | 5.785 ms | 5.80 | 11.61 | 72% | ok |
| accel | lu.n256@host | f32 | 256x256 | 1.524 ms | 7.34 | 0.34 | 34% | ok |
| accel | lu.n512@host | f32 | 512x512 | 8.315 ms | 10.76 | 0.25 | 50% | ok |
| accel | lu.n1024@host | f32 | 1024x1024 | 51.600 ms | 13.87 | 0.16 | 65% | ok |
| accel | lu.n2048@host | f32 | 2048x2048 | 370.602 ms | 15.45 | 0.09 | 72% | ok |
| accel | cholesky.n256@host | f32 | 256x256 | 0.954 ms | 5.87 | 0.55 | 27% | ok |
| accel | cholesky.n512@host | f32 | 512x512 | 4.860 ms | 9.21 | 0.43 | 43% | ok |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 28.835 ms | 12.41 | 0.29 | 58% | ok |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 212.942 ms | 13.45 | 0.16 | 63% | ok |
| accel | gemm.n256@device | f32 | 256x256x256 | 0.078 ms | 427.79 | 10.03 | n/a | ok |
| accel | gemm.n512@device | f32 | 512x512x512 | 0.319 ms | 841.77 | 9.86 | n/a | ok |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 1.871 ms | 1147.54 | 6.72 | n/a | ok |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 14.302 ms | 1201.19 | 3.52 | n/a | ok |
| accel | gemv.n1024@device | f32 | n=1024 | 0.084 ms | 24.85 | 49.80 | n/a | ok |
| accel | gemv.n2048@device | f32 | n=2048 | 0.245 ms | 34.18 | 68.43 | n/a | ok |
| accel | gemv.n4096@device | f32 | n=4096 | 0.802 ms | 41.86 | 83.77 | n/a | ok |
| accel | lu.n256@device | f32 | 256x256 | 1.183 ms | 9.46 | 0.44 | n/a | ok |
| accel | lu.n512@device | f32 | 512x512 | 6.945 ms | 12.88 | 0.30 | n/a | ok |
| accel | lu.n1024@device | f32 | 1024x1024 | 13.480 ms | 53.10 | 0.62 | n/a | ok |
| accel | lu.n2048@device | f32 | 2048x2048 | 32.432 ms | 176.57 | 1.03 | n/a | ok |
| accel | cholesky.n256@device | f32 | 256x256 | 0.565 ms | 9.90 | 0.93 | n/a | ok |
| accel | cholesky.n512@device | f32 | 512x512 | 1.223 ms | 36.57 | 1.71 | n/a | ok |
| accel | cholesky.n1024@device | f32 | 1024x1024 | 3.947 ms | 90.68 | 2.13 | n/a | ok |
| accel | cholesky.n2048@device | f32 | 2048x2048 | 12.335 ms | 232.14 | 2.72 | n/a | ok |
| accel | gemm.n256@shared | f32 | 256x256x256 | 0.137 ms | 244.53 | 5.73 | n/a | ok |
| accel | gemm.n512@shared | f32 | 512x512x512 | 0.378 ms | 710.33 | 8.32 | n/a | ok |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 1.922 ms | 1117.22 | 6.55 | n/a | ok |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 14.366 ms | 1195.87 | 3.50 | n/a | ok |
| accel | gemv.n1024@shared | f32 | n=1024 | 0.142 ms | 14.76 | 29.57 | n/a | ok |
| accel | gemv.n2048@shared | f32 | n=2048 | 0.295 ms | 28.42 | 56.91 | n/a | ok |
| accel | gemv.n4096@shared | f32 | n=4096 | 0.851 ms | 39.44 | 78.93 | n/a | ok |
| accel | lu.n256@shared | f32 | 256x256 | 2.066 ms | 5.41 | 0.25 | n/a | ok |
| accel | lu.n512@shared | f32 | 512x512 | 8.008 ms | 11.17 | 0.26 | n/a | ok |
| accel | lu.n1024@shared | f32 | 1024x1024 | 14.061 ms | 50.91 | 0.60 | n/a | ok |
| accel | lu.n2048@shared | f32 | 2048x2048 | 33.386 ms | 171.53 | 1.01 | n/a | ok |
| accel | cholesky.n256@shared | f32 | 256x256 | 0.957 ms | 5.84 | 0.55 | n/a | ok |
| accel | cholesky.n512@shared | f32 | 512x512 | 1.745 ms | 25.64 | 1.20 | n/a | ok |
| accel | cholesky.n1024@shared | f32 | 1024x1024 | 4.204 ms | 85.13 | 2.00 | n/a | ok |
| accel | cholesky.n2048@shared | f32 | 2048x2048 | 12.893 ms | 222.08 | 2.60 | n/a | ok |
| accel | gemm.n256@copy | f32 | 256x256x256 | 0.273 ms | 123.05 | 2.88 | n/a | ok |
| accel | gemm.n512@copy | f32 | 512x512x512 | 0.874 ms | 307.09 | 3.60 | n/a | ok |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 3.764 ms | 570.58 | 3.34 | n/a | ok |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 21.656 ms | 793.31 | 2.32 | n/a | ok |
| accel | gemv.n1024@copy | f32 | n=1024 | 0.644 ms | 3.26 | 6.52 | n/a | ok |
| accel | gemv.n2048@copy | f32 | n=2048 | 2.722 ms | 3.08 | 6.17 | n/a | ok |
| accel | gemv.n4096@copy | f32 | n=4096 | 9.913 ms | 3.38 | 6.77 | n/a | ok |
| accel | lu.n256@copy | f32 | 256x256 | 1.719 ms | 6.50 | 0.30 | n/a | ok |
| accel | lu.n512@copy | f32 | 512x512 | 7.470 ms | 11.98 | 0.28 | n/a | ok |
| accel | lu.n1024@copy | f32 | 1024x1024 | 15.172 ms | 47.18 | 0.55 | n/a | ok |
| accel | lu.n2048@copy | f32 | 2048x2048 | 37.737 ms | 151.75 | 0.89 | n/a | ok |
| accel | cholesky.n256@copy | f32 | 256x256 | 0.704 ms | 7.94 | 0.74 | n/a | ok |
| accel | cholesky.n512@copy | f32 | 512x512 | 1.596 ms | 28.02 | 1.31 | n/a | ok |
| accel | cholesky.n1024@copy | f32 | 1024x1024 | 5.609 ms | 63.81 | 1.50 | n/a | ok |
| accel | cholesky.n2048@copy | f32 | 2048x2048 | 17.447 ms | 164.12 | 1.92 | n/a | ok |
| accel | gemm.n256@host | f64 | 256x256x256 | 3.382 ms | 9.92 | 0.47 | 92% | ok |
| accel | gemm.n512@host | f64 | 512x512x512 | 26.563 ms | 10.11 | 0.24 | 94% | ok |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 211.124 ms | 10.17 | 0.12 | 95% | ok |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 1706.422 ms | 10.07 | 0.06 | 94% | ok |
| accel | gemv.n1024@host | f64 | n=1024 | 0.631 ms | 3.32 | 13.33 | 82% | ok |
| accel | gemv.n2048@host | f64 | n=2048 | 3.044 ms | 2.76 | 11.03 | 68% | ok |
| accel | gemv.n4096@host | f64 | n=4096 | 12.598 ms | 2.66 | 10.66 | 66% | ok |
| accel | lu.n256@host | f64 | 256x256 | 2.212 ms | 5.06 | 0.47 | 47% | ok |
| accel | lu.n512@host | f64 | 512x512 | 13.471 ms | 6.64 | 0.31 | 62% | ok |
| accel | lu.n1024@host | f64 | 1024x1024 | 92.968 ms | 7.70 | 0.18 | 72% | ok |
| accel | lu.n2048@host | f64 | 2048x2048 | 710.962 ms | 8.05 | 0.09 | 75% | ok |
| accel | cholesky.n256@host | f64 | 256x256 | 1.374 ms | 4.07 | 0.76 | 38% | ok |
| accel | cholesky.n512@host | f64 | 512x512 | 7.780 ms | 5.75 | 0.54 | 54% | ok |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 50.921 ms | 7.03 | 0.33 | 66% | ok |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 384.942 ms | 7.44 | 0.17 | 69% | ok |
| accel | gemm.n256@device | f64 | 256x256x256 | 1.405 ms | 23.88 | 1.12 | n/a | ok |
| accel | gemm.n512@device | f64 | 512x512x512 | 10.745 ms | 24.98 | 0.59 | n/a | ok |
| accel | gemm.n1024@device | f64 | 1024x1024x1024 | 85.351 ms | 25.16 | 0.29 | n/a | ok |
| accel | gemm.n2048@device | f64 | 2048x2048x2048 | 681.930 ms | 25.19 | 0.15 | n/a | ok |
| accel | gemv.n1024@device | f64 | n=1024 | 0.181 ms | 11.56 | 46.32 | n/a | ok |
| accel | gemv.n2048@device | f64 | n=2048 | 0.564 ms | 14.87 | 59.55 | n/a | ok |
| accel | gemv.n4096@device | f64 | n=4096 | 1.787 ms | 18.78 | 75.16 | n/a | ok |
| accel | lu.n256@device | f64 | 256x256 | 2.303 ms | 4.86 | 0.46 | n/a | ok |
| accel | lu.n512@device | f64 | 512x512 | 11.042 ms | 8.10 | 0.38 | n/a | ok |
| accel | lu.n1024@device | f64 | 1024x1024 | 43.193 ms | 16.57 | 0.39 | n/a | ok |
| accel | lu.n2048@device | f64 | 2048x2048 | 263.830 ms | 21.71 | 0.25 | n/a | ok |
| accel | cholesky.n256@device | f64 | 256x256 | 1.881 ms | 2.97 | 0.56 | n/a | ok |
| accel | cholesky.n512@device | f64 | 512x512 | 6.773 ms | 6.61 | 0.62 | n/a | ok |
| accel | cholesky.n1024@device | f64 | 1024x1024 | 27.946 ms | 12.81 | 0.60 | n/a | ok |
| accel | cholesky.n2048@device | f64 | 2048x2048 | 158.168 ms | 18.10 | 0.42 | n/a | ok |
| accel | gemm.n256@shared | f64 | 256x256x256 | 1.452 ms | 23.11 | 1.08 | n/a | ok |
| accel | gemm.n512@shared | f64 | 512x512x512 | 10.790 ms | 24.88 | 0.58 | n/a | ok |
| accel | gemm.n1024@shared | f64 | 1024x1024x1024 | 85.424 ms | 25.14 | 0.29 | n/a | ok |
| accel | gemm.n2048@shared | f64 | 2048x2048x2048 | 682.056 ms | 25.19 | 0.15 | n/a | ok |
| accel | gemv.n1024@shared | f64 | n=1024 | 0.227 ms | 9.22 | 36.97 | n/a | ok |
| accel | gemv.n2048@shared | f64 | n=2048 | 0.611 ms | 13.73 | 54.96 | n/a | ok |
| accel | gemv.n4096@shared | f64 | n=4096 | 1.834 ms | 18.29 | 73.20 | n/a | ok |
| accel | lu.n256@shared | f64 | 256x256 | 2.663 ms | 4.20 | 0.39 | n/a | ok |
| accel | lu.n512@shared | f64 | 512x512 | 11.255 ms | 7.95 | 0.37 | n/a | ok |
| accel | lu.n1024@shared | f64 | 1024x1024 | 43.905 ms | 16.30 | 0.38 | n/a | ok |
| accel | lu.n2048@shared | f64 | 2048x2048 | 265.361 ms | 21.58 | 0.25 | n/a | ok |
| accel | cholesky.n256@shared | f64 | 256x256 | 2.800 ms | 2.00 | 0.37 | n/a | ok |
| accel | cholesky.n512@shared | f64 | 512x512 | 6.995 ms | 6.40 | 0.60 | n/a | ok |
| accel | cholesky.n1024@shared | f64 | 1024x1024 | 28.605 ms | 12.51 | 0.59 | n/a | ok |
| accel | cholesky.n2048@shared | f64 | 2048x2048 | 159.344 ms | 17.97 | 0.42 | n/a | ok |
| accel | gemm.n256@copy | f64 | 256x256x256 | 2.138 ms | 15.69 | 0.74 | n/a | ok |
| accel | gemm.n512@copy | f64 | 512x512x512 | 11.756 ms | 22.83 | 0.54 | n/a | ok |
| accel | gemm.n1024@copy | f64 | 1024x1024x1024 | 89.105 ms | 24.10 | 0.28 | n/a | ok |
| accel | gemm.n2048@copy | f64 | 2048x2048x2048 | 696.456 ms | 24.67 | 0.14 | n/a | ok |
| accel | gemv.n1024@copy | f64 | n=1024 | 1.585 ms | 1.32 | 5.30 | n/a | ok |
| accel | gemv.n2048@copy | f64 | n=2048 | 4.987 ms | 1.68 | 6.74 | n/a | ok |
| accel | gemv.n4096@copy | f64 | n=4096 | 19.750 ms | 1.70 | 6.80 | n/a | ok |
| accel | lu.n256@copy | f64 | 256x256 | 2.994 ms | 3.74 | 0.35 | n/a | ok |
| accel | lu.n512@copy | f64 | 512x512 | 12.622 ms | 7.09 | 0.33 | n/a | ok |
| accel | lu.n1024@copy | f64 | 1024x1024 | 45.825 ms | 15.62 | 0.37 | n/a | ok |
| accel | lu.n2048@copy | f64 | 2048x2048 | 273.235 ms | 20.96 | 0.25 | n/a | ok |
| accel | cholesky.n256@copy | f64 | 256x256 | 2.432 ms | 2.30 | 0.43 | n/a | ok |
| accel | cholesky.n512@copy | f64 | 512x512 | 7.810 ms | 5.73 | 0.54 | n/a | ok |
| accel | cholesky.n1024@copy | f64 | 1024x1024 | 30.759 ms | 11.64 | 0.55 | n/a | ok |
| accel | cholesky.n2048@copy | f64 | 2048x2048 | 167.613 ms | 17.08 | 0.40 | n/a | ok |

## jetson-orin -- cuda, 6 threads, class medium

| | |
|---|---|
| CPU | ARMv8 Processor rev 1 (v8l) (aarch64, 6 logical cores) |
| OS | Linux Ubuntu 22.04.5 LTS (5.15.148-tegra) |
| compiler | GCC 11.4.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `3ebe7cdbe9e1` |
| FMA peak (ceiling) | f64 63.9 GFLOP/s, f32 127.9 GFLOP/s |
| ... hardware, NEON | f64 63.9, f32 127.9 GFLOP/s |
| ... this build, scalar | f64 32.1, f32 32.1 GFLOP/s |
| bandwidth | read 26.3, update 32.3, triad 31.0 GB/s (ceiling 32.3) |
| last-level cache | 2 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| accel | 120 | 47% | 154% | 0 | 17% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| accel | gemm.n256@host | f32 | 256x256x256 | 0.367 ms | 91.35 | 2.14 | 71% | ok | 4.5x (76%) |
| accel | gemm.n512@host | f32 | 512x512x512 | 2.461 ms | 109.05 | 1.28 | 85% | ok | 5.3x (89%) |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 19.023 ms | 112.89 | 0.66 | 88% | ok | 5.5x (92%) |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 145.508 ms | 118.07 | 0.35 | 92% | ok | 5.7x (95%) |
| accel | gemv.n1024@host | f32 | n=1024 | 0.084 ms | 24.90 | 49.89 | 154% ! | ok | 3.1x (51%) |
| accel | gemv.n2048@host | f32 | n=2048 | 0.478 ms | 17.54 | 35.12 | 109% | ok | 2.6x (43%) |
| accel | gemv.n4096@host | f32 | n=4096 | 2.264 ms | 14.82 | 29.66 | 92% | ok | 2.6x (43%) |
| accel | lu.n256@host | f32 | 256x256 | 1.139 ms | 9.82 | 0.46 | 8% | ok | 1.3x (22%) |
| accel | lu.n512@host | f32 | 512x512 | 4.456 ms | 20.08 | 0.47 | 16% | ok | 1.9x (31%) |
| accel | lu.n1024@host | f32 | 1024x1024 | 19.920 ms | 35.93 | 0.42 | 28% | ok | 2.6x (43%) |
| accel | lu.n2048@host | f32 | 2048x2048 | 117.389 ms | 48.78 | 0.29 | 38% | ok | 3.2x (53%) |
| accel | cholesky.n256@host | f32 | 256x256 | 0.781 ms | 7.16 | 0.67 | 6% | ok | 1.2x (20%) |
| accel | cholesky.n512@host | f32 | 512x512 | 3.111 ms | 14.38 | 0.67 | 11% | ok | 1.6x (26%) |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 14.265 ms | 25.09 | 0.59 | 20% | ok | 2.0x (34%) |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 88.739 ms | 32.27 | 0.38 | 25% | ok | 2.4x (40%) |
| accel | gemm.n256@device | f32 | 256x256x256 | 0.078 ms | 427.45 | 10.02 | n/a | ok | 1.0x (17%) |
| accel | gemm.n512@device | f32 | 512x512x512 | 0.311 ms | 864.42 | 10.13 | n/a | ok | 1.0x (17%) |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 1.863 ms | 1152.63 | 6.75 | n/a | ok | 1.0x (17%) |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 14.298 ms | 1201.54 | 3.52 | n/a | ok | 1.0x (17%) |
| accel | gemv.n1024@device | f32 | n=1024 | 0.086 ms | 24.50 | 49.09 | n/a | ok | 1.0x (16%) |
| accel | gemv.n2048@device | f32 | n=2048 | 0.235 ms | 35.67 | 71.41 | n/a | ok | 1.0x (17%) |
| accel | gemv.n4096@device | f32 | n=4096 | 0.792 ms | 42.36 | 84.77 | n/a | ok | 1.0x (17%) |
| accel | lu.n256@device | f32 | 256x256 | 1.184 ms | 9.44 | 0.44 | n/a | ok | 1.0x (17%) |
| accel | lu.n512@device | f32 | 512x512 | 6.944 ms | 12.89 | 0.30 | n/a | ok | 1.0x (17%) |
| accel | lu.n1024@device | f32 | 1024x1024 | 13.450 ms | 53.22 | 0.62 | n/a | ok | 1.0x (17%) |
| accel | lu.n2048@device | f32 | 2048x2048 | 32.382 ms | 176.84 | 1.04 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n256@device | f32 | 256x256 | 0.565 ms | 9.91 | 0.93 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n512@device | f32 | 512x512 | 1.229 ms | 36.42 | 1.71 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n1024@device | f32 | 1024x1024 | 3.935 ms | 90.95 | 2.13 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n2048@device | f32 | 2048x2048 | 12.312 ms | 232.56 | 2.73 | n/a | ok | 1.0x (17%) |
| accel | gemm.n256@shared | f32 | 256x256x256 | 0.137 ms | 245.73 | 5.76 | n/a | ok | 1.0x (17%) |
| accel | gemm.n512@shared | f32 | 512x512x512 | 0.366 ms | 732.86 | 8.59 | n/a | ok | 1.0x (17%) |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 1.917 ms | 1120.14 | 6.56 | n/a | ok | 1.0x (17%) |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 14.347 ms | 1197.45 | 3.51 | n/a | ok | 1.0x (17%) |
| accel | gemv.n1024@shared | f32 | n=1024 | 0.142 ms | 14.79 | 29.63 | n/a | ok | 1.0x (17%) |
| accel | gemv.n2048@shared | f32 | n=2048 | 0.291 ms | 28.84 | 57.73 | n/a | ok | 1.0x (17%) |
| accel | gemv.n4096@shared | f32 | n=4096 | 0.844 ms | 39.75 | 79.55 | n/a | ok | 1.0x (17%) |
| accel | lu.n256@shared | f32 | 256x256 | 1.920 ms | 5.83 | 0.27 | n/a | ok | 1.1x (18%) |
| accel | lu.n512@shared | f32 | 512x512 | 7.428 ms | 12.05 | 0.28 | n/a | ok | 1.1x (18%) |
| accel | lu.n1024@shared | f32 | 1024x1024 | 14.036 ms | 51.00 | 0.60 | n/a | ok | 1.0x (17%) |
| accel | lu.n2048@shared | f32 | 2048x2048 | 33.349 ms | 171.72 | 1.01 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n256@shared | f32 | 256x256 | 1.466 ms | 3.81 | 0.36 | n/a | ok | 0.7x (11%) |
| accel | cholesky.n512@shared | f32 | 512x512 | 2.202 ms | 20.32 | 0.95 | n/a | ok | 0.8x (13%) |
| accel | cholesky.n1024@shared | f32 | 1024x1024 | 4.348 ms | 82.32 | 1.93 | n/a | ok | 1.0x (16%) |
| accel | cholesky.n2048@shared | f32 | 2048x2048 | 12.974 ms | 220.70 | 2.59 | n/a | ok | 1.0x (17%) |
| accel | gemm.n256@copy | f32 | 256x256x256 | 0.276 ms | 121.43 | 2.85 | n/a | ok | 1.0x (16%) |
| accel | gemm.n512@copy | f32 | 512x512x512 | 0.878 ms | 305.81 | 3.58 | n/a | ok | 1.0x (17%) |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 3.762 ms | 570.83 | 3.34 | n/a | ok | 1.0x (17%) |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 21.687 ms | 792.16 | 2.32 | n/a | ok | 1.0x (17%) |
| accel | gemv.n1024@copy | f32 | n=1024 | 0.986 ms | 2.13 | 4.26 | n/a | ok | 0.7x (11%) |
| accel | gemv.n2048@copy | f32 | n=2048 | 2.733 ms | 3.07 | 6.15 | n/a | ok | 1.0x (17%) |
| accel | gemv.n4096@copy | f32 | n=4096 | 9.928 ms | 3.38 | 6.76 | n/a | ok | 1.0x (17%) |
| accel | lu.n256@copy | f32 | 256x256 | 1.724 ms | 6.49 | 0.30 | n/a | ok | 1.0x (17%) |
| accel | lu.n512@copy | f32 | 512x512 | 7.453 ms | 12.01 | 0.28 | n/a | ok | 1.0x (17%) |
| accel | lu.n1024@copy | f32 | 1024x1024 | 15.122 ms | 47.34 | 0.55 | n/a | ok | 1.0x (17%) |
| accel | lu.n2048@copy | f32 | 2048x2048 | 37.663 ms | 152.05 | 0.89 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n256@copy | f32 | 256x256 | 0.693 ms | 8.07 | 0.76 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n512@copy | f32 | 512x512 | 1.596 ms | 28.03 | 1.31 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n1024@copy | f32 | 1024x1024 | 5.648 ms | 63.37 | 1.49 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n2048@copy | f32 | 2048x2048 | 17.473 ms | 163.87 | 1.92 | n/a | ok | 1.0x (17%) |
| accel | gemm.n256@host | f64 | 256x256x256 | 0.654 ms | 51.29 | 2.40 | 80% | ok | 5.2x (86%) |
| accel | gemm.n512@host | f64 | 512x512x512 | 4.798 ms | 55.94 | 1.31 | 87% | ok | 5.5x (92%) |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 38.274 ms | 56.11 | 0.66 | 88% | ok | 5.5x (92%) |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 307.762 ms | 55.82 | 0.33 | 87% | ok | 5.5x (92%) |
| accel | gemv.n1024@host | f64 | n=1024 | 0.202 ms | 10.37 | 41.56 | 129% | ok | 3.1x (52%) |
| accel | gemv.n2048@host | f64 | n=2048 | 1.076 ms | 7.80 | 31.22 | 97% | ok | 2.8x (47%) |
| accel | gemv.n4096@host | f64 | n=4096 | 4.620 ms | 7.26 | 29.06 | 90% | ok | 2.7x (45%) |
| accel | lu.n256@host | f64 | 256x256 | 1.406 ms | 7.95 | 0.75 | 12% | ok | 1.6x (26%) |
| accel | lu.n512@host | f64 | 512x512 | 5.555 ms | 16.11 | 0.76 | 25% | ok | 2.4x (40%) |
| accel | lu.n1024@host | f64 | 1024x1024 | 28.581 ms | 25.05 | 0.59 | 39% | ok | 3.3x (54%) |
| accel | lu.n2048@host | f64 | 2048x2048 | 190.525 ms | 30.06 | 0.35 | 47% | ok | 3.7x (62%) |
| accel | cholesky.n256@host | f64 | 256x256 | 0.918 ms | 6.09 | 1.14 | 10% | ok | 1.5x (25%) |
| accel | cholesky.n512@host | f64 | 512x512 | 4.023 ms | 11.12 | 1.04 | 17% | ok | 1.9x (32%) |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 20.451 ms | 17.50 | 0.82 | 27% | ok | 2.5x (41%) |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 140.168 ms | 20.43 | 0.48 | 32% | ok | 2.7x (46%) |
| accel | gemm.n256@device | f64 | 256x256x256 | 1.396 ms | 24.03 | 1.13 | n/a | ok | 1.0x (17%) |
| accel | gemm.n512@device | f64 | 512x512x512 | 10.739 ms | 25.00 | 0.59 | n/a | ok | 1.0x (17%) |
| accel | gemm.n1024@device | f64 | 1024x1024x1024 | 85.367 ms | 25.16 | 0.29 | n/a | ok | 1.0x (17%) |
| accel | gemm.n2048@device | f64 | 2048x2048x2048 | 682.130 ms | 25.19 | 0.15 | n/a | ok | 1.0x (17%) |
| accel | gemv.n1024@device | f64 | n=1024 | 0.183 ms | 11.49 | 46.05 | n/a | ok | 1.0x (17%) |
| accel | gemv.n2048@device | f64 | n=2048 | 0.562 ms | 14.93 | 59.78 | n/a | ok | 1.0x (17%) |
| accel | gemv.n4096@device | f64 | n=4096 | 1.785 ms | 18.79 | 75.21 | n/a | ok | 1.0x (17%) |
| accel | lu.n256@device | f64 | 256x256 | 2.404 ms | 4.65 | 0.44 | n/a | ok | 1.0x (16%) |
| accel | lu.n512@device | f64 | 512x512 | 11.038 ms | 8.11 | 0.38 | n/a | ok | 1.0x (17%) |
| accel | lu.n1024@device | f64 | 1024x1024 | 43.211 ms | 16.57 | 0.39 | n/a | ok | 1.0x (17%) |
| accel | lu.n2048@device | f64 | 2048x2048 | 263.759 ms | 21.71 | 0.25 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n256@device | f64 | 256x256 | 1.882 ms | 2.97 | 0.56 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n512@device | f64 | 512x512 | 6.787 ms | 6.59 | 0.62 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n1024@device | f64 | 1024x1024 | 27.955 ms | 12.80 | 0.60 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n2048@device | f64 | 2048x2048 | 158.245 ms | 18.09 | 0.42 | n/a | ok | 1.0x (17%) |
| accel | gemm.n256@shared | f64 | 256x256x256 | 1.442 ms | 23.27 | 1.09 | n/a | ok | 1.0x (17%) |
| accel | gemm.n512@shared | f64 | 512x512x512 | 10.783 ms | 24.89 | 0.58 | n/a | ok | 1.0x (17%) |
| accel | gemm.n1024@shared | f64 | 1024x1024x1024 | 85.422 ms | 25.14 | 0.29 | n/a | ok | 1.0x (17%) |
| accel | gemm.n2048@shared | f64 | 2048x2048x2048 | 682.379 ms | 25.18 | 0.15 | n/a | ok | 1.0x (17%) |
| accel | gemv.n1024@shared | f64 | n=1024 | 0.222 ms | 9.46 | 37.91 | n/a | ok | 1.0x (17%) |
| accel | gemv.n2048@shared | f64 | n=2048 | 0.601 ms | 13.96 | 55.89 | n/a | ok | 1.0x (17%) |
| accel | gemv.n4096@shared | f64 | n=4096 | 1.824 ms | 18.39 | 73.60 | n/a | ok | 1.0x (17%) |
| accel | lu.n256@shared | f64 | 256x256 | 2.812 ms | 3.98 | 0.37 | n/a | ok | 0.9x (16%) |
| accel | lu.n512@shared | f64 | 512x512 | 11.234 ms | 7.96 | 0.37 | n/a | ok | 1.0x (17%) |
| accel | lu.n1024@shared | f64 | 1024x1024 | 43.897 ms | 16.31 | 0.38 | n/a | ok | 1.0x (17%) |
| accel | lu.n2048@shared | f64 | 2048x2048 | 265.425 ms | 21.58 | 0.25 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n256@shared | f64 | 256x256 | 2.794 ms | 2.00 | 0.38 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n512@shared | f64 | 512x512 | 7.685 ms | 5.82 | 0.55 | n/a | ok | 0.9x (15%) |
| accel | cholesky.n1024@shared | f64 | 1024x1024 | 28.610 ms | 12.51 | 0.59 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n2048@shared | f64 | 2048x2048 | 159.474 ms | 17.95 | 0.42 | n/a | ok | 1.0x (17%) |
| accel | gemm.n256@copy | f64 | 256x256x256 | 1.828 ms | 18.35 | 0.86 | n/a | ok | 1.2x (19%) |
| accel | gemm.n512@copy | f64 | 512x512x512 | 11.716 ms | 22.91 | 0.54 | n/a | ok | 1.0x (17%) |
| accel | gemm.n1024@copy | f64 | 1024x1024x1024 | 89.395 ms | 24.02 | 0.28 | n/a | ok | 1.0x (17%) |
| accel | gemm.n2048@copy | f64 | 2048x2048x2048 | 696.152 ms | 24.68 | 0.14 | n/a | ok | 1.0x (17%) |
| accel | gemv.n1024@copy | f64 | n=1024 | 1.237 ms | 1.70 | 6.80 | n/a | ok | 1.3x (21%) |
| accel | gemv.n2048@copy | f64 | n=2048 | 5.197 ms | 1.61 | 6.46 | n/a | ok | 1.0x (16%) |
| accel | gemv.n4096@copy | f64 | n=4096 | 19.678 ms | 1.71 | 6.82 | n/a | ok | 1.0x (17%) |
| accel | lu.n256@copy | f64 | 256x256 | 2.545 ms | 4.39 | 0.41 | n/a | ok | 1.2x (20%) |
| accel | lu.n512@copy | f64 | 512x512 | 12.275 ms | 7.29 | 0.34 | n/a | ok | 1.0x (17%) |
| accel | lu.n1024@copy | f64 | 1024x1024 | 46.136 ms | 15.52 | 0.36 | n/a | ok | 1.0x (17%) |
| accel | lu.n2048@copy | f64 | 2048x2048 | 274.245 ms | 20.88 | 0.24 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n256@copy | f64 | 256x256 | 2.495 ms | 2.24 | 0.42 | n/a | ok | 1.0x (16%) |
| accel | cholesky.n512@copy | f64 | 512x512 | 7.471 ms | 5.99 | 0.56 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n1024@copy | f64 | 1024x1024 | 30.830 ms | 11.61 | 0.54 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n2048@copy | f64 | 2048x2048 | 167.799 ms | 17.06 | 0.40 | n/a | ok | 1.0x (17%) |

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

