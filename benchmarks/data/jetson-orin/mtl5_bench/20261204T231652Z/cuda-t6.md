## jetson-orin -- cuda, 6 threads, class medium

| | |
|---|---|
| CPU | ARMv8 Processor rev 1 (v8l) (aarch64, 6 logical cores) |
| OS | Linux Ubuntu 22.04.5 LTS (5.15.148-tegra) |
| compiler | GCC 11.4.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `00be0014881c` |
| FMA peak (ceiling) | f64 64.2 GFLOP/s, f32 128.2 GFLOP/s |
| ... hardware, NEON | f64 64.2, f32 128.2 GFLOP/s |
| ... this build, scalar | f64 32.1, f32 32.1 GFLOP/s |
| bandwidth | read 26.1, update 32.7, triad 31.1 GB/s (ceiling 32.7) |
| last-level cache | 2 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| accel | 120 | 71% | 153% | 0 | 17% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| accel | gemm.n256@host | f32 | 256x256x256 | 0.368 ms | 91.09 | 2.13 | 71% | ok | 4.5x (75%) |
| accel | gemm.n512@host | f32 | 512x512x512 | 2.471 ms | 108.64 | 1.27 | 85% | ok | 5.3x (89%) |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 19.085 ms | 112.52 | 0.66 | 88% | ok | 5.5x (92%) |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 146.465 ms | 117.30 | 0.34 | 91% | ok | 5.7x (95%) |
| accel | gemv.n1024@host | f32 | n=1024 | 0.084 ms | 25.00 | 50.11 | 153% ! | ok | 3.1x (51%) |
| accel | gemv.n2048@host | f32 | n=2048 | 0.480 ms | 17.47 | 34.98 | 107% | ok | 2.7x (45%) |
| accel | gemv.n4096@host | f32 | n=4096 | 2.270 ms | 14.78 | 29.58 | 90% | ok | 2.6x (43%) |
| accel | lu.n256@host | f32 | 256x256 | 0.827 ms | 13.52 | 0.63 | 11% | ok | 1.5x (24%) |
| accel | lu.n512@host | f32 | 512x512 | 3.220 ms | 27.79 | 0.65 | 22% | ok | 2.2x (37%) |
| accel | lu.n1024@host | f32 | 1024x1024 | 15.788 ms | 45.34 | 0.53 | 35% | ok | 3.0x (51%) |
| accel | lu.n2048@host | f32 | 2048x2048 | 87.388 ms | 65.53 | 0.38 | 51% | ok | 3.9x (65%) |
| accel | cholesky.n256@host | f32 | 256x256 | 0.280 ms | 19.98 | 1.87 | 16% | ok | 2.2x (37%) |
| accel | cholesky.n512@host | f32 | 512x512 | 1.123 ms | 39.82 | 1.87 | 31% | ok | 3.1x (52%) |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 5.569 ms | 64.27 | 1.51 | 50% | ok | 4.1x (69%) |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 32.975 ms | 86.83 | 1.02 | 68% | ok | 4.9x (81%) |
| accel | gemm.n256@device | f32 | 256x256x256 | 0.078 ms | 428.35 | 10.04 | n/a | ok | 1.0x (17%) |
| accel | gemm.n512@device | f32 | 512x512x512 | 0.314 ms | 854.43 | 10.01 | n/a | ok | 1.0x (17%) |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 1.864 ms | 1151.97 | 6.75 | n/a | ok | 1.0x (17%) |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 14.298 ms | 1201.59 | 3.52 | n/a | ok | 1.0x (17%) |
| accel | gemv.n1024@device | f32 | n=1024 | 0.084 ms | 24.87 | 49.84 | n/a | ok | 1.0x (17%) |
| accel | gemv.n2048@device | f32 | n=2048 | 0.240 ms | 34.90 | 69.86 | n/a | ok | 1.0x (17%) |
| accel | gemv.n4096@device | f32 | n=4096 | 0.795 ms | 42.20 | 84.43 | n/a | ok | 1.0x (17%) |
| accel | lu.n256@device | f32 | 256x256 | 1.181 ms | 9.47 | 0.44 | n/a | ok | 1.0x (17%) |
| accel | lu.n512@device | f32 | 512x512 | 6.930 ms | 12.91 | 0.30 | n/a | ok | 1.0x (17%) |
| accel | lu.n1024@device | f32 | 1024x1024 | 13.458 ms | 53.19 | 0.62 | n/a | ok | 1.0x (17%) |
| accel | lu.n2048@device | f32 | 2048x2048 | 32.200 ms | 177.84 | 1.04 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n256@device | f32 | 256x256 | 0.565 ms | 9.90 | 0.93 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n512@device | f32 | 512x512 | 1.227 ms | 36.46 | 1.71 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n1024@device | f32 | 1024x1024 | 3.918 ms | 91.35 | 2.14 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n2048@device | f32 | 2048x2048 | 12.239 ms | 233.95 | 2.74 | n/a | ok | 1.0x (17%) |
| accel | gemm.n256@shared | f32 | 256x256x256 | 0.138 ms | 243.75 | 5.71 | n/a | ok | 1.0x (17%) |
| accel | gemm.n512@shared | f32 | 512x512x512 | 0.371 ms | 722.67 | 8.47 | n/a | ok | 1.0x (17%) |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 1.917 ms | 1120.36 | 6.56 | n/a | ok | 1.0x (17%) |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 14.356 ms | 1196.70 | 3.51 | n/a | ok | 1.0x (17%) |
| accel | gemv.n1024@shared | f32 | n=1024 | 0.143 ms | 14.70 | 29.47 | n/a | ok | 1.0x (17%) |
| accel | gemv.n2048@shared | f32 | n=2048 | 0.291 ms | 28.79 | 57.63 | n/a | ok | 1.0x (17%) |
| accel | gemv.n4096@shared | f32 | n=4096 | 0.848 ms | 39.55 | 79.15 | n/a | ok | 1.0x (17%) |
| accel | lu.n256@shared | f32 | 256x256 | 2.047 ms | 5.46 | 0.26 | n/a | ok | 1.0x (17%) |
| accel | lu.n512@shared | f32 | 512x512 | 7.371 ms | 12.14 | 0.28 | n/a | ok | 1.0x (17%) |
| accel | lu.n1024@shared | f32 | 1024x1024 | 14.018 ms | 51.07 | 0.60 | n/a | ok | 1.0x (17%) |
| accel | lu.n2048@shared | f32 | 2048x2048 | 33.221 ms | 172.38 | 1.01 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n256@shared | f32 | 256x256 | 1.464 ms | 3.82 | 0.36 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n512@shared | f32 | 512x512 | 1.756 ms | 25.48 | 1.19 | n/a | ok | 1.3x (21%) |
| accel | cholesky.n1024@shared | f32 | 1024x1024 | 4.325 ms | 82.76 | 1.94 | n/a | ok | 1.1x (18%) |
| accel | cholesky.n2048@shared | f32 | 2048x2048 | 13.151 ms | 217.72 | 2.55 | n/a | ok | 1.0x (17%) |
| accel | gemm.n256@copy | f32 | 256x256x256 | 0.272 ms | 123.22 | 2.89 | n/a | ok | 1.0x (17%) |
| accel | gemm.n512@copy | f32 | 512x512x512 | 1.200 ms | 223.74 | 2.62 | n/a | ok | 0.7x (12%) |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 4.060 ms | 528.92 | 3.10 | n/a | ok | 1.0x (17%) |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 21.615 ms | 794.83 | 2.33 | n/a | ok | 1.0x (17%) |
| accel | gemv.n1024@copy | f32 | n=1024 | 0.978 ms | 2.14 | 4.30 | n/a | ok | 1.0x (17%) |
| accel | gemv.n2048@copy | f32 | n=2048 | 2.385 ms | 3.52 | 7.04 | n/a | ok | 1.1x (19%) |
| accel | gemv.n4096@copy | f32 | n=4096 | 9.857 ms | 3.40 | 6.81 | n/a | ok | 1.0x (17%) |
| accel | lu.n256@copy | f32 | 256x256 | 1.301 ms | 8.60 | 0.40 | n/a | ok | 1.0x (17%) |
| accel | lu.n512@copy | f32 | 512x512 | 7.475 ms | 11.97 | 0.28 | n/a | ok | 1.0x (16%) |
| accel | lu.n1024@copy | f32 | 1024x1024 | 14.817 ms | 48.31 | 0.57 | n/a | ok | 1.0x (17%) |
| accel | lu.n2048@copy | f32 | 2048x2048 | 37.532 ms | 152.58 | 0.89 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n256@copy | f32 | 256x256 | 0.697 ms | 8.02 | 0.75 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n512@copy | f32 | 512x512 | 1.590 ms | 28.14 | 1.32 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n1024@copy | f32 | 1024x1024 | 5.272 ms | 67.88 | 1.59 | n/a | ok | 1.1x (18%) |
| accel | cholesky.n2048@copy | f32 | 2048x2048 | 17.365 ms | 164.89 | 1.93 | n/a | ok | 1.0x (17%) |
| accel | gemm.n256@host | f64 | 256x256x256 | 0.659 ms | 50.95 | 2.39 | 79% | ok | 5.1x (85%) |
| accel | gemm.n512@host | f64 | 512x512x512 | 4.824 ms | 55.65 | 1.30 | 87% | ok | 5.5x (92%) |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 38.361 ms | 55.98 | 0.66 | 87% | ok | 5.5x (92%) |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 305.377 ms | 56.26 | 0.33 | 88% | ok | 5.6x (93%) |
| accel | gemv.n1024@host | f64 | n=1024 | 0.199 ms | 10.55 | 42.27 | 129% | ok | 3.2x (53%) |
| accel | gemv.n2048@host | f64 | n=2048 | 1.072 ms | 7.82 | 31.32 | 96% | ok | 2.9x (48%) |
| accel | gemv.n4096@host | f64 | n=4096 | 4.609 ms | 7.28 | 29.14 | 89% | ok | 2.7x (46%) |
| accel | lu.n256@host | f64 | 256x256 | 1.121 ms | 9.97 | 0.94 | 16% | ok | 1.7x (28%) |
| accel | lu.n512@host | f64 | 512x512 | 4.768 ms | 18.77 | 0.88 | 29% | ok | 2.7x (44%) |
| accel | lu.n1024@host | f64 | 1024x1024 | 26.642 ms | 26.87 | 0.63 | 42% | ok | 3.4x (57%) |
| accel | lu.n2048@host | f64 | 2048x2048 | 157.450 ms | 36.37 | 0.43 | 57% | ok | 4.2x (71%) |
| accel | cholesky.n256@host | f64 | 256x256 | 0.356 ms | 15.72 | 2.95 | 24% | ok | 2.1x (35%) |
| accel | cholesky.n512@host | f64 | 512x512 | 1.723 ms | 25.96 | 2.43 | 40% | ok | 3.0x (50%) |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 9.130 ms | 39.20 | 1.84 | 61% | ok | 4.2x (70%) |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 62.774 ms | 45.61 | 1.07 | 71% | ok | 4.8x (80%) |
| accel | gemm.n256@device | f64 | 256x256x256 | 1.398 ms | 23.99 | 1.12 | n/a | ok | 1.0x (17%) |
| accel | gemm.n512@device | f64 | 512x512x512 | 10.737 ms | 25.00 | 0.59 | n/a | ok | 1.0x (17%) |
| accel | gemm.n1024@device | f64 | 1024x1024x1024 | 85.324 ms | 25.17 | 0.29 | n/a | ok | 1.0x (17%) |
| accel | gemm.n2048@device | f64 | 2048x2048x2048 | 681.716 ms | 25.20 | 0.15 | n/a | ok | 1.0x (17%) |
| accel | gemv.n1024@device | f64 | n=1024 | 0.176 ms | 11.89 | 47.67 | n/a | ok | 1.0x (17%) |
| accel | gemv.n2048@device | f64 | n=2048 | 0.558 ms | 15.03 | 60.18 | n/a | ok | 1.0x (17%) |
| accel | gemv.n4096@device | f64 | n=4096 | 1.780 ms | 18.85 | 75.44 | n/a | ok | 1.0x (17%) |
| accel | lu.n256@device | f64 | 256x256 | 2.406 ms | 4.65 | 0.44 | n/a | ok | 1.0x (17%) |
| accel | lu.n512@device | f64 | 512x512 | 11.025 ms | 8.12 | 0.38 | n/a | ok | 1.0x (17%) |
| accel | lu.n1024@device | f64 | 1024x1024 | 43.107 ms | 16.61 | 0.39 | n/a | ok | 1.0x (17%) |
| accel | lu.n2048@device | f64 | 2048x2048 | 263.358 ms | 21.74 | 0.25 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n256@device | f64 | 256x256 | 1.884 ms | 2.97 | 0.56 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n512@device | f64 | 512x512 | 6.867 ms | 6.52 | 0.61 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n1024@device | f64 | 1024x1024 | 27.895 ms | 12.83 | 0.60 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n2048@device | f64 | 2048x2048 | 157.884 ms | 18.14 | 0.43 | n/a | ok | 1.0x (17%) |
| accel | gemm.n256@shared | f64 | 256x256x256 | 1.444 ms | 23.23 | 1.09 | n/a | ok | 1.0x (17%) |
| accel | gemm.n512@shared | f64 | 512x512x512 | 10.781 ms | 24.90 | 0.58 | n/a | ok | 1.0x (17%) |
| accel | gemm.n1024@shared | f64 | 1024x1024x1024 | 85.368 ms | 25.16 | 0.29 | n/a | ok | 1.0x (17%) |
| accel | gemm.n2048@shared | f64 | 2048x2048x2048 | 681.677 ms | 25.20 | 0.15 | n/a | ok | 1.0x (17%) |
| accel | gemv.n1024@shared | f64 | n=1024 | 0.224 ms | 9.36 | 37.51 | n/a | ok | 1.0x (17%) |
| accel | gemv.n2048@shared | f64 | n=2048 | 0.607 ms | 13.81 | 55.29 | n/a | ok | 1.0x (17%) |
| accel | gemv.n4096@shared | f64 | n=4096 | 1.832 ms | 18.32 | 73.32 | n/a | ok | 1.0x (17%) |
| accel | lu.n256@shared | f64 | 256x256 | 2.816 ms | 3.97 | 0.37 | n/a | ok | 1.0x (17%) |
| accel | lu.n512@shared | f64 | 512x512 | 11.227 ms | 7.97 | 0.37 | n/a | ok | 1.0x (17%) |
| accel | lu.n1024@shared | f64 | 1024x1024 | 43.788 ms | 16.35 | 0.38 | n/a | ok | 1.0x (17%) |
| accel | lu.n2048@shared | f64 | 2048x2048 | 264.900 ms | 21.62 | 0.25 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n256@shared | f64 | 256x256 | 2.788 ms | 2.01 | 0.38 | n/a | ok | 0.8x (14%) |
| accel | cholesky.n512@shared | f64 | 512x512 | 7.681 ms | 5.82 | 0.55 | n/a | ok | 0.9x (15%) |
| accel | cholesky.n1024@shared | f64 | 1024x1024 | 28.537 ms | 12.54 | 0.59 | n/a | ok | 1.0x (16%) |
| accel | cholesky.n2048@shared | f64 | 2048x2048 | 159.154 ms | 17.99 | 0.42 | n/a | ok | 1.0x (17%) |
| accel | gemm.n256@copy | f64 | 256x256x256 | 2.140 ms | 15.68 | 0.74 | n/a | ok | 1.0x (17%) |
| accel | gemm.n512@copy | f64 | 512x512x512 | 11.747 ms | 22.85 | 0.54 | n/a | ok | 1.0x (17%) |
| accel | gemm.n1024@copy | f64 | 1024x1024x1024 | 89.383 ms | 24.03 | 0.28 | n/a | ok | 1.0x (17%) |
| accel | gemm.n2048@copy | f64 | 2048x2048x2048 | 695.395 ms | 24.71 | 0.14 | n/a | ok | 1.0x (17%) |
| accel | gemv.n1024@copy | f64 | n=1024 | 1.268 ms | 1.65 | 6.63 | n/a | ok | 1.0x (17%) |
| accel | gemv.n2048@copy | f64 | n=2048 | 5.213 ms | 1.61 | 6.44 | n/a | ok | 1.0x (17%) |
| accel | gemv.n4096@copy | f64 | n=4096 | 19.660 ms | 1.71 | 6.83 | n/a | ok | 1.0x (17%) |
| accel | lu.n256@copy | f64 | 256x256 | 2.938 ms | 3.81 | 0.36 | n/a | ok | 1.0x (17%) |
| accel | lu.n512@copy | f64 | 512x512 | 11.713 ms | 7.64 | 0.36 | n/a | ok | 1.0x (17%) |
| accel | lu.n1024@copy | f64 | 1024x1024 | 45.784 ms | 15.63 | 0.37 | n/a | ok | 1.0x (17%) |
| accel | lu.n2048@copy | f64 | 2048x2048 | 273.540 ms | 20.94 | 0.25 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n256@copy | f64 | 256x256 | 2.435 ms | 2.30 | 0.43 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n512@copy | f64 | 512x512 | 7.479 ms | 5.98 | 0.56 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n1024@copy | f64 | 1024x1024 | 30.768 ms | 11.63 | 0.55 | n/a | ok | 1.0x (17%) |
| accel | cholesky.n2048@copy | f64 | 2048x2048 | 167.405 ms | 17.10 | 0.40 | n/a | ok | 1.0x (17%) |

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

