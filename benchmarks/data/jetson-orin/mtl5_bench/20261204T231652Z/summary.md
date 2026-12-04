# mtl5_bench platform characterization

Class `medium`, variants cuda, threads 1,6, CPUs 0,1,2,3,4,5, clock policy nvpmodel 25W (mode 1), jetson_clocks; schedutil 1344-1344 MHz on cpus 0,1,2,3,4,5, 2026-12-04T23:24:53Z.

## jetson-orin -- cuda, 1 thread, class medium

| | |
|---|---|
| CPU | ARMv8 Processor rev 1 (v8l) (aarch64, 6 logical cores) |
| OS | Linux Ubuntu 22.04.5 LTS (5.15.148-tegra) |
| compiler | GCC 11.4.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `00be0014881c` |
| FMA peak (ceiling) | f64 10.7 GFLOP/s, f32 21.5 GFLOP/s |
| ... hardware, NEON | f64 10.7, f32 21.5 GFLOP/s |
| ... this build, scalar | f64 5.4, f32 5.4 GFLOP/s |
| bandwidth | read 11.5, update 16.0, triad 14.8 GB/s (ceiling 16.0) |
| last-level cache | 2 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| accel | 120 | 81% | 102% | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| accel | gemm.n256@host | f32 | 256x256x256 | 1.668 ms | 20.11 | 0.47 | 94% | ok |
| accel | gemm.n512@host | f32 | 512x512x512 | 13.127 ms | 20.45 | 0.24 | 95% | ok |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 105.087 ms | 20.44 | 0.12 | 95% | ok |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 833.037 ms | 20.62 | 0.06 | 96% | ok |
| accel | gemv.n1024@host | f32 | n=1024 | 0.257 ms | 8.17 | 16.38 | 102% | ok |
| accel | gemv.n2048@host | f32 | n=2048 | 1.293 ms | 6.49 | 12.99 | 81% | ok |
| accel | gemv.n4096@host | f32 | n=4096 | 5.865 ms | 5.72 | 11.45 | 71% | ok |
| accel | lu.n256@host | f32 | 256x256 | 1.213 ms | 9.22 | 0.43 | 43% | ok |
| accel | lu.n512@host | f32 | 512x512 | 7.083 ms | 12.63 | 0.30 | 59% | ok |
| accel | lu.n1024@host | f32 | 1024x1024 | 48.112 ms | 14.88 | 0.17 | 69% | ok |
| accel | lu.n2048@host | f32 | 2048x2048 | 342.092 ms | 16.74 | 0.10 | 78% | ok |
| accel | cholesky.n256@host | f32 | 256x256 | 0.621 ms | 9.01 | 0.84 | 42% | ok |
| accel | cholesky.n512@host | f32 | 512x512 | 3.539 ms | 12.64 | 0.59 | 59% | ok |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 22.971 ms | 15.58 | 0.37 | 73% | ok |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 161.105 ms | 17.77 | 0.21 | 83% | ok |
| accel | gemm.n256@device | f32 | 256x256x256 | 0.079 ms | 424.88 | 9.96 | n/a | ok |
| accel | gemm.n512@device | f32 | 512x512x512 | 0.320 ms | 839.32 | 9.84 | n/a | ok |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 1.873 ms | 1146.60 | 6.72 | n/a | ok |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 14.305 ms | 1200.95 | 3.52 | n/a | ok |
| accel | gemv.n1024@device | f32 | n=1024 | 0.084 ms | 25.11 | 50.32 | n/a | ok |
| accel | gemv.n2048@device | f32 | n=2048 | 0.245 ms | 34.18 | 68.43 | n/a | ok |
| accel | gemv.n4096@device | f32 | n=4096 | 0.800 ms | 41.92 | 83.88 | n/a | ok |
| accel | lu.n256@device | f32 | 256x256 | 1.196 ms | 9.35 | 0.44 | n/a | ok |
| accel | lu.n512@device | f32 | 512x512 | 6.958 ms | 12.86 | 0.30 | n/a | ok |
| accel | lu.n1024@device | f32 | 1024x1024 | 13.480 ms | 53.10 | 0.62 | n/a | ok |
| accel | lu.n2048@device | f32 | 2048x2048 | 32.362 ms | 176.96 | 1.04 | n/a | ok |
| accel | cholesky.n256@device | f32 | 256x256 | 0.566 ms | 9.88 | 0.93 | n/a | ok |
| accel | cholesky.n512@device | f32 | 512x512 | 1.230 ms | 36.37 | 1.70 | n/a | ok |
| accel | cholesky.n1024@device | f32 | 1024x1024 | 3.962 ms | 90.33 | 2.12 | n/a | ok |
| accel | cholesky.n2048@device | f32 | 2048x2048 | 12.269 ms | 233.39 | 2.74 | n/a | ok |
| accel | gemm.n256@shared | f32 | 256x256x256 | 0.137 ms | 244.09 | 5.72 | n/a | ok |
| accel | gemm.n512@shared | f32 | 512x512x512 | 0.379 ms | 707.93 | 8.30 | n/a | ok |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 1.924 ms | 1116.37 | 6.54 | n/a | ok |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 14.361 ms | 1196.25 | 3.50 | n/a | ok |
| accel | gemv.n1024@shared | f32 | n=1024 | 0.142 ms | 14.74 | 29.53 | n/a | ok |
| accel | gemv.n2048@shared | f32 | n=2048 | 0.296 ms | 28.35 | 56.76 | n/a | ok |
| accel | gemv.n4096@shared | f32 | n=4096 | 0.852 ms | 39.37 | 78.78 | n/a | ok |
| accel | lu.n256@shared | f32 | 256x256 | 2.067 ms | 5.41 | 0.25 | n/a | ok |
| accel | lu.n512@shared | f32 | 512x512 | 7.428 ms | 12.05 | 0.28 | n/a | ok |
| accel | lu.n1024@shared | f32 | 1024x1024 | 14.097 ms | 50.78 | 0.60 | n/a | ok |
| accel | lu.n2048@shared | f32 | 2048x2048 | 33.289 ms | 172.03 | 1.01 | n/a | ok |
| accel | cholesky.n256@shared | f32 | 256x256 | 1.473 ms | 3.80 | 0.36 | n/a | ok |
| accel | cholesky.n512@shared | f32 | 512x512 | 2.196 ms | 20.38 | 0.96 | n/a | ok |
| accel | cholesky.n1024@shared | f32 | 1024x1024 | 4.584 ms | 78.08 | 1.83 | n/a | ok |
| accel | cholesky.n2048@shared | f32 | 2048x2048 | 13.214 ms | 216.68 | 2.54 | n/a | ok |
| accel | gemm.n256@copy | f32 | 256x256x256 | 0.275 ms | 122.12 | 2.86 | n/a | ok |
| accel | gemm.n512@copy | f32 | 512x512x512 | 0.878 ms | 305.82 | 3.58 | n/a | ok |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 4.091 ms | 524.92 | 3.08 | n/a | ok |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 21.636 ms | 794.06 | 2.33 | n/a | ok |
| accel | gemv.n1024@copy | f32 | n=1024 | 0.990 ms | 2.12 | 4.24 | n/a | ok |
| accel | gemv.n2048@copy | f32 | n=2048 | 2.707 ms | 3.10 | 6.20 | n/a | ok |
| accel | gemv.n4096@copy | f32 | n=4096 | 9.958 ms | 3.37 | 6.74 | n/a | ok |
| accel | lu.n256@copy | f32 | 256x256 | 1.325 ms | 8.44 | 0.40 | n/a | ok |
| accel | lu.n512@copy | f32 | 512x512 | 7.395 ms | 12.10 | 0.28 | n/a | ok |
| accel | lu.n1024@copy | f32 | 1024x1024 | 15.291 ms | 46.81 | 0.55 | n/a | ok |
| accel | lu.n2048@copy | f32 | 2048x2048 | 37.869 ms | 151.22 | 0.89 | n/a | ok |
| accel | cholesky.n256@copy | f32 | 256x256 | 0.698 ms | 8.02 | 0.75 | n/a | ok |
| accel | cholesky.n512@copy | f32 | 512x512 | 1.591 ms | 28.13 | 1.32 | n/a | ok |
| accel | cholesky.n1024@copy | f32 | 1024x1024 | 5.671 ms | 63.12 | 1.48 | n/a | ok |
| accel | cholesky.n2048@copy | f32 | 2048x2048 | 17.639 ms | 162.33 | 1.90 | n/a | ok |
| accel | gemm.n256@host | f64 | 256x256x256 | 3.375 ms | 9.94 | 0.47 | 93% | ok |
| accel | gemm.n512@host | f64 | 512x512x512 | 26.545 ms | 10.11 | 0.24 | 94% | ok |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 212.305 ms | 10.12 | 0.12 | 94% | ok |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 1708.311 ms | 10.06 | 0.06 | 94% | ok |
| accel | gemv.n1024@host | f64 | n=1024 | 0.628 ms | 3.34 | 13.38 | 83% | ok |
| accel | gemv.n2048@host | f64 | n=2048 | 3.078 ms | 2.73 | 10.91 | 68% | ok |
| accel | gemv.n4096@host | f64 | n=4096 | 12.640 ms | 2.65 | 10.62 | 66% | ok |
| accel | lu.n256@host | f64 | 256x256 | 1.911 ms | 5.85 | 0.55 | 55% | ok |
| accel | lu.n512@host | f64 | 512x512 | 12.708 ms | 7.04 | 0.33 | 66% | ok |
| accel | lu.n1024@host | f64 | 1024x1024 | 90.997 ms | 7.87 | 0.18 | 73% | ok |
| accel | lu.n2048@host | f64 | 2048x2048 | 667.296 ms | 8.58 | 0.10 | 80% | ok |
| accel | cholesky.n256@host | f64 | 256x256 | 0.751 ms | 7.45 | 1.40 | 69% | ok |
| accel | cholesky.n512@host | f64 | 512x512 | 5.181 ms | 8.64 | 0.81 | 81% | ok |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 38.229 ms | 9.36 | 0.44 | 87% | ok |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 301.072 ms | 9.51 | 0.22 | 89% | ok |
| accel | gemm.n256@device | f64 | 256x256x256 | 1.405 ms | 23.88 | 1.12 | n/a | ok |
| accel | gemm.n512@device | f64 | 512x512x512 | 10.741 ms | 24.99 | 0.59 | n/a | ok |
| accel | gemm.n1024@device | f64 | 1024x1024x1024 | 85.313 ms | 25.17 | 0.29 | n/a | ok |
| accel | gemm.n2048@device | f64 | 2048x2048x2048 | 681.609 ms | 25.20 | 0.15 | n/a | ok |
| accel | gemv.n1024@device | f64 | n=1024 | 0.182 ms | 11.51 | 46.15 | n/a | ok |
| accel | gemv.n2048@device | f64 | n=2048 | 0.564 ms | 14.87 | 59.55 | n/a | ok |
| accel | gemv.n4096@device | f64 | n=4096 | 1.786 ms | 18.79 | 75.19 | n/a | ok |
| accel | lu.n256@device | f64 | 256x256 | 2.442 ms | 4.58 | 0.43 | n/a | ok |
| accel | lu.n512@device | f64 | 512x512 | 11.052 ms | 8.10 | 0.38 | n/a | ok |
| accel | lu.n1024@device | f64 | 1024x1024 | 43.171 ms | 16.58 | 0.39 | n/a | ok |
| accel | lu.n2048@device | f64 | 2048x2048 | 263.848 ms | 21.70 | 0.25 | n/a | ok |
| accel | cholesky.n256@device | f64 | 256x256 | 1.880 ms | 2.97 | 0.56 | n/a | ok |
| accel | cholesky.n512@device | f64 | 512x512 | 7.190 ms | 6.22 | 0.58 | n/a | ok |
| accel | cholesky.n1024@device | f64 | 1024x1024 | 27.930 ms | 12.81 | 0.60 | n/a | ok |
| accel | cholesky.n2048@device | f64 | 2048x2048 | 157.895 ms | 18.13 | 0.43 | n/a | ok |
| accel | gemm.n256@shared | f64 | 256x256x256 | 1.453 ms | 23.09 | 1.08 | n/a | ok |
| accel | gemm.n512@shared | f64 | 512x512x512 | 10.786 ms | 24.89 | 0.58 | n/a | ok |
| accel | gemm.n1024@shared | f64 | 1024x1024x1024 | 85.394 ms | 25.15 | 0.29 | n/a | ok |
| accel | gemm.n2048@shared | f64 | 2048x2048x2048 | 681.746 ms | 25.20 | 0.15 | n/a | ok |
| accel | gemv.n1024@shared | f64 | n=1024 | 0.230 ms | 9.13 | 36.61 | n/a | ok |
| accel | gemv.n2048@shared | f64 | n=2048 | 0.612 ms | 13.72 | 54.92 | n/a | ok |
| accel | gemv.n4096@shared | f64 | n=4096 | 1.834 ms | 18.30 | 73.22 | n/a | ok |
| accel | lu.n256@shared | f64 | 256x256 | 2.822 ms | 3.96 | 0.37 | n/a | ok |
| accel | lu.n512@shared | f64 | 512x512 | 11.303 ms | 7.92 | 0.37 | n/a | ok |
| accel | lu.n1024@shared | f64 | 1024x1024 | 43.505 ms | 16.45 | 0.39 | n/a | ok |
| accel | lu.n2048@shared | f64 | 2048x2048 | 264.752 ms | 21.63 | 0.25 | n/a | ok |
| accel | cholesky.n256@shared | f64 | 256x256 | 2.307 ms | 2.42 | 0.45 | n/a | ok |
| accel | cholesky.n512@shared | f64 | 512x512 | 6.999 ms | 6.39 | 0.60 | n/a | ok |
| accel | cholesky.n1024@shared | f64 | 1024x1024 | 28.215 ms | 12.69 | 0.59 | n/a | ok |
| accel | cholesky.n2048@shared | f64 | 2048x2048 | 158.757 ms | 18.04 | 0.42 | n/a | ok |
| accel | gemm.n256@copy | f64 | 256x256x256 | 2.157 ms | 15.56 | 0.73 | n/a | ok |
| accel | gemm.n512@copy | f64 | 512x512x512 | 11.748 ms | 22.85 | 0.54 | n/a | ok |
| accel | gemm.n1024@copy | f64 | 1024x1024x1024 | 89.363 ms | 24.03 | 0.28 | n/a | ok |
| accel | gemm.n2048@copy | f64 | 2048x2048x2048 | 695.492 ms | 24.70 | 0.14 | n/a | ok |
| accel | gemv.n1024@copy | f64 | n=1024 | 1.261 ms | 1.66 | 6.66 | n/a | ok |
| accel | gemv.n2048@copy | f64 | n=2048 | 5.247 ms | 1.60 | 6.40 | n/a | ok |
| accel | gemv.n4096@copy | f64 | n=4096 | 19.802 ms | 1.69 | 6.78 | n/a | ok |
| accel | lu.n256@copy | f64 | 256x256 | 2.937 ms | 3.81 | 0.36 | n/a | ok |
| accel | lu.n512@copy | f64 | 512x512 | 11.717 ms | 7.64 | 0.36 | n/a | ok |
| accel | lu.n1024@copy | f64 | 1024x1024 | 45.668 ms | 15.67 | 0.37 | n/a | ok |
| accel | lu.n2048@copy | f64 | 2048x2048 | 273.298 ms | 20.95 | 0.25 | n/a | ok |
| accel | cholesky.n256@copy | f64 | 256x256 | 2.437 ms | 2.29 | 0.43 | n/a | ok |
| accel | cholesky.n512@copy | f64 | 512x512 | 7.491 ms | 5.97 | 0.56 | n/a | ok |
| accel | cholesky.n1024@copy | f64 | 1024x1024 | 30.702 ms | 11.66 | 0.55 | n/a | ok |
| accel | cholesky.n2048@copy | f64 | 2048x2048 | 167.288 ms | 17.12 | 0.40 | n/a | ok |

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

