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

