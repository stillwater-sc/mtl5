## evk-iq8275 -- vulkan, 4 threads, class large

| | |
|---|---|
| CPU | 0xd4b (aarch64, 8 logical cores) |
| OS | Linux Qualcomm Linux Reference Distro 2.1 (6.18.44-g8d0ad3756ce7-dirty) |
| compiler | GCC 13.3.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `ec3258eb20fe` |
| FMA peak (ceiling) | f64 65.8 GFLOP/s, f32 131.9 GFLOP/s |
| ... hardware, NEON | f64 65.8, f32 131.9 GFLOP/s |
| ... this build, scalar | f64 33.0, f32 33.0 GFLOP/s |
| bandwidth | read 22.1, update 23.2, triad 24.2 GB/s (ceiling 24.2) |
| last-level cache | 0 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 2 | 106% | 106% | 0 |
| blas2 | 4 | 81% | 111% | 0 |
| blas3 | 2 | 94% | 94% | 0 |
| factor | 3 | 39% | 53% | 0 |
| mixed | 3 | 33% | 39% | 0 |
| accel | 44 | 81% | 111% | 3 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f32 | n=33554432 | 11.187 ms | 6.00 | 24.00 | 99% | ok |
| blas1 | axpy | f32 | n=33554432 | 15.728 ms | 4.27 | 25.60 | 106% | ok |
| blas2 | gemv | f32 | n=8192 | 10.002 ms | 13.42 | 26.84 | 111% | ok |
| blas2 | gemv_colmajor | f32 | n=8192 | 16.632 ms | 8.07 | 16.14 | 67% | ok |
| blas2 | trmv | f32 | n=8192 | 6.866 ms | 9.77 | 19.56 | 81% | ok |
| blas2 | trsv | f32 | n=8192 | 11.395 ms | 5.89 | 11.78 | 49% | ok |
| blas3 | gemm | f32 | 1024x1024x1024 | 17.289 ms | 124.21 | 0.73 | 94% | ok |
| blas3 | trsm | f32 | 1024x1024x1024 | 9.844 ms | 109.08 | 1.07 | 83% | ok |
| factor | lu | f32 | 1024x1024 | 13.811 ms | 51.83 | 0.61 | 39% | ok |
| factor | cholesky | f32 | 1024x1024 | 5.078 ms | 70.49 | 1.65 | 53% | ok |
| factor | lu_iterative_refine | f32>f64 | 1024x1024 | 28.180 ms | 25.40 | 0.60 | 39% | ok |
| mixed | dot | f32>f64 | n=33554432 | 28.544 ms | 2.35 | 9.40 | 39% | ok |
| mixed | gemm | f32>f64 | 1024x1024x1024 | 99.444 ms | 21.59 | 0.17 | 33% | ok |
| mixed | block_scaled_dot | i8+f32 | n=33554432, block 32 | 12.949 ms | 5.18 | 5.51 | 23% | ok |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 17.249 ms | 124.50 | 0.73 | 94% | ok |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 136.954 ms | 125.44 | 0.37 | 95% | ok |
| accel | gemm.n4096@host | f32 | 4096x4096x4096 | 1093.692 ms | 125.67 | 0.18 | 95% | ok |
| accel | gemv.n4096@host | f32 | n=4096 | 2.567 ms | 13.07 | 26.15 | 108% | ok |
| accel | gemv.n8192@host | f32 | n=8192 | 10.000 ms | 13.42 | 26.85 | 111% | ok |
| accel | lu.n1024@host | f32 | 1024x1024 | 13.839 ms | 51.72 | 0.61 | 39% | ok |
| accel | lu.n2048@host | f32 | 2048x2048 | 77.277 ms | 74.11 | 0.43 | 56% | ok |
| accel | lu.n4096@host | f32 | 4096x4096 | 538.456 ms | 85.08 | 0.25 | 65% | ok |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 5.088 ms | 70.35 | 1.65 | 53% | ok |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 30.753 ms | 93.11 | 1.09 | 71% | ok |
| accel | cholesky.n4096@host | f32 | 4096x4096 | 213.641 ms | 107.22 | 0.63 | 81% | ok |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 44.727 ms | 48.01 | 0.28 | n/a | ok |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 349.827 ms | 49.11 | 0.14 | n/a | ok |
| accel | gemm.n4096@device | f32 | 4096x4096x4096 | 3019.189 ms | 45.52 | 0.07 | n/a | ok |
| accel | gemv.n4096@device | f32 | n=4096 | 7.135 ms | 4.70 | 9.41 | n/a | ok |
| accel | gemv.n8192@device | f32 | n=8192 | 0.000 ms | 0.00 | 0.00 | n/a | **FAIL** |
| accel | lu.n1024@device | f32 | 1024x1024 | 57.759 ms | 12.39 | 0.15 | n/a | ok |
| accel | lu.n2048@device | f32 | 2048x2048 | 240.807 ms | 23.78 | 0.14 | n/a | ok |
| accel | lu.n4096@device | f32 | 4096x4096 | 1212.617 ms | 37.78 | 0.11 | n/a | ok |
| accel | cholesky.n1024@device | f32 | 1024x1024 | 42.093 ms | 8.50 | 0.20 | n/a | ok |
| accel | cholesky.n2048@device | f32 | 2048x2048 | 177.261 ms | 16.15 | 0.19 | n/a | ok |
| accel | cholesky.n4096@device | f32 | 4096x4096 | 829.488 ms | 27.62 | 0.16 | n/a | ok |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 44.495 ms | 48.26 | 0.28 | n/a | ok |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 353.334 ms | 48.62 | 0.14 | n/a | ok |
| accel | gemm.n4096@shared | f32 | 4096x4096x4096 | 2990.151 ms | 45.96 | 0.07 | n/a | ok |
| accel | gemv.n4096@shared | f32 | n=4096 | 7.047 ms | 4.76 | 9.53 | n/a | ok |
| accel | gemv.n8192@shared | f32 | n=8192 | 0.000 ms | 0.00 | 0.00 | n/a | **FAIL** |
| accel | lu.n1024@shared | f32 | 1024x1024 | 56.686 ms | 12.63 | 0.15 | n/a | ok |
| accel | lu.n2048@shared | f32 | 2048x2048 | 237.119 ms | 24.15 | 0.14 | n/a | ok |
| accel | lu.n4096@shared | f32 | 4096x4096 | 1212.428 ms | 37.79 | 0.11 | n/a | ok |
| accel | cholesky.n1024@shared | f32 | 1024x1024 | 46.977 ms | 7.62 | 0.18 | n/a | ok |
| accel | cholesky.n2048@shared | f32 | 2048x2048 | 174.995 ms | 16.36 | 0.19 | n/a | ok |
| accel | cholesky.n4096@shared | f32 | 4096x4096 | 831.428 ms | 27.55 | 0.16 | n/a | ok |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 88.655 ms | 24.22 | 0.14 | n/a | ok |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 430.948 ms | 39.87 | 0.12 | n/a | ok |
| accel | gemm.n4096@copy | f32 | 4096x4096x4096 | 3196.196 ms | 43.00 | 0.06 | n/a | ok |
| accel | gemv.n4096@copy | f32 | n=4096 | 46.400 ms | 0.72 | 1.45 | n/a | ok |
| accel | gemv.n8192@copy | f32 | n=8192 | 0.000 ms | 0.00 | 0.00 | n/a | **FAIL** |
| accel | lu.n1024@copy | f32 | 1024x1024 | 61.351 ms | 11.67 | 0.14 | n/a | ok |
| accel | lu.n2048@copy | f32 | 2048x2048 | 273.910 ms | 20.91 | 0.12 | n/a | ok |
| accel | lu.n4096@copy | f32 | 4096x4096 | 1260.481 ms | 36.35 | 0.11 | n/a | ok |
| accel | cholesky.n1024@copy | f32 | 1024x1024 | 53.990 ms | 6.63 | 0.16 | n/a | ok |
| accel | cholesky.n2048@copy | f32 | 2048x2048 | 204.711 ms | 13.99 | 0.16 | n/a | ok |
| accel | cholesky.n4096@copy | f32 | 4096x4096 | 917.339 ms | 24.97 | 0.15 | n/a | ok |

