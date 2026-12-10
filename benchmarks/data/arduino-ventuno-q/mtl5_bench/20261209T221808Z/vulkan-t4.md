## arduino-ventuno-q -- vulkan, 4 threads, class large

| | |
|---|---|
| CPU | 0xd4b (aarch64, 8 logical cores) |
| OS | Linux Ubuntu 24.04.5 LTS (6.8.0-1089-qcom) |
| compiler | GCC 13.3.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `ec3258eb20fe` |
| FMA peak (ceiling) | f64 66.3 GFLOP/s, f32 132.3 GFLOP/s |
| ... hardware, NEON | f64 66.3, f32 132.3 GFLOP/s |
| ... this build, scalar | f64 33.2, f32 33.0 GFLOP/s |
| bandwidth | read 23.5, update 24.9, triad 22.8 GB/s (ceiling 24.9) |
| last-level cache | 0 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 2 | 103% | 103% | 0 |
| blas2 | 4 | 77% | 107% | 0 |
| blas3 | 2 | 92% | 92% | 0 |
| factor | 3 | 37% | 51% | 0 |
| mixed | 3 | 32% | 37% | 0 |
| accel | 44 | 79% | 108% | 3 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f32 | n=33554432 | 11.180 ms | 6.00 | 24.01 | 96% | ok |
| blas1 | axpy | f32 | n=33554432 | 15.604 ms | 4.30 | 25.80 | 103% | ok |
| blas2 | gemv | f32 | n=8192 | 10.053 ms | 13.35 | 26.71 | 107% | ok |
| blas2 | gemv_colmajor | f32 | n=8192 | 17.110 ms | 7.84 | 15.69 | 63% | ok |
| blas2 | trmv | f32 | n=8192 | 6.980 ms | 9.61 | 19.24 | 77% | ok |
| blas2 | trsv | f32 | n=8192 | 11.402 ms | 5.89 | 11.78 | 47% | ok |
| blas3 | gemm | f32 | 1024x1024x1024 | 17.712 ms | 121.24 | 0.71 | 92% | ok |
| blas3 | trsm | f32 | 1024x1024x1024 | 10.162 ms | 105.67 | 1.03 | 80% | ok |
| factor | lu | f32 | 1024x1024 | 14.427 ms | 49.62 | 0.58 | 37% | ok |
| factor | cholesky | f32 | 1024x1024 | 5.278 ms | 67.81 | 1.59 | 51% | ok |
| factor | lu_iterative_refine | f32>f64 | 1024x1024 | 29.104 ms | 24.60 | 0.58 | 37% | ok |
| mixed | dot | f32>f64 | n=33554432 | 29.048 ms | 2.31 | 9.24 | 37% | ok |
| mixed | gemm | f32>f64 | 1024x1024x1024 | 101.145 ms | 21.23 | 0.17 | 32% | ok |
| mixed | block_scaled_dot | i8+f32 | n=33554432, block 32 | 13.077 ms | 5.13 | 5.45 | 22% | ok |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 17.730 ms | 121.12 | 0.71 | 92% | ok |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 139.982 ms | 122.73 | 0.36 | 93% | ok |
| accel | gemm.n4096@host | f32 | 4096x4096x4096 | 1111.867 ms | 123.61 | 0.18 | 93% | ok |
| accel | gemv.n4096@host | f32 | n=4096 | 2.592 ms | 12.95 | 25.91 | 104% | ok |
| accel | gemv.n8192@host | f32 | n=8192 | 9.967 ms | 13.47 | 26.94 | 108% | ok |
| accel | lu.n1024@host | f32 | 1024x1024 | 14.421 ms | 49.64 | 0.58 | 38% | ok |
| accel | lu.n2048@host | f32 | 2048x2048 | 79.446 ms | 72.08 | 0.42 | 54% | ok |
| accel | lu.n4096@host | f32 | 4096x4096 | 566.487 ms | 80.87 | 0.24 | 61% | ok |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 5.274 ms | 67.86 | 1.59 | 51% | ok |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 31.731 ms | 90.24 | 1.06 | 68% | ok |
| accel | cholesky.n4096@host | f32 | 4096x4096 | 217.868 ms | 105.14 | 0.62 | 79% | ok |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 31.372 ms | 68.45 | 0.40 | n/a | ok |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 240.796 ms | 71.35 | 0.21 | n/a | ok |
| accel | gemm.n4096@device | f32 | 4096x4096x4096 | 2220.613 ms | 61.89 | 0.09 | n/a | ok |
| accel | gemv.n4096@device | f32 | n=4096 | 6.054 ms | 5.54 | 11.09 | n/a | ok |
| accel | gemv.n8192@device | f32 | n=8192 | 0.000 ms | 0.00 | 0.00 | n/a | **FAIL** |
| accel | lu.n1024@device | f32 | 1024x1024 | 54.596 ms | 13.11 | 0.15 | n/a | ok |
| accel | lu.n2048@device | f32 | 2048x2048 | 235.217 ms | 24.35 | 0.14 | n/a | ok |
| accel | lu.n4096@device | f32 | 4096x4096 | 1178.000 ms | 38.89 | 0.11 | n/a | ok |
| accel | cholesky.n1024@device | f32 | 1024x1024 | 45.620 ms | 7.85 | 0.18 | n/a | ok |
| accel | cholesky.n2048@device | f32 | 2048x2048 | 174.364 ms | 16.42 | 0.19 | n/a | ok |
| accel | cholesky.n4096@device | f32 | 4096x4096 | 831.992 ms | 27.53 | 0.16 | n/a | ok |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 31.106 ms | 69.04 | 0.40 | n/a | ok |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 239.762 ms | 71.65 | 0.21 | n/a | ok |
| accel | gemm.n4096@shared | f32 | 4096x4096x4096 | 2199.984 ms | 62.47 | 0.09 | n/a | ok |
| accel | gemv.n4096@shared | f32 | n=4096 | 5.662 ms | 5.93 | 11.86 | n/a | ok |
| accel | gemv.n8192@shared | f32 | n=8192 | 0.000 ms | 0.00 | 0.00 | n/a | **FAIL** |
| accel | lu.n1024@shared | f32 | 1024x1024 | 54.713 ms | 13.08 | 0.15 | n/a | ok |
| accel | lu.n2048@shared | f32 | 2048x2048 | 215.346 ms | 26.59 | 0.16 | n/a | ok |
| accel | lu.n4096@shared | f32 | 4096x4096 | 1119.326 ms | 40.93 | 0.12 | n/a | ok |
| accel | cholesky.n1024@shared | f32 | 1024x1024 | 40.039 ms | 8.94 | 0.21 | n/a | ok |
| accel | cholesky.n2048@shared | f32 | 2048x2048 | 177.044 ms | 16.17 | 0.19 | n/a | ok |
| accel | cholesky.n4096@shared | f32 | 4096x4096 | 754.912 ms | 30.34 | 0.18 | n/a | ok |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 34.390 ms | 62.44 | 0.37 | n/a | ok |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 257.848 ms | 66.63 | 0.20 | n/a | ok |
| accel | gemm.n4096@copy | f32 | 4096x4096x4096 | 2298.084 ms | 59.81 | 0.09 | n/a | ok |
| accel | gemv.n4096@copy | f32 | n=4096 | 11.885 ms | 2.82 | 5.65 | n/a | ok |
| accel | gemv.n8192@copy | f32 | n=8192 | 0.000 ms | 0.00 | 0.00 | n/a | **FAIL** |
| accel | lu.n1024@copy | f32 | 1024x1024 | 64.709 ms | 11.06 | 0.13 | n/a | ok |
| accel | lu.n2048@copy | f32 | 2048x2048 | 236.934 ms | 24.17 | 0.14 | n/a | ok |
| accel | lu.n4096@copy | f32 | 4096x4096 | 1218.048 ms | 37.61 | 0.11 | n/a | ok |
| accel | cholesky.n1024@copy | f32 | 1024x1024 | 46.085 ms | 7.77 | 0.18 | n/a | ok |
| accel | cholesky.n2048@copy | f32 | 2048x2048 | 180.175 ms | 15.89 | 0.19 | n/a | ok |
| accel | cholesky.n4096@copy | f32 | 4096x4096 | 887.774 ms | 25.80 | 0.15 | n/a | ok |

