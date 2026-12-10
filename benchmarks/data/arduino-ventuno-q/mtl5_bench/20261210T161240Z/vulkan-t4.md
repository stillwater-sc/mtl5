## arduino-ventuno-q -- vulkan, 4 threads, class large

| | |
|---|---|
| CPU | 0xd4b (aarch64, 8 logical cores) |
| OS | Linux Ubuntu 24.04.5 LTS (6.8.0-1093-qcom) |
| compiler | GCC 13.3.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `ae3d6775f655` |
| FMA peak (ceiling) | f64 66.3 GFLOP/s, f32 132.4 GFLOP/s |
| ... hardware, NEON | f64 66.3, f32 132.4 GFLOP/s |
| ... this build, scalar | f64 33.0, f32 33.2 GFLOP/s |
| bandwidth | read 22.0, update 24.2, triad 22.2 GB/s (ceiling 24.2) |
| last-level cache | 0 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 2 | 105% | 105% | 0 |
| blas2 | 4 | 78% | 110% | 0 |
| blas3 | 2 | 91% | 91% | 0 |
| factor | 3 | 37% | 51% | 0 |
| mixed | 3 | 31% | 38% | 0 |
| accel | 41 | 79% | 111% | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f32 | n=33554432 | 11.312 ms | 5.93 | 23.73 | 98% | ok |
| blas1 | axpy | f32 | n=33554432 | 15.929 ms | 4.21 | 25.28 | 105% | ok |
| blas2 | gemv | f32 | n=8192 | 10.060 ms | 13.34 | 26.69 | 110% | ok |
| blas2 | gemv_colmajor | f32 | n=8192 | 17.110 ms | 7.84 | 15.69 | 65% | ok |
| blas2 | trmv | f32 | n=8192 | 7.114 ms | 9.43 | 18.88 | 78% | ok |
| blas2 | trsv | f32 | n=8192 | 11.773 ms | 5.70 | 11.41 | 47% | ok |
| blas3 | gemm | f32 | 1024x1024x1024 | 17.827 ms | 120.46 | 0.71 | 91% | ok |
| blas3 | trsm | f32 | 1024x1024x1024 | 10.204 ms | 105.22 | 1.03 | 79% | ok |
| factor | lu | f32 | 1024x1024 | 14.612 ms | 48.99 | 0.57 | 37% | ok |
| factor | cholesky | f32 | 1024x1024 | 5.302 ms | 67.50 | 1.58 | 51% | ok |
| factor | lu_iterative_refine | f32>f64 | 1024x1024 | 28.993 ms | 24.69 | 0.58 | 37% | ok |
| mixed | dot | f32>f64 | n=33554432 | 28.922 ms | 2.32 | 9.28 | 38% | ok |
| mixed | gemm | f32>f64 | 1024x1024x1024 | 102.899 ms | 20.87 | 0.16 | 31% | ok |
| mixed | block_scaled_dot | i8+f32 | n=33554432, block 32 | 13.081 ms | 5.13 | 5.45 | 23% | ok |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 17.845 ms | 120.34 | 0.71 | 91% | ok |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 140.288 ms | 122.46 | 0.36 | 92% | ok |
| accel | gemm.n4096@host | f32 | 4096x4096x4096 | 1114.669 ms | 123.30 | 0.18 | 93% | ok |
| accel | gemv.n4096@host | f32 | n=4096 | 2.616 ms | 12.83 | 25.66 | 106% | ok |
| accel | gemv.n8192@host | f32 | n=8192 | 10.012 ms | 13.41 | 26.82 | 111% | ok |
| accel | lu.n1024@host | f32 | 1024x1024 | 14.546 ms | 49.21 | 0.58 | 37% | ok |
| accel | lu.n2048@host | f32 | 2048x2048 | 78.702 ms | 72.76 | 0.43 | 55% | ok |
| accel | lu.n4096@host | f32 | 4096x4096 | 555.953 ms | 82.40 | 0.24 | 62% | ok |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 5.274 ms | 67.87 | 1.59 | 51% | ok |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 31.872 ms | 89.84 | 1.05 | 68% | ok |
| accel | cholesky.n4096@host | f32 | 4096x4096 | 217.873 ms | 105.14 | 0.62 | 79% | ok |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 31.509 ms | 68.15 | 0.40 | n/a | ok |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 238.156 ms | 72.14 | 0.21 | n/a | ok |
| accel | gemm.n4096@device | f32 | 4096x4096x4096 | 2161.618 ms | 63.58 | 0.09 | n/a | ok |
| accel | gemv.n4096@device | f32 | n=4096 | 6.036 ms | 5.56 | 11.12 | n/a | ok |
| accel | lu.n1024@device | f32 | 1024x1024 | 54.208 ms | 13.21 | 0.15 | n/a | ok |
| accel | lu.n2048@device | f32 | 2048x2048 | 243.301 ms | 23.54 | 0.14 | n/a | ok |
| accel | lu.n4096@device | f32 | 4096x4096 | 1148.696 ms | 39.88 | 0.12 | n/a | ok |
| accel | cholesky.n1024@device | f32 | 1024x1024 | 42.002 ms | 8.52 | 0.20 | n/a | ok |
| accel | cholesky.n2048@device | f32 | 2048x2048 | 182.053 ms | 15.73 | 0.18 | n/a | ok |
| accel | cholesky.n4096@device | f32 | 4096x4096 | 824.983 ms | 27.77 | 0.16 | n/a | ok |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 31.344 ms | 68.51 | 0.40 | n/a | ok |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 241.830 ms | 71.04 | 0.21 | n/a | ok |
| accel | gemm.n4096@shared | f32 | 4096x4096x4096 | 2204.181 ms | 62.35 | 0.09 | n/a | ok |
| accel | gemv.n4096@shared | f32 | n=4096 | 6.074 ms | 5.52 | 11.05 | n/a | ok |
| accel | lu.n1024@shared | f32 | 1024x1024 | 52.113 ms | 13.74 | 0.16 | n/a | ok |
| accel | lu.n2048@shared | f32 | 2048x2048 | 222.913 ms | 25.69 | 0.15 | n/a | ok |
| accel | lu.n4096@shared | f32 | 4096x4096 | 1124.622 ms | 40.74 | 0.12 | n/a | ok |
| accel | cholesky.n1024@shared | f32 | 1024x1024 | 39.068 ms | 9.16 | 0.21 | n/a | ok |
| accel | cholesky.n2048@shared | f32 | 2048x2048 | 168.991 ms | 16.94 | 0.20 | n/a | ok |
| accel | cholesky.n4096@shared | f32 | 4096x4096 | 772.860 ms | 29.64 | 0.17 | n/a | ok |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 33.889 ms | 63.37 | 0.37 | n/a | ok |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 256.136 ms | 67.07 | 0.20 | n/a | ok |
| accel | gemm.n4096@copy | f32 | 4096x4096x4096 | 2265.877 ms | 60.66 | 0.09 | n/a | ok |
| accel | gemv.n4096@copy | f32 | n=4096 | 15.184 ms | 2.21 | 4.42 | n/a | ok |
| accel | lu.n1024@copy | f32 | 1024x1024 | 62.721 ms | 11.41 | 0.13 | n/a | ok |
| accel | lu.n2048@copy | f32 | 2048x2048 | 247.753 ms | 23.11 | 0.14 | n/a | ok |
| accel | lu.n4096@copy | f32 | 4096x4096 | 1209.702 ms | 37.87 | 0.11 | n/a | ok |
| accel | cholesky.n1024@copy | f32 | 1024x1024 | 47.217 ms | 7.58 | 0.18 | n/a | ok |
| accel | cholesky.n2048@copy | f32 | 2048x2048 | 181.605 ms | 15.77 | 0.18 | n/a | ok |
| accel | cholesky.n4096@copy | f32 | 4096x4096 | 879.375 ms | 26.05 | 0.15 | n/a | ok |

Skipped in this build:

- the 268435456-byte matrix exceeds vulkan's largest buffer (134217728 bytes): `accel/gemv.n8192@device/f32`, `accel/gemv.n8192@shared/f32`, `accel/gemv.n8192@copy/f32`

