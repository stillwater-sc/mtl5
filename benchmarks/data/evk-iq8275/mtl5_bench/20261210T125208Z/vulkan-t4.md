## evk-iq8275 -- vulkan, 4 threads, class large

| | |
|---|---|
| CPU | 0xd4b (aarch64, 8 logical cores) |
| OS | Linux Qualcomm Linux Reference Distro 2.1 (6.18.44-g8d0ad3756ce7-dirty) |
| compiler | GCC 13.3.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `ae3d6775f655` |
| FMA peak (ceiling) | f64 66.5 GFLOP/s, f32 133.0 GFLOP/s |
| ... hardware, NEON | f64 66.5, f32 133.0 GFLOP/s |
| ... this build, scalar | f64 33.0, f32 33.1 GFLOP/s |
| bandwidth | read 22.7, update 24.5, triad 24.1 GB/s (ceiling 24.5) |
| last-level cache | 0 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 2 | 105% | 105% | 0 |
| blas2 | 4 | 80% | 111% | 0 |
| blas3 | 2 | 93% | 93% | 0 |
| factor | 3 | 39% | 54% | 0 |
| mixed | 3 | 32% | 38% | 0 |
| accel | 41 | 81% | 110% | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f32 | n=33554432 | 11.097 ms | 6.05 | 24.19 | 99% | ok |
| blas1 | axpy | f32 | n=33554432 | 15.587 ms | 4.31 | 25.83 | 105% | ok |
| blas2 | gemv | f32 | n=8192 | 9.908 ms | 13.55 | 27.10 | 111% | ok |
| blas2 | gemv_colmajor | f32 | n=8192 | 15.671 ms | 8.56 | 17.13 | 70% | ok |
| blas2 | trmv | f32 | n=8192 | 6.809 ms | 9.86 | 19.72 | 80% | ok |
| blas2 | trsv | f32 | n=8192 | 11.381 ms | 5.90 | 11.80 | 48% | ok |
| blas3 | gemm | f32 | 1024x1024x1024 | 17.284 ms | 124.25 | 0.73 | 93% | ok |
| blas3 | trsm | f32 | 1024x1024x1024 | 9.823 ms | 109.30 | 1.07 | 82% | ok |
| factor | lu | f32 | 1024x1024 | 13.962 ms | 51.27 | 0.60 | 39% | ok |
| factor | cholesky | f32 | 1024x1024 | 4.983 ms | 71.82 | 1.68 | 54% | ok |
| factor | lu_iterative_refine | f32>f64 | 1024x1024 | 30.705 ms | 23.31 | 0.55 | 35% | ok |
| mixed | dot | f32>f64 | n=33554432 | 28.540 ms | 2.35 | 9.41 | 38% | ok |
| mixed | gemm | f32>f64 | 1024x1024x1024 | 99.600 ms | 21.56 | 0.17 | 32% | ok |
| mixed | block_scaled_dot | i8+f32 | n=33554432, block 32 | 12.938 ms | 5.19 | 5.51 | 22% | ok |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 17.206 ms | 124.81 | 0.73 | 94% | ok |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 136.557 ms | 125.81 | 0.37 | 95% | ok |
| accel | gemm.n4096@host | f32 | 4096x4096x4096 | 1086.751 ms | 126.47 | 0.19 | 95% | ok |
| accel | gemv.n4096@host | f32 | n=4096 | 2.542 ms | 13.20 | 26.41 | 108% | ok |
| accel | gemv.n8192@host | f32 | n=8192 | 9.966 ms | 13.47 | 26.94 | 110% | ok |
| accel | lu.n1024@host | f32 | 1024x1024 | 13.934 ms | 51.37 | 0.60 | 39% | ok |
| accel | lu.n2048@host | f32 | 2048x2048 | 76.038 ms | 75.31 | 0.44 | 57% | ok |
| accel | lu.n4096@host | f32 | 4096x4096 | 537.375 ms | 85.25 | 0.25 | 64% | ok |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 5.076 ms | 70.51 | 1.65 | 53% | ok |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 30.757 ms | 93.10 | 1.09 | 70% | ok |
| accel | cholesky.n4096@host | f32 | 4096x4096 | 211.814 ms | 108.14 | 0.63 | 81% | ok |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 45.215 ms | 47.49 | 0.28 | n/a | ok |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 352.476 ms | 48.74 | 0.14 | n/a | ok |
| accel | gemm.n4096@device | f32 | 4096x4096x4096 | 3057.916 ms | 44.95 | 0.07 | n/a | ok |
| accel | gemv.n4096@device | f32 | n=4096 | 6.650 ms | 5.05 | 10.10 | n/a | ok |
| accel | lu.n1024@device | f32 | 1024x1024 | 58.510 ms | 12.23 | 0.14 | n/a | ok |
| accel | lu.n2048@device | f32 | 2048x2048 | 239.853 ms | 23.88 | 0.14 | n/a | ok |
| accel | lu.n4096@device | f32 | 4096x4096 | 1197.954 ms | 38.24 | 0.11 | n/a | ok |
| accel | cholesky.n1024@device | f32 | 1024x1024 | 45.393 ms | 7.88 | 0.18 | n/a | ok |
| accel | cholesky.n2048@device | f32 | 2048x2048 | 176.144 ms | 16.26 | 0.19 | n/a | ok |
| accel | cholesky.n4096@device | f32 | 4096x4096 | 825.027 ms | 27.76 | 0.16 | n/a | ok |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 45.260 ms | 47.45 | 0.28 | n/a | ok |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 354.858 ms | 48.41 | 0.14 | n/a | ok |
| accel | gemm.n4096@shared | f32 | 4096x4096x4096 | 3003.645 ms | 45.76 | 0.07 | n/a | ok |
| accel | gemv.n4096@shared | f32 | n=4096 | 6.438 ms | 5.21 | 10.43 | n/a | ok |
| accel | lu.n1024@shared | f32 | 1024x1024 | 47.251 ms | 15.15 | 0.18 | n/a | ok |
| accel | lu.n2048@shared | f32 | 2048x2048 | 228.015 ms | 25.12 | 0.15 | n/a | ok |
| accel | lu.n4096@shared | f32 | 4096x4096 | 1177.703 ms | 38.90 | 0.11 | n/a | ok |
| accel | cholesky.n1024@shared | f32 | 1024x1024 | 37.706 ms | 9.49 | 0.22 | n/a | ok |
| accel | cholesky.n2048@shared | f32 | 2048x2048 | 158.306 ms | 18.09 | 0.21 | n/a | ok |
| accel | cholesky.n4096@shared | f32 | 4096x4096 | 809.852 ms | 28.28 | 0.17 | n/a | ok |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 88.239 ms | 24.34 | 0.14 | n/a | ok |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 431.989 ms | 39.77 | 0.12 | n/a | ok |
| accel | gemm.n4096@copy | f32 | 4096x4096x4096 | 3222.400 ms | 42.65 | 0.06 | n/a | ok |
| accel | gemv.n4096@copy | f32 | n=4096 | 48.106 ms | 0.70 | 1.40 | n/a | ok |
| accel | lu.n1024@copy | f32 | 1024x1024 | 60.906 ms | 11.75 | 0.14 | n/a | ok |
| accel | lu.n2048@copy | f32 | 2048x2048 | 251.877 ms | 22.74 | 0.13 | n/a | ok |
| accel | lu.n4096@copy | f32 | 4096x4096 | 1305.212 ms | 35.10 | 0.10 | n/a | ok |
| accel | cholesky.n1024@copy | f32 | 1024x1024 | 49.559 ms | 7.22 | 0.17 | n/a | ok |
| accel | cholesky.n2048@copy | f32 | 2048x2048 | 202.208 ms | 14.16 | 0.17 | n/a | ok |
| accel | cholesky.n4096@copy | f32 | 4096x4096 | 920.784 ms | 24.88 | 0.15 | n/a | ok |

Skipped in this build:

- the 268435456-byte matrix exceeds vulkan's largest buffer (134217728 bytes): `accel/gemv.n8192@device/f32`, `accel/gemv.n8192@shared/f32`, `accel/gemv.n8192@copy/f32`

