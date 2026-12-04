# mtl5_bench platform characterization

Class `medium`, variants native native-fast blas, threads 1,8, CPUs 0,2,4,6,8,10,12,14, clock policy governor performance on the P-cores, turbo on; performance 800-4900 MHz on cpus 0,2,8,10,12,14; performance 800-5000 MHz on cpus 4,6, 2026-12-04T21:48:32Z.

## i7-12700k -- native, 1 thread, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 78.2 GFLOP/s, f32 156.5 GFLOP/s |
| ... hardware, AVX2+FMA | f64 78.2, f32 156.5 GFLOP/s |
| ... this build, scalar | f64 1.3, f32 1.3 GFLOP/s |
| bandwidth | read 33.0, update 38.4, triad 32.4 GB/s (ceiling 38.4) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 43% | 98% | 0 |
| blas2 | 10 | 79% | 95% | 0 |
| blas3 | 10 | 16% | 18% | 0 |
| factor | 12 | 8% | 19% | 0 |
| eigen | 10 | 6% | 12% | 0 |
| elementwise | 5 | 8% | 12% | 0 |
| sparse | 6 | 48% | 94% | 0 |
| direct | 19 | 1% | 32% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 12 | 5% | 24% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 62% | 76% | 0 |
| mg | 1 | 56% | 56% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 35% | 83% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 5.638 ms | 2.98 | 23.81 | 62% | ok |
| blas1 | dot | f32 | n=8388608 | 4.274 ms | 3.93 | 15.70 | 41% | ok |
| blas1 | axpy | f64 | n=8388608 | 6.355 ms | 2.64 | 31.68 | 82% | ok |
| blas1 | axpy | f32 | n=8388608 | 4.928 ms | 3.40 | 20.43 | 53% | ok |
| blas1 | scale | f64 | n=8388608 | 3.582 ms | 2.34 | 37.47 | 98% | ok |
| blas1 | two_norm | f64 | n=8388608 | 4.967 ms | 3.38 | 13.51 | 35% | ok |
| blas1 | one_norm | f64 | n=8388608 | 4.074 ms | 2.06 | 16.47 | 43% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 7.062 ms | 1.19 | 9.50 | 25% | ok |
| blas1 | sum | f64 | n=8388608 | 4.048 ms | 2.07 | 16.58 | 43% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 77.225 ms | 2.39 | 1.74 | 5% | ok |
| blas2 | gemv | f64 | n=4096 | 3.669 ms | 9.14 | 36.60 | 95% | ok |
| blas2 | gemv | f32 | n=4096 | 2.747 ms | 12.21 | 24.44 | 64% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 4.801 ms | 6.99 | 27.97 | 73% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 2.224 ms | 15.09 | 30.19 | 79% | ok |
| blas2 | symv | f64 | n=4096 | 3.212 ms | 10.45 | 20.92 | 54% | ok |
| blas2 | trmv | f64 | n=4096 | 2.028 ms | 8.27 | 33.12 | 86% | ok |
| blas2 | trmv | f32 | n=4096 | 1.430 ms | 11.73 | 23.49 | 61% | ok |
| blas2 | trsv | f64 | n=4096 | 1.982 ms | 8.46 | 33.89 | 88% | ok |
| blas2 | trsv | f32 | n=4096 | 1.390 ms | 12.07 | 24.17 | 63% | ok |
| blas2 | ger | f64 | n=4096 | 7.725 ms | 4.34 | 34.76 | 90% | ok |
| blas3 | gemm | f64 | 512x512x512 | 20.108 ms | 13.35 | 0.31 | 17% | ok |
| blas3 | gemm | f32 | 512x512x512 | 10.669 ms | 25.16 | 0.29 | 16% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 12.447 ms | 10.78 | 0.51 | 14% | ok |
| blas3 | symm | f64 | 512x512x512 | 19.718 ms | 13.61 | 0.32 | 17% | ok |
| blas3 | syrk | f64 | 512x512x512 | 13.693 ms | 9.80 | 0.31 | 13% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 24.238 ms | 11.08 | 0.26 | 14% | ok |
| blas3 | trmm | f64 | 512x512x512 | 9.553 ms | 14.05 | 0.55 | 18% | ok |
| blas3 | trsm | f64 | 512x512x512 | 9.706 ms | 13.83 | 0.54 | 18% | ok |
| blas3 | trsm | f32 | 512x512x512 | 5.203 ms | 25.80 | 0.50 | 16% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 13.223 ms | 0.40 | 3.21 | 8% | ok |
| factor | lu | f64 | 512x512 | 11.663 ms | 7.67 | 0.36 | 10% | ok |
| factor | lu | f32 | 512x512 | 4.257 ms | 21.02 | 0.49 | 13% | ok |
| factor | cholesky | f64 | 512x512 | 7.338 ms | 6.10 | 0.57 | 8% | ok |
| factor | cholesky | f32 | 512x512 | 6.594 ms | 6.78 | 0.32 | 4% | ok |
| factor | ldlt | f64 | 512x512 | 7.429 ms | 6.02 | 0.56 | 8% | ok |
| factor | ldlt_bk | f64 | 512x512 | 4.800 ms | 9.32 | 0.87 | 12% | ok |
| factor | qr | f64 | 512x512 | 230.074 ms | 0.78 | 0.02 | 1% | ok |
| factor | lq | f64 | 512x512 | 25.850 ms | 6.92 | 0.16 | 9% | ok |
| factor | hessenberg | f64 | 512x512 | 268.312 ms | 1.67 | 0.02 | 2% | ok |
| factor | householder | f64 | 512x512 | 1.610 ms | 0.65 | 2.61 | 7%\* | ok |
| factor | inv | f64 | 512x512 | 55.073 ms | 4.87 | 0.08 | 6% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 6.043 ms | 14.81 | 0.69 | 19% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 17.916 ms | 1.25 | 0.06 | 2% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 58.882 ms | 2.56 | 0.02 | 3% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 760.034 ms | 0.20 | 0.00 | 0% | ok |
| eigen | eigenvalue | f64 | 256x256 | 32.600 ms | 5.15 | 0.03 | 7% | ok |
| eigen | schur | f64 | 256x256 | 83.167 ms | 5.04 | 0.01 | 6% | ok |
| eigen | svd | f64 | 256x256 | 109.734 ms | 3.36 | 0.01 | 4% | ok |
| eigen | expm | f64 | 256x256 | 26.652 ms | 9.44 | 0.04 | 12% | ok |
| eigen | sqrtm | f64 | 256x256 | 92.998 ms | 5.41 | 0.01 | 7% | ok |
| eigen | logm | f64 | 256x256 | 150.248 ms | 3.91 | 0.01 | 5% | ok |
| eigen | sylvester | f64 | 256x256 | 191.565 ms | 5.25 | 0.01 | 7% | ok |
| elementwise | exp | f64 | n=8388608 | 39.802 ms | 0.21 | 3.37 | 9% | ok |
| elementwise | log | f64 | n=8388608 | 46.261 ms | 0.18 | 2.90 | 8% | ok |
| elementwise | sin | f64 | n=8388608 | 60.705 ms | 0.14 | 2.21 | 6% | ok |
| elementwise | sqrt | f64 | n=8388608 | 29.794 ms | 0.28 | 4.50 | 12% | ok |
| elementwise | erf | f64 | n=8388608 | 203.822 ms | 0.04 | 0.66 | 2% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.753 ms | 3.48 | 36.17 | 94% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.920 ms | 2.84 | 29.59 | 77% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 4.751 ms | 8.81 | 18.53 | 48% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 5.124 ms | 0.64 | 2.24 | 6%\* | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 454.589 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.326 ms | 1.51 | 12.55 | 33%\* | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 14.529 ms | 0.77 | 0.05 | 1% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 25.005 ms | 0.45 | 0.03 | 1% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 8.430 ms | 1.33 | 0.09 | 2% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 39.905 ms | 0.56 | 0.02 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 44.446 ms | 0.50 | 0.02 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 16.740 ms | 1.34 | 0.04 | 2% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 25.086 ms | 0.08 | 0.01 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.396 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.991 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 58.119 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.186 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 15.334 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.113 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.326 ms | 0.91 | 0.06 | 1% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.247 ms | 3.06 | 12.24 | 32%\* | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.107 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.102 ms | 2.73 | 0.18 | 3% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.251 ms | 3.02 | 12.06 | 31%\* | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.114 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 36.983 ms | 0.60 | 0.02 | 1% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.642 ms | 1.18 | 4.71 | 12%\* | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.472 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 38.610 ms | 0.58 | 0.02 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.627 ms | 1.21 | 4.82 | 13%\* | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 4.925 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 205.367 ms | 1.50 | 0.00 | 2% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.491 ms | 2.26 | 9.04 | 24%\* | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 9.664 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 60.595 ms | 5.09 | 0.01 | 7% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.489 ms | 2.26 | 9.05 | 24%\* | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.882 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 555.401 ms | 1.11 | 0.00 | 1% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.574 ms | 0.44 | 1.78 | 5%\* | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.267 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 453.785 ms | 1.36 | 0.00 | 2% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.594 ms | 0.44 | 1.77 | 5%\* | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 31.320 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 35.010 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 23.128 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 12.594 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 15.120 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 14.147 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 27.671 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 25.345 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 14.368 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 18.210 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 16.674 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 16.140 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 19.081 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.043 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 1.553 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 11.430 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 1.090 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 1.020 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.027 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.739 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 1.003 ms | 2.61 | 29.23 | 76% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.224 ms | 2.14 | 23.95 | 62% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.565 ms | 1.67 | 18.73 | 49% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.474 ms | 2.85 | 21.57 | 56% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 30.238 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 31.346 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 33.866 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 4.984 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 4.923 ms | 3.41 | 13.63 | 35% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 39.033 ms | 6.88 | 0.11 | 9% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.562 ms | 29.85 | 31.71 | 83%\* | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.354 ms | 7.13 | 28.51 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.999 ms | 16.80 | 33.60 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.726 ms | 9.72 | 9.72 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.726 ms | 9.72 | 9.72 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 17.465 ms | 15.37 | 0.18 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 20.832 ms | 12.89 | 0.10 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 10.236 ms | 26.22 | 0.15 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 10.238 ms | 26.22 | 0.15 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 26.872 ms | 9.99 | 0.06 | n/a | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

## i7-12700k -- native, 8 threads, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 600.5 GFLOP/s, f32 1200.3 GFLOP/s |
| ... hardware, AVX2+FMA | f64 600.5, f32 1200.3 GFLOP/s |
| ... this build, scalar | f64 9.9, f32 9.9 GFLOP/s |
| bandwidth | read 83.4, update 77.6, triad 76.2 GB/s (ceiling 83.4) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 88% | 123% | 0 | 29% |
| blas2 | 10 | 41% | 136% | 0 | 13% |
| blas3 | 10 | 2% | 15% | 0 | 13% |
| factor | 12 | 2% | 12% | 0 | 14% |
| eigen | 10 | 1% | 4% | 0 | 13% |
| elementwise | 5 | 4% | 6% | 0 | 13% |
| sparse | 6 | 35% | 293% | 0 | 13% |
| direct | 19 | 0% | 14% | 0 | 12% |
| ordering | 5 | n/a | n/a | 0 | 12% |
| direct3d | 12 | 2% | 9% | 0 | 12% |
| krylov | 13 | n/a | n/a | 0 | 13% |
| pc | 7 | n/a | n/a | 0 | 13% |
| smoother | 3 | 29% | 34% | 0 | 12% |
| mg | 1 | 25% | 25% | 0 | 12% |
| sparse_eig | 4 | n/a | n/a | 0 | 13% |
| mixed | 3 | 17% | 38% | 0 | 13% |
| integer | 9 | n/a | n/a | 0 | 92% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 1.395 ms | 12.03 | 96.21 | 115% | ok | 4.0x (51%) |
| blas1 | dot | f32 | n=8388608 | 0.653 ms | 25.67 | 102.69 | 123% | ok | 6.5x (82%) |
| blas1 | axpy | f64 | n=8388608 | 2.732 ms | 6.14 | 73.69 | 88% | ok | 2.3x (29%) |
| blas1 | axpy | f32 | n=8388608 | 1.373 ms | 12.22 | 73.34 | 88% | ok | 3.6x (45%) |
| blas1 | scale | f64 | n=8388608 | 1.780 ms | 4.71 | 75.40 | 90% | ok | 2.0x (25%) |
| blas1 | two_norm | f64 | n=8388608 | 0.746 ms | 22.48 | 89.93 | 108% | ok | 6.7x (83%) |
| blas1 | one_norm | f64 | n=8388608 | 4.100 ms | 2.05 | 16.37 | 20% | ok | 1.0x (12%) |
| blas1 | infinity_norm | f64 | n=8388608 | 6.967 ms | 1.20 | 9.63 | 12% | ok | 1.0x (13%) |
| blas1 | sum | f64 | n=8388608 | 3.973 ms | 2.11 | 16.89 | 20% | ok | 1.0x (13%) |
| blas1 | dot_k3 | f64 | n=8388608 | 76.750 ms | 2.40 | 1.75 | 2% | ok | 1.0x (13%) |
| blas2 | gemv | f64 | n=4096 | 1.462 ms | 22.95 | 91.84 | 110% | ok | 2.5x (31%) |
| blas2 | gemv | f32 | n=4096 | 0.590 ms | 56.83 | 113.72 | 136% | ok | 4.7x (58%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 1.581 ms | 21.22 | 84.92 | 102% | ok | 3.0x (38%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 0.864 ms | 38.84 | 77.72 | 93% | ok | 2.6x (32%) |
| blas2 | symv | f64 | n=4096 | 3.520 ms | 9.53 | 19.08 | 23% | ok | 0.9x (11%) |
| blas2 | trmv | f64 | n=4096 | 2.009 ms | 8.35 | 33.44 | 40% | ok | 1.0x (13%) |
| blas2 | trmv | f32 | n=4096 | 1.446 ms | 11.60 | 23.22 | 28% | ok | 1.0x (12%) |
| blas2 | trsv | f64 | n=4096 | 1.955 ms | 8.58 | 34.35 | 41% | ok | 1.0x (13%) |
| blas2 | trsv | f32 | n=4096 | 1.412 ms | 11.88 | 23.79 | 29% | ok | 1.0x (12%) |
| blas2 | ger | f64 | n=4096 | 7.766 ms | 4.32 | 34.57 | 41% | ok | 1.0x (12%) |
| blas3 | gemm | f64 | 512x512x512 | 2.906 ms | 92.36 | 2.16 | 15% | ok | 6.9x (86%) |
| blas3 | gemm | f32 | 512x512x512 | 1.549 ms | 173.28 | 2.03 | 14% | ok | 6.9x (86%) |
| blas3 | gemmt | f64 | 512x512x512 | 12.009 ms | 11.18 | 0.52 | 2% | ok | 1.0x (13%) |
| blas3 | symm | f64 | 512x512x512 | 21.828 ms | 12.30 | 0.29 | 2% | ok | 0.9x (11%) |
| blas3 | syrk | f64 | 512x512x512 | 13.005 ms | 10.32 | 0.32 | 2% | ok | 1.1x (13%) |
| blas3 | syr2k | f64 | 512x512x512 | 20.576 ms | 13.05 | 0.31 | 2% | ok | 1.2x (15%) |
| blas3 | trmm | f64 | 512x512x512 | 10.872 ms | 12.35 | 0.48 | 2% | ok | 0.9x (11%) |
| blas3 | trsm | f64 | 512x512x512 | 10.974 ms | 12.23 | 0.48 | 2% | ok | 0.9x (11%) |
| blas3 | trsm | f32 | 512x512x512 | 5.797 ms | 23.15 | 0.45 | 2% | ok | 0.9x (11%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 13.227 ms | 0.40 | 3.21 | 4% | ok | 1.0x (12%) |
| factor | lu | f64 | 512x512 | 7.141 ms | 12.53 | 0.59 | 2% | ok | 1.6x (20%) |
| factor | lu | f32 | 512x512 | 3.760 ms | 23.80 | 0.56 | 2% | ok | 1.1x (14%) |
| factor | cholesky | f64 | 512x512 | 7.142 ms | 6.26 | 0.59 | 1% | ok | 1.0x (13%) |
| factor | cholesky | f32 | 512x512 | 6.471 ms | 6.91 | 0.32 | 1% | ok | 1.0x (13%) |
| factor | ldlt | f64 | 512x512 | 7.238 ms | 6.18 | 0.58 | 1% | ok | 1.0x (13%) |
| factor | ldlt_bk | f64 | 512x512 | 4.716 ms | 9.49 | 0.89 | 2% | ok | 1.0x (13%) |
| factor | qr | f64 | 512x512 | 125.488 ms | 1.43 | 0.03 | 0% | ok | 1.8x (23%) |
| factor | lq | f64 | 512x512 | 16.542 ms | 10.82 | 0.25 | 2% | ok | 1.6x (20%) |
| factor | hessenberg | f64 | 512x512 | 157.442 ms | 2.84 | 0.03 | 0% | ok | 1.7x (21%) |
| factor | householder | f64 | 512x512 | 0.424 ms | 2.47 | 9.88 | 12%\* | ok | 3.8x (47%) |
| factor | inv | f64 | 512x512 | 48.499 ms | 5.53 | 0.09 | 1% | ok | 1.1x (14%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 5.518 ms | 16.22 | 0.76 | 3% | ok | 1.1x (14%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 17.739 ms | 1.26 | 0.06 | 0% | ok | 1.0x (13%) |
| eigen | eigen_symmetric | f64 | 256x256 | 59.433 ms | 2.54 | 0.02 | 0% | ok | 1.0x (12%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 765.083 ms | 0.20 | 0.00 | 0% | ok | 1.0x (12%) |
| eigen | eigenvalue | f64 | 256x256 | 32.953 ms | 5.09 | 0.03 | 1% | ok | 1.0x (12%) |
| eigen | schur | f64 | 256x256 | 84.810 ms | 4.95 | 0.01 | 1% | ok | 1.0x (12%) |
| eigen | svd | f64 | 256x256 | 108.083 ms | 3.41 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | expm | f64 | 256x256 | 11.015 ms | 22.85 | 0.10 | 4% | ok | 2.4x (30%) |
| eigen | sqrtm | f64 | 256x256 | 88.685 ms | 5.68 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | logm | f64 | 256x256 | 120.159 ms | 4.89 | 0.01 | 1% | ok | 1.3x (16%) |
| eigen | sylvester | f64 | 256x256 | 182.558 ms | 5.51 | 0.01 | 1% | ok | 1.0x (13%) |
| elementwise | exp | f64 | n=8388608 | 39.303 ms | 0.21 | 3.41 | 4% | ok | 1.0x (13%) |
| elementwise | log | f64 | n=8388608 | 45.733 ms | 0.18 | 2.93 | 4% | ok | 1.0x (13%) |
| elementwise | sin | f64 | n=8388608 | 59.991 ms | 0.14 | 2.24 | 3% | ok | 1.0x (13%) |
| elementwise | sqrt | f64 | n=8388608 | 29.009 ms | 0.29 | 4.63 | 6% | ok | 1.0x (13%) |
| elementwise | erf | f64 | n=8388608 | 207.095 ms | 0.04 | 0.65 | 1% | ok | 1.0x (12%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.112 ms | 23.46 | 244.03 | 293% ! | ok | 6.7x (84%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.941 ms | 2.78 | 28.93 | 35% | ok | 1.0x (12%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 1.369 ms | 30.60 | 64.33 | 77% | ok | 3.5x (43%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 5.092 ms | 0.64 | 2.26 | 3%\* | ok | 1.0x (13%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 459.555 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.553 ms | 1.29 | 10.72 | 13%\* | ok | 0.9x (11%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 15.160 ms | 0.74 | 0.05 | 0% | ok | 1.0x (12%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 26.284 ms | 0.43 | 0.03 | 0% | ok | 1.0x (12%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 8.580 ms | 1.30 | 0.09 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 41.155 ms | 0.54 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 45.640 ms | 0.49 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 21.748 ms | 1.03 | 0.03 | 0% | ok | 0.8x (10%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 25.389 ms | 0.07 | 0.01 | 0% | ok | 1.0x (12%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.463 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.957 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 58.462 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.187 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 15.259 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.134 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.535 ms | 0.89 | 0.06 | 0% | ok | 1.0x (12%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.261 ms | 2.90 | 11.59 | 14%\* | ok | 0.9x (12%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.069 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.083 ms | 2.74 | 0.18 | 0% | ok | 1.0x (13%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.260 ms | 2.90 | 11.62 | 14%\* | ok | 1.0x (12%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.115 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 37.000 ms | 0.60 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.667 ms | 1.13 | 4.54 | 5%\* | ok | 1.0x (12%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.427 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 39.770 ms | 0.56 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.637 ms | 1.19 | 4.75 | 6%\* | ok | 1.0x (12%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 4.966 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 209.400 ms | 1.47 | 0.00 | 0% | ok | 1.0x (12%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.759 ms | 1.92 | 7.66 | 9%\* | ok | 0.8x (11%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 10.185 ms | 0.00 | 0.00 | n/a | ok | 0.9x (12%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 68.060 ms | 4.53 | 0.01 | 1% | ok | 0.9x (11%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.841 ms | 1.83 | 7.32 | 9%\* | ok | 0.8x (10%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.921 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 545.282 ms | 1.13 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.795 ms | 0.43 | 1.73 | 2%\* | ok | 1.0x (12%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.118 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 458.960 ms | 1.34 | 0.00 | 0% | ok | 1.0x (12%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.784 ms | 0.43 | 1.73 | 2%\* | ok | 1.0x (12%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 30.758 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 34.030 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 22.555 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 12.512 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 14.938 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 13.836 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 27.101 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 24.834 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 14.035 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 17.888 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 16.339 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 15.970 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 18.661 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.039 ms | 0.00 | 0.00 | n/a | ok | 1.1x (14%) |
| pc | ilu_0 | f64 | 128^2 grid | 1.542 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ilut | f64 | 128^2 grid | 11.419 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ic_0 | f64 | 128^2 grid | 1.082 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ildl | f64 | 128^2 grid | 1.009 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ssor | f64 | 128^2 grid | 0.026 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.733 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 1.031 ms | 2.54 | 28.45 | 34% | ok | 1.0x (12%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.221 ms | 2.14 | 24.03 | 29% | ok | 1.0x (13%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.568 ms | 1.67 | 18.70 | 22% | ok | 1.0x (12%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.673 ms | 2.81 | 21.26 | 25% | ok | 1.0x (12%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 29.403 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 30.574 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 33.423 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 4.984 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| mixed | dot | f32>f64 | n=8388608 | 4.871 ms | 3.44 | 13.78 | 17% | ok | 1.0x (13%) |
| mixed | gemm | f32>f64 | 512x512x512 | 5.248 ms | 51.15 | 0.80 | 9% | ok | 7.4x (93%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.557 ms | 30.14 | 32.02 | 38%\* | ok | 1.0x (13%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.318 ms | 7.24 | 28.95 | n/a | ok | 1.0x (13%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.988 ms | 16.98 | 33.96 | n/a | ok | 1.0x (13%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.720 ms | 9.75 | 9.75 | n/a | ok | 1.0x (13%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.720 ms | 9.75 | 9.75 | n/a | ok | 1.0x (13%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 2.383 ms | 112.66 | 1.32 | n/a | ok | 7.3x (92%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 2.773 ms | 96.81 | 0.76 | n/a | ok | 7.5x (94%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 1.360 ms | 197.39 | 1.16 | n/a | ok | 7.5x (94%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 1.357 ms | 197.76 | 1.16 | n/a | ok | 7.5x (94%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 3.559 ms | 75.42 | 0.44 | n/a | ok | 7.5x (94%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

## i7-12700k -- native-fast, 1 thread, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG [MTL5_NATIVE_ARCH=ON]`, SIMD AVX2 |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 78.2 GFLOP/s, f32 156.4 GFLOP/s |
| ... hardware, AVX2+FMA | f64 78.0, f32 156.0 GFLOP/s |
| ... this build, AVX2 | f64 78.2, f32 156.4 GFLOP/s |
| bandwidth | read 37.4, update 41.1, triad 31.1 GB/s (ceiling 41.1) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 84% | 100% | 0 |
| blas2 | 10 | 89% | 94% | 0 |
| blas3 | 10 | 66% | 89% | 0 |
| factor | 12 | 8% | 24% | 0 |
| eigen | 10 | 7% | 27% | 0 |
| elementwise | 5 | 7% | 11% | 0 |
| sparse | 6 | 52% | 81% | 0 |
| direct | 19 | 1% | 29% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 12 | 4% | 22% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 58% | 72% | 0 |
| mg | 1 | 52% | 52% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 81% | 133% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 3.866 ms | 4.34 | 34.72 | 84% | ok |
| blas1 | dot | f32 | n=8388608 | 1.810 ms | 9.27 | 37.09 | 90% | ok |
| blas1 | axpy | f64 | n=8388608 | 4.958 ms | 3.38 | 40.61 | 99% | ok |
| blas1 | axpy | f32 | n=8388608 | 2.436 ms | 6.89 | 41.33 | 100% | ok |
| blas1 | scale | f64 | n=8388608 | 3.563 ms | 2.35 | 37.67 | 92% | ok |
| blas1 | two_norm | f64 | n=8388608 | 2.315 ms | 7.25 | 28.98 | 70% | ok |
| blas1 | one_norm | f64 | n=8388608 | 4.204 ms | 2.00 | 15.96 | 39% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 7.204 ms | 1.16 | 9.32 | 23% | ok |
| blas1 | sum | f64 | n=8388608 | 4.078 ms | 2.06 | 16.46 | 40% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 74.072 ms | 2.49 | 1.81 | 4% | ok |
| blas2 | gemv | f64 | n=4096 | 3.583 ms | 9.36 | 37.48 | 91% | ok |
| blas2 | gemv | f32 | n=4096 | 1.735 ms | 19.34 | 38.71 | 94% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 3.650 ms | 9.19 | 36.79 | 89% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 1.791 ms | 18.74 | 37.50 | 91% | ok |
| blas2 | symv | f64 | n=4096 | 3.042 ms | 11.03 | 22.09 | 54% | ok |
| blas2 | trmv | f64 | n=4096 | 1.876 ms | 8.95 | 35.82 | 87% | ok |
| blas2 | trmv | f32 | n=4096 | 0.906 ms | 18.51 | 37.06 | 90% | ok |
| blas2 | trsv | f64 | n=4096 | 1.897 ms | 8.85 | 35.42 | 86% | ok |
| blas2 | trsv | f32 | n=4096 | 0.916 ms | 18.31 | 36.66 | 89% | ok |
| blas2 | ger | f64 | n=4096 | 7.348 ms | 4.57 | 36.54 | 89% | ok |
| blas3 | gemm | f64 | 512x512x512 | 3.894 ms | 68.93 | 1.62 | 88% | ok |
| blas3 | gemm | f32 | 512x512x512 | 1.920 ms | 139.83 | 1.64 | 89% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 2.680 ms | 50.08 | 2.35 | 64% | ok |
| blas3 | symm | f64 | 512x512x512 | 4.066 ms | 66.03 | 1.55 | 84% | ok |
| blas3 | syrk | f64 | 512x512x512 | 2.582 ms | 51.97 | 1.62 | 66% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 5.030 ms | 53.37 | 1.25 | 68% | ok |
| blas3 | trmm | f64 | 512x512x512 | 2.663 ms | 50.41 | 1.97 | 64% | ok |
| blas3 | trsm | f64 | 512x512x512 | 2.818 ms | 47.63 | 1.86 | 61% | ok |
| blas3 | trsm | f32 | 512x512x512 | 1.303 ms | 103.00 | 2.01 | 66% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 13.410 ms | 0.40 | 3.17 | 8% | ok |
| factor | lu | f64 | 512x512 | 11.760 ms | 7.61 | 0.36 | 10% | ok |
| factor | lu | f32 | 512x512 | 3.434 ms | 26.06 | 0.61 | 17% | ok |
| factor | cholesky | f64 | 512x512 | 7.519 ms | 5.95 | 0.56 | 8% | ok |
| factor | cholesky | f32 | 512x512 | 6.844 ms | 6.54 | 0.31 | 4% | ok |
| factor | ldlt | f64 | 512x512 | 7.295 ms | 6.13 | 0.57 | 8% | ok |
| factor | ldlt_bk | f64 | 512x512 | 4.567 ms | 9.80 | 0.92 | 13% | ok |
| factor | qr | f64 | 512x512 | 236.169 ms | 0.76 | 0.02 | 1% | ok |
| factor | lq | f64 | 512x512 | 23.702 ms | 7.55 | 0.18 | 10% | ok |
| factor | hessenberg | f64 | 512x512 | 268.576 ms | 1.67 | 0.02 | 2% | ok |
| factor | householder | f64 | 512x512 | 1.597 ms | 0.66 | 2.63 | 6%\* | ok |
| factor | inv | f64 | 512x512 | 55.332 ms | 4.85 | 0.08 | 6% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 4.677 ms | 19.13 | 0.90 | 24% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 16.691 ms | 1.34 | 0.06 | 2% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 57.339 ms | 2.63 | 0.02 | 3% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 760.119 ms | 0.20 | 0.00 | 0% | ok |
| eigen | eigenvalue | f64 | 256x256 | 30.554 ms | 5.49 | 0.03 | 7% | ok |
| eigen | schur | f64 | 256x256 | 79.710 ms | 5.26 | 0.01 | 7% | ok |
| eigen | svd | f64 | 256x256 | 92.768 ms | 3.98 | 0.01 | 5% | ok |
| eigen | expm | f64 | 256x256 | 11.702 ms | 21.51 | 0.09 | 27% | ok |
| eigen | sqrtm | f64 | 256x256 | 84.965 ms | 5.92 | 0.01 | 8% | ok |
| eigen | logm | f64 | 256x256 | 117.781 ms | 4.99 | 0.01 | 6% | ok |
| eigen | sylvester | f64 | 256x256 | 175.210 ms | 5.75 | 0.01 | 7% | ok |
| elementwise | exp | f64 | n=8388608 | 41.121 ms | 0.20 | 3.26 | 8% | ok |
| elementwise | log | f64 | n=8388608 | 47.514 ms | 0.18 | 2.82 | 7% | ok |
| elementwise | sin | f64 | n=8388608 | 61.845 ms | 0.14 | 2.17 | 5% | ok |
| elementwise | sqrt | f64 | n=8388608 | 30.927 ms | 0.27 | 4.34 | 11% | ok |
| elementwise | erf | f64 | n=8388608 | 204.538 ms | 0.04 | 0.66 | 2% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.816 ms | 3.21 | 33.37 | 81% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.975 ms | 2.68 | 27.92 | 68% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 4.114 ms | 10.18 | 21.40 | 52% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 5.055 ms | 0.64 | 2.28 | 6%\* | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 449.871 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.638 ms | 1.23 | 10.17 | 25%\* | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 25.273 ms | 0.44 | 0.03 | 1% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 41.529 ms | 0.27 | 0.02 | 0% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 16.745 ms | 0.67 | 0.04 | 1% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 68.491 ms | 0.33 | 0.01 | 0% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 68.594 ms | 0.33 | 0.01 | 0% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 17.523 ms | 1.28 | 0.04 | 2% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 25.555 ms | 0.07 | 0.01 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.477 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 5.088 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 58.722 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.193 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 15.603 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.129 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.469 ms | 0.90 | 0.06 | 1% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.251 ms | 3.01 | 12.04 | 29%\* | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.116 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.605 ms | 2.43 | 0.16 | 3% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.272 ms | 2.78 | 11.13 | 27%\* | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.118 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 36.107 ms | 0.62 | 0.02 | 1% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.643 ms | 1.18 | 4.70 | 11%\* | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.478 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 38.054 ms | 0.59 | 0.02 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.650 ms | 1.16 | 4.65 | 11%\* | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 5.013 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 203.930 ms | 1.51 | 0.00 | 2% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.495 ms | 2.25 | 9.01 | 22%\* | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 9.843 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 68.549 ms | 4.50 | 0.01 | 6% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.733 ms | 1.94 | 7.77 | 19%\* | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.996 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 533.453 ms | 1.16 | 0.00 | 1% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.618 ms | 0.44 | 1.77 | 4%\* | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.439 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 696.993 ms | 0.89 | 0.00 | 1% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.582 ms | 0.44 | 1.78 | 4%\* | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 28.461 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 30.628 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 21.020 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 11.667 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 13.862 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 13.686 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 20.005 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 22.953 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 13.810 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 15.528 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 14.193 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 13.355 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 14.588 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.036 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 1.562 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 12.060 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 1.098 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 1.044 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.030 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.727 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.997 ms | 2.63 | 29.43 | 72% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.222 ms | 2.14 | 24.00 | 58% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.423 ms | 1.84 | 20.61 | 50% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.620 ms | 2.82 | 21.34 | 52% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 28.955 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 29.467 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 33.361 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 4.590 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 2.018 ms | 8.31 | 33.25 | 81% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 6.012 ms | 44.65 | 0.70 | 57% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.326 ms | 51.44 | 54.66 | 133%\* | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.922 ms | 8.73 | 34.92 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.778 ms | 21.58 | 43.15 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.291 ms | 57.66 | 57.66 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.284 ms | 59.07 | 59.07 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 3.966 ms | 67.69 | 0.79 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 5.622 ms | 47.75 | 0.37 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 5.664 ms | 47.39 | 0.28 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 2.132 ms | 125.92 | 0.74 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 1.912 ms | 140.39 | 0.82 | n/a | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

## i7-12700k -- native-fast, 8 threads, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG [MTL5_NATIVE_ARCH=ON]`, SIMD AVX2 |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 600.1 GFLOP/s, f32 1200.0 GFLOP/s |
| ... hardware, AVX2+FMA | f64 600.1, f32 1199.9 GFLOP/s |
| ... this build, AVX2 | f64 599.9, f32 1200.0 GFLOP/s |
| bandwidth | read 81.6, update 78.6, triad 76.6 GB/s (ceiling 81.6) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 93% | 148% | 0 | 24% |
| blas2 | 10 | 48% | 146% | 0 | 13% |
| blas3 | 10 | 17% | 60% | 0 | 25% |
| factor | 12 | 2% | 11% | 0 | 14% |
| eigen | 10 | 1% | 4% | 0 | 12% |
| elementwise | 5 | 3% | 5% | 0 | 12% |
| sparse | 6 | 35% | 296% | 0 | 13% |
| direct | 19 | 0% | 13% | 0 | 13% |
| ordering | 5 | n/a | n/a | 0 | 13% |
| direct3d | 12 | 1% | 4% | 0 | 8% |
| krylov | 13 | n/a | n/a | 0 | 13% |
| pc | 7 | n/a | n/a | 0 | 13% |
| smoother | 3 | 29% | 35% | 0 | 12% |
| mg | 1 | 27% | 27% | 0 | 13% |
| sparse_eig | 4 | n/a | n/a | 0 | 13% |
| mixed | 3 | 49% | 72% | 0 | 14% |
| integer | 9 | n/a | n/a | 0 | 78% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 1.422 ms | 11.80 | 94.39 | 116% | ok | 2.7x (34%) |
| blas1 | dot | f32 | n=8388608 | 0.555 ms | 30.22 | 120.89 | 148% | ok | 3.3x (41%) |
| blas1 | axpy | f64 | n=8388608 | 2.682 ms | 6.26 | 75.07 | 92% | ok | 1.8x (23%) |
| blas1 | axpy | f32 | n=8388608 | 1.259 ms | 13.33 | 79.96 | 98% | ok | 1.9x (24%) |
| blas1 | scale | f64 | n=8388608 | 1.770 ms | 4.74 | 75.81 | 93% | ok | 2.0x (25%) |
| blas1 | two_norm | f64 | n=8388608 | 0.573 ms | 29.30 | 117.18 | 144% | ok | 4.0x (51%) |
| blas1 | one_norm | f64 | n=8388608 | 4.024 ms | 2.08 | 16.68 | 20% | ok | 1.0x (13%) |
| blas1 | infinity_norm | f64 | n=8388608 | 6.973 ms | 1.20 | 9.62 | 12% | ok | 1.0x (13%) |
| blas1 | sum | f64 | n=8388608 | 3.972 ms | 2.11 | 16.90 | 21% | ok | 1.0x (13%) |
| blas1 | dot_k3 | f64 | n=8388608 | 74.166 ms | 2.49 | 1.81 | 2% | ok | 1.0x (12%) |
| blas2 | gemv | f64 | n=4096 | 1.424 ms | 23.56 | 94.30 | 116% | ok | 2.5x (31%) |
| blas2 | gemv | f32 | n=4096 | 0.564 ms | 59.46 | 118.98 | 146% | ok | 3.1x (38%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 1.471 ms | 22.81 | 91.27 | 112% | ok | 2.5x (31%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 0.726 ms | 46.19 | 92.42 | 113% | ok | 2.5x (31%) |
| blas2 | symv | f64 | n=4096 | 2.983 ms | 11.25 | 22.52 | 28% | ok | 1.0x (13%) |
| blas2 | trmv | f64 | n=4096 | 1.833 ms | 9.15 | 36.64 | 45% | ok | 1.0x (13%) |
| blas2 | trmv | f32 | n=4096 | 0.859 ms | 19.52 | 39.08 | 48% | ok | 1.1x (13%) |
| blas2 | trsv | f64 | n=4096 | 1.803 ms | 9.31 | 37.26 | 46% | ok | 1.1x (13%) |
| blas2 | trsv | f32 | n=4096 | 0.870 ms | 19.29 | 38.61 | 47% | ok | 1.1x (13%) |
| blas2 | ger | f64 | n=4096 | 7.164 ms | 4.68 | 37.48 | 46% | ok | 1.0x (13%) |
| blas3 | gemm | f64 | 512x512x512 | 0.744 ms | 360.84 | 8.46 | 60% | ok | 5.2x (65%) |
| blas3 | gemm | f32 | 512x512x512 | 0.376 ms | 713.41 | 8.36 | 59% | ok | 5.1x (64%) |
| blas3 | gemmt | f64 | 512x512x512 | 1.257 ms | 106.79 | 5.01 | 18% | ok | 2.1x (27%) |
| blas3 | symm | f64 | 512x512x512 | 0.941 ms | 285.40 | 6.69 | 48% | ok | 4.3x (54%) |
| blas3 | syrk | f64 | 512x512x512 | 1.289 ms | 104.13 | 3.25 | 17% | ok | 2.0x (25%) |
| blas3 | syr2k | f64 | 512x512x512 | 2.796 ms | 96.01 | 2.25 | 16% | ok | 1.8x (22%) |
| blas3 | trmm | f64 | 512x512x512 | 1.527 ms | 87.91 | 3.43 | 15% | ok | 1.7x (22%) |
| blas3 | trsm | f64 | 512x512x512 | 2.219 ms | 60.49 | 2.36 | 10% | ok | 1.3x (16%) |
| blas3 | trsm | f32 | 512x512x512 | 1.054 ms | 127.30 | 2.49 | 11% | ok | 1.2x (15%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 13.930 ms | 0.38 | 3.05 | 4% | ok | 1.0x (12%) |
| factor | lu | f64 | 512x512 | 6.285 ms | 14.24 | 0.67 | 2% | ok | 1.9x (23%) |
| factor | lu | f32 | 512x512 | 3.122 ms | 28.66 | 0.67 | 2% | ok | 1.1x (14%) |
| factor | cholesky | f64 | 512x512 | 7.155 ms | 6.25 | 0.59 | 1% | ok | 1.1x (13%) |
| factor | cholesky | f32 | 512x512 | 6.572 ms | 6.81 | 0.32 | 1% | ok | 1.0x (13%) |
| factor | ldlt | f64 | 512x512 | 7.257 ms | 6.16 | 0.58 | 1% | ok | 1.0x (13%) |
| factor | ldlt_bk | f64 | 512x512 | 4.383 ms | 10.21 | 0.96 | 2% | ok | 1.0x (13%) |
| factor | qr | f64 | 512x512 | 134.580 ms | 1.33 | 0.03 | 0% | ok | 1.8x (22%) |
| factor | lq | f64 | 512x512 | 14.500 ms | 12.34 | 0.29 | 2% | ok | 1.6x (20%) |
| factor | hessenberg | f64 | 512x512 | 159.078 ms | 2.81 | 0.03 | 0% | ok | 1.7x (21%) |
| factor | householder | f64 | 512x512 | 0.458 ms | 2.29 | 9.15 | 11%\* | ok | 3.5x (44%) |
| factor | inv | f64 | 512x512 | 50.428 ms | 5.32 | 0.08 | 1% | ok | 1.1x (14%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 4.408 ms | 20.30 | 0.95 | 3% | ok | 1.1x (13%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 17.361 ms | 1.29 | 0.06 | 0% | ok | 1.0x (12%) |
| eigen | eigen_symmetric | f64 | 256x256 | 57.876 ms | 2.61 | 0.02 | 0% | ok | 1.0x (12%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 762.298 ms | 0.20 | 0.00 | 0% | ok | 1.0x (12%) |
| eigen | eigenvalue | f64 | 256x256 | 31.016 ms | 5.41 | 0.03 | 1% | ok | 1.0x (12%) |
| eigen | schur | f64 | 256x256 | 80.629 ms | 5.20 | 0.01 | 1% | ok | 1.0x (12%) |
| eigen | svd | f64 | 256x256 | 91.237 ms | 4.05 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | expm | f64 | 256x256 | 9.709 ms | 25.92 | 0.11 | 4% | ok | 1.2x (15%) |
| eigen | sqrtm | f64 | 256x256 | 85.822 ms | 5.86 | 0.01 | 1% | ok | 1.0x (12%) |
| eigen | logm | f64 | 256x256 | 114.473 ms | 5.13 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | sylvester | f64 | 256x256 | 176.969 ms | 5.69 | 0.01 | 1% | ok | 1.0x (12%) |
| elementwise | exp | f64 | n=8388608 | 42.052 ms | 0.20 | 3.19 | 4% | ok | 1.0x (12%) |
| elementwise | log | f64 | n=8388608 | 48.230 ms | 0.17 | 2.78 | 3% | ok | 1.0x (12%) |
| elementwise | sin | f64 | n=8388608 | 62.978 ms | 0.13 | 2.13 | 3% | ok | 1.0x (12%) |
| elementwise | sqrt | f64 | n=8388608 | 30.646 ms | 0.27 | 4.38 | 5% | ok | 1.0x (13%) |
| elementwise | erf | f64 | n=8388608 | 210.335 ms | 0.04 | 0.64 | 1% | ok | 1.0x (12%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.113 ms | 23.21 | 241.52 | 296% ! | ok | 7.2x (90%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.961 ms | 2.72 | 28.34 | 35% | ok | 1.0x (13%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 1.326 ms | 31.57 | 66.38 | 81% | ok | 3.1x (39%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.891 ms | 0.67 | 2.35 | 3%\* | ok | 1.0x (13%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 459.388 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.591 ms | 1.26 | 10.46 | 13%\* | ok | 1.0x (13%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 15.713 ms | 0.71 | 0.05 | 0% | ok | 1.6x (20%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 27.175 ms | 0.41 | 0.03 | 0% | ok | 1.5x (19%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 9.192 ms | 1.22 | 0.08 | 0% | ok | 1.8x (23%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 40.773 ms | 0.55 | 0.02 | 0% | ok | 1.7x (21%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 45.364 ms | 0.49 | 0.02 | 0% | ok | 1.5x (19%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 17.048 ms | 1.31 | 0.04 | 0% | ok | 1.0x (13%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 26.340 ms | 0.07 | 0.01 | 0% | ok | 1.0x (12%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.435 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.956 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 58.045 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.193 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 15.526 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.188 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.616 ms | 0.89 | 0.06 | 0% | ok | 1.0x (12%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.279 ms | 2.71 | 10.85 | 13%\* | ok | 0.9x (11%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.298 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.563 ms | 2.45 | 0.16 | 0% | ok | 1.0x (13%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.279 ms | 2.71 | 10.86 | 13%\* | ok | 1.0x (12%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.103 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 37.127 ms | 0.60 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.621 ms | 1.22 | 4.87 | 6%\* | ok | 1.0x (13%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.449 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 39.201 ms | 0.57 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 2.214 ms | 0.34 | 1.37 | 2%\* | ok | 0.3x (4%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 7.170 ms | 0.00 | 0.00 | n/a | ok | 0.7x (9%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 340.666 ms | 0.91 | 0.00 | 0% | ok | 0.6x (7%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 3.977 ms | 0.85 | 3.39 | 4%\* | ok | 0.4x (5%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 15.698 ms | 0.00 | 0.00 | n/a | ok | 0.6x (8%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 117.605 ms | 2.62 | 0.01 | 0% | ok | 0.6x (7%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 3.991 ms | 0.84 | 3.38 | 4%\* | ok | 0.4x (5%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.673 ms | 0.00 | 0.00 | n/a | ok | 0.7x (8%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1058.726 ms | 0.58 | 0.00 | 0% | ok | 0.5x (6%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 13.992 ms | 0.24 | 0.96 | 1%\* | ok | 0.5x (7%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 11.018 ms | 0.00 | 0.00 | n/a | ok | 0.7x (8%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 946.973 ms | 0.65 | 0.00 | 0% | ok | 0.7x (9%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 9.557 ms | 0.35 | 1.41 | 2%\* | ok | 0.8x (10%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 29.925 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 30.744 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 20.867 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 11.492 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 13.768 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 13.596 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 20.076 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 22.647 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 13.458 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 15.420 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 14.015 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 13.150 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 14.490 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.033 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| pc | ilu_0 | f64 | 128^2 grid | 1.579 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ilut | f64 | 128^2 grid | 12.167 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ic_0 | f64 | 128^2 grid | 1.086 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ildl | f64 | 128^2 grid | 1.015 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ssor | f64 | 128^2 grid | 0.028 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.712 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 1.021 ms | 2.56 | 28.72 | 35% | ok | 1.0x (12%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.232 ms | 2.12 | 23.81 | 29% | ok | 1.0x (12%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.455 ms | 1.80 | 20.16 | 25% | ok | 1.0x (12%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.390 ms | 2.87 | 21.71 | 27% | ok | 1.0x (13%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 28.022 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 29.311 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 32.512 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 4.522 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| mixed | dot | f32>f64 | n=8388608 | 1.897 ms | 8.84 | 35.37 | 43% | ok | 1.1x (13%) |
| mixed | gemm | f32>f64 | 512x512x512 | 0.911 ms | 294.69 | 4.60 | 49% | ok | 6.6x (83%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.301 ms | 55.68 | 59.16 | 72%\* | ok | 1.1x (14%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.902 ms | 8.82 | 35.28 | n/a | ok | 1.0x (13%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.753 ms | 22.28 | 44.57 | n/a | ok | 1.0x (13%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.263 ms | 63.89 | 63.89 | n/a | ok | 1.1x (14%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.253 ms | 66.25 | 66.25 | n/a | ok | 1.1x (14%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 0.639 ms | 419.77 | 4.92 | n/a | ok | 6.2x (78%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 0.827 ms | 324.60 | 2.54 | n/a | ok | 6.8x (85%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 0.809 ms | 331.92 | 1.94 | n/a | ok | 7.0x (88%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 0.335 ms | 801.28 | 4.70 | n/a | ok | 6.4x (80%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 0.308 ms | 872.96 | 5.11 | n/a | ok | 6.2x (78%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

## i7-12700k -- blas, 1 thread, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 78.2 GFLOP/s, f32 156.3 GFLOP/s |
| ... hardware, AVX2+FMA | f64 78.2, f32 156.3 GFLOP/s |
| ... this build, scalar | f64 1.3, f32 1.3 GFLOP/s |
| bandwidth | read 33.0, update 38.4, triad 32.4 GB/s (ceiling 38.4) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 43% | 97% | 0 |
| blas2 | 10 | 98% | 106% | 0 |
| blas3 | 10 | 81% | 94% | 0 |
| factor | 12 | 35% | 58% | 0 |
| eigen | 10 | 24% | 69% | 0 |
| elementwise | 5 | 7% | 12% | 0 |
| sparse | 6 | 48% | 93% | 0 |
| direct | 31 | 2% | 32% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 21 | 10% | 68% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 62% | 76% | 0 |
| mg | 1 | 56% | 56% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 36% | 82% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 5.736 ms | 2.92 | 23.40 | 61% | ok |
| blas1 | dot | f32 | n=8388608 | 4.284 ms | 3.92 | 15.66 | 41% | ok |
| blas1 | axpy | f64 | n=8388608 | 6.417 ms | 2.61 | 31.38 | 82% | ok |
| blas1 | axpy | f32 | n=8388608 | 4.952 ms | 3.39 | 20.33 | 53% | ok |
| blas1 | scale | f64 | n=8388608 | 3.602 ms | 2.33 | 37.26 | 97% | ok |
| blas1 | two_norm | f64 | n=8388608 | 5.103 ms | 3.29 | 13.15 | 34% | ok |
| blas1 | one_norm | f64 | n=8388608 | 4.108 ms | 2.04 | 16.34 | 43% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 7.079 ms | 1.19 | 9.48 | 25% | ok |
| blas1 | sum | f64 | n=8388608 | 4.086 ms | 2.05 | 16.42 | 43% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 79.475 ms | 2.32 | 1.69 | 4% | ok |
| blas2 | gemv | f64 | n=4096 | 3.580 ms | 9.37 | 37.51 | 98% | ok |
| blas2 | gemv | f32 | n=4096 | 1.735 ms | 19.34 | 38.69 | 101% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 3.692 ms | 9.09 | 36.37 | 95% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 1.654 ms | 20.29 | 40.60 | 106% | ok |
| blas2 | symv | f64 | n=4096 | 1.924 ms | 17.44 | 34.91 | 91% | ok |
| blas2 | trmv | f64 | n=4096 | 1.877 ms | 8.94 | 35.79 | 93% | ok |
| blas2 | trmv | f32 | n=4096 | 0.949 ms | 17.68 | 35.38 | 92% | ok |
| blas2 | trsv | f64 | n=4096 | 1.804 ms | 9.30 | 37.23 | 97% | ok |
| blas2 | trsv | f32 | n=4096 | 0.875 ms | 19.18 | 38.40 | 100% | ok |
| blas2 | ger | f64 | n=4096 | 6.849 ms | 4.90 | 39.20 | 102% | ok |
| blas3 | gemm | f64 | 512x512x512 | 3.716 ms | 72.24 | 1.69 | 92% | ok |
| blas3 | gemm | f32 | 512x512x512 | 1.835 ms | 146.29 | 1.71 | 94% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 2.583 ms | 51.96 | 2.44 | 66% | ok |
| blas3 | symm | f64 | 512x512x512 | 3.723 ms | 72.09 | 1.69 | 92% | ok |
| blas3 | syrk | f64 | 512x512x512 | 2.554 ms | 52.55 | 1.64 | 67% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 4.768 ms | 56.30 | 1.32 | 72% | ok |
| blas3 | trmm | f64 | 512x512x512 | 2.116 ms | 63.44 | 2.48 | 81% | ok |
| blas3 | trsm | f64 | 512x512x512 | 2.139 ms | 62.76 | 2.45 | 80% | ok |
| blas3 | trsm | f32 | 512x512x512 | 0.965 ms | 139.11 | 2.72 | 89% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 13.286 ms | 0.40 | 3.20 | 8% | ok |
| factor | lu | f64 | 512x512 | 2.381 ms | 37.58 | 1.76 | 48% | ok |
| factor | lu | f32 | 512x512 | 1.221 ms | 73.26 | 1.72 | 47% | ok |
| factor | cholesky | f64 | 512x512 | 0.981 ms | 45.60 | 4.27 | 58% | ok |
| factor | cholesky | f32 | 512x512 | 0.492 ms | 91.01 | 4.27 | 58% | ok |
| factor | ldlt | f64 | 512x512 | 7.758 ms | 5.77 | 0.54 | 7% | ok |
| factor | ldlt_bk | f64 | 512x512 | 4.909 ms | 9.11 | 0.85 | 12% | ok |
| factor | qr | f64 | 512x512 | 4.947 ms | 36.17 | 0.85 | 46% | ok |
| factor | lq | f64 | 512x512 | 26.744 ms | 6.69 | 0.16 | 9% | ok |
| factor | hessenberg | f64 | 512x512 | 283.056 ms | 1.58 | 0.01 | 2% | ok |
| factor | householder | f64 | 512x512 | 1.793 ms | 0.59 | 2.34 | 6%\* | ok |
| factor | inv | f64 | 512x512 | 46.356 ms | 5.79 | 0.09 | 7% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 3.274 ms | 27.33 | 1.28 | 35% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 1.773 ms | 12.61 | 0.59 | 16% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 59.486 ms | 2.54 | 0.02 | 3% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 754.415 ms | 0.20 | 0.00 | 0% | ok |
| eigen | eigenvalue | f64 | 256x256 | 16.674 ms | 10.06 | 0.06 | 13% | ok |
| eigen | schur | f64 | 256x256 | 21.063 ms | 19.91 | 0.05 | 25% | ok |
| eigen | svd | f64 | 256x256 | 6.831 ms | 54.04 | 0.15 | 69% | ok |
| eigen | expm | f64 | 256x256 | 11.243 ms | 22.38 | 0.09 | 29% | ok |
| eigen | sqrtm | f64 | 256x256 | 23.239 ms | 21.66 | 0.05 | 28% | ok |
| eigen | logm | f64 | 256x256 | 55.071 ms | 10.66 | 0.02 | 14% | ok |
| eigen | sylvester | f64 | 256x256 | 54.350 ms | 18.52 | 0.03 | 24% | ok |
| elementwise | exp | f64 | n=8388608 | 41.526 ms | 0.20 | 3.23 | 8% | ok |
| elementwise | log | f64 | n=8388608 | 48.075 ms | 0.17 | 2.79 | 7% | ok |
| elementwise | sin | f64 | n=8388608 | 62.712 ms | 0.13 | 2.14 | 6% | ok |
| elementwise | sqrt | f64 | n=8388608 | 30.191 ms | 0.28 | 4.45 | 12% | ok |
| elementwise | erf | f64 | n=8388608 | 203.872 ms | 0.04 | 0.66 | 2% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.765 ms | 3.42 | 35.60 | 93% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.994 ms | 2.63 | 27.38 | 71% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 4.802 ms | 8.72 | 18.33 | 48% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 5.139 ms | 0.63 | 2.24 | 6%\* | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 458.211 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.500 ms | 1.34 | 11.10 | 29%\* | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 14.530 ms | 0.77 | 0.05 | 1% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 25.275 ms | 0.44 | 0.03 | 1% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 8.404 ms | 1.33 | 0.09 | 2% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 40.947 ms | 0.55 | 0.02 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 44.709 ms | 0.50 | 0.02 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 17.030 ms | 1.31 | 0.04 | 2% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 25.620 ms | 0.07 | 0.01 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.400 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 5.051 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 59.583 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.181 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 16.170 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.129 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.793 ms | 0.87 | 0.06 | 1% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.246 ms | 3.07 | 12.28 | 32%\* | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.063 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.080 ms | 2.74 | 0.18 | 4% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.251 ms | 3.01 | 12.05 | 31%\* | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.075 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 36.494 ms | 0.61 | 0.02 | 1% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.646 ms | 1.17 | 4.69 | 12%\* | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.445 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 39.250 ms | 0.57 | 0.02 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.657 ms | 1.15 | 4.60 | 12%\* | ok |
| direct | ref_cholmod | f64 | 96^2 grid, nnz 45696 | 5.998 ms | 1.86 | 0.12 | 2% | ok |
| direct | ref_cholmod.analyze | f64 | 96^2 grid, nnz 45696 | 2.950 ms | 0.00 | 0.00 | n/a | ok |
| direct | ref_cholmod.factor | f64 | 96^2 grid, nnz 45696 | 6.596 ms | 1.70 | 0.11 | 2% | ok |
| direct | ref_cholmod.solve | f64 | 96^2 grid, nnz 45696 | 0.619 ms | 1.22 | 4.88 | 13%\* | ok |
| direct | ref_pardiso_spd | f64 | 96^2 grid, nnz 45696 | 8.261 ms | 1.35 | 0.09 | 2% | ok |
| direct | ref_pardiso_spd.analyze | f64 | 96^2 grid, nnz 45696 | 3.296 ms | 0.00 | 0.00 | n/a | ok |
| direct | ref_pardiso_spd.factor | f64 | 96^2 grid, nnz 45696 | 4.052 ms | 2.76 | 0.18 | 4% | ok |
| direct | ref_pardiso_spd.solve | f64 | 96^2 grid, nnz 45696 | 0.832 ms | 0.91 | 3.63 | 9%\* | ok |
| direct | ref_pardiso_lu | f64 | 96^2 grid, nnz 45696 | 14.455 ms | 1.55 | 0.05 | 2% | ok |
| direct | ref_pardiso_lu.analyze | f64 | 96^2 grid, nnz 45696 | 6.244 ms | 0.00 | 0.00 | n/a | ok |
| direct | ref_pardiso_lu.factor | f64 | 96^2 grid, nnz 45696 | 6.834 ms | 3.27 | 0.11 | 4% | ok |
| direct | ref_pardiso_lu.solve | f64 | 96^2 grid, nnz 45696 | 1.232 ms | 0.61 | 2.45 | 6%\* | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 7.220 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 355.240 ms | 0.87 | 0.00 | 1% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 3.614 ms | 0.93 | 3.73 | 10%\* | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 15.975 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 108.991 ms | 2.83 | 0.01 | 4% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 3.798 ms | 0.89 | 3.55 | 9%\* | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.479 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1073.563 ms | 0.57 | 0.00 | 1% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 12.927 ms | 0.26 | 1.04 | 3%\* | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 10.786 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 461.674 ms | 1.34 | 0.00 | 2% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.958 ms | 0.42 | 1.69 | 4%\* | ok |
| direct3d | ref_cholmod.analyze | f64 | 20^3 grid, nnz 53600 | 3.899 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | ref_cholmod.factor | f64 | 20^3 grid, nnz 53600 | 11.840 ms | 26.06 | 0.07 | 33% | ok |
| direct3d | ref_cholmod.solve | f64 | 20^3 grid, nnz 53600 | 0.514 ms | 6.56 | 26.24 | 68%\* | ok |
| direct3d | ref_pardiso_spd.analyze | f64 | 20^3 grid, nnz 53600 | 7.971 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | ref_pardiso_spd.factor | f64 | 20^3 grid, nnz 53600 | 9.814 ms | 31.44 | 0.09 | 40% | ok |
| direct3d | ref_pardiso_spd.solve | f64 | 20^3 grid, nnz 53600 | 0.873 ms | 3.86 | 15.43 | 40%\* | ok |
| direct3d | ref_pardiso_lu.analyze | f64 | 20^3 grid, nnz 53600 | 9.064 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | ref_pardiso_lu.factor | f64 | 20^3 grid, nnz 53600 | 19.641 ms | 31.42 | 0.04 | 40% | ok |
| direct3d | ref_pardiso_lu.solve | f64 | 20^3 grid, nnz 53600 | 1.103 ms | 3.05 | 12.21 | 32%\* | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 31.361 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 34.995 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 23.055 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 12.651 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 15.158 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 14.185 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 27.825 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 25.347 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 18.628 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 25.202 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 23.349 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 23.017 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 28.110 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.061 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 2.487 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 11.479 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 1.091 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 1.026 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.027 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.120 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.999 ms | 2.62 | 29.35 | 76% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.223 ms | 2.14 | 23.97 | 62% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.568 ms | 1.67 | 18.70 | 49% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.473 ms | 2.85 | 21.57 | 56% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 30.319 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 31.622 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 34.012 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 5.004 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 4.889 ms | 3.43 | 13.73 | 36% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 39.535 ms | 6.79 | 0.11 | 9% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.565 ms | 29.71 | 31.57 | 82%\* | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.416 ms | 6.94 | 27.77 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 1.006 ms | 16.68 | 33.36 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.725 ms | 9.73 | 9.73 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.725 ms | 9.73 | 9.73 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 17.470 ms | 15.37 | 0.18 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 20.832 ms | 12.89 | 0.10 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 10.248 ms | 26.19 | 0.15 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 10.249 ms | 26.19 | 0.15 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 26.876 ms | 9.99 | 0.06 | n/a | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

## i7-12700k -- blas, 8 threads, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 600.2 GFLOP/s, f32 1201.1 GFLOP/s |
| ... hardware, AVX2+FMA | f64 600.2, f32 1201.1 GFLOP/s |
| ... this build, scalar | f64 9.9, f32 10.0 GFLOP/s |
| bandwidth | read 81.8, update 77.1, triad 74.8 GB/s (ceiling 81.8) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 90% | 126% | 0 | 29% |
| blas2 | 10 | 114% | 197% | 0 | 32% |
| blas3 | 10 | 66% | 83% | 0 | 78% |
| factor | 12 | 9% | 26% | 0 | 22% |
| eigen | 10 | 3% | 10% | 0 | 13% |
| elementwise | 5 | 4% | 6% | 0 | 13% |
| sparse | 6 | 37% | 296% | 0 | 14% |
| direct | 31 | 1% | 15% | 0 | 13% |
| ordering | 5 | n/a | n/a | 0 | 13% |
| direct3d | 21 | 10% | 32% | 0 | 19% |
| krylov | 13 | n/a | n/a | 0 | 13% |
| pc | 7 | n/a | n/a | 0 | 13% |
| smoother | 3 | 30% | 36% | 0 | 13% |
| mg | 1 | 26% | 26% | 0 | 12% |
| sparse_eig | 4 | n/a | n/a | 0 | 13% |
| mixed | 3 | 17% | 40% | 0 | 13% |
| integer | 9 | n/a | n/a | 0 | 89% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 1.400 ms | 11.98 | 95.84 | 117% | ok | 4.1x (51%) |
| blas1 | dot | f32 | n=8388608 | 0.649 ms | 25.85 | 103.41 | 126% | ok | 6.6x (83%) |
| blas1 | axpy | f64 | n=8388608 | 2.745 ms | 6.11 | 73.33 | 90% | ok | 2.3x (29%) |
| blas1 | axpy | f32 | n=8388608 | 1.364 ms | 12.30 | 73.80 | 90% | ok | 3.6x (45%) |
| blas1 | scale | f64 | n=8388608 | 1.775 ms | 4.72 | 75.60 | 92% | ok | 2.0x (25%) |
| blas1 | two_norm | f64 | n=8388608 | 0.745 ms | 22.53 | 90.11 | 110% | ok | 6.9x (86%) |
| blas1 | one_norm | f64 | n=8388608 | 3.976 ms | 2.11 | 16.88 | 21% | ok | 1.0x (13%) |
| blas1 | infinity_norm | f64 | n=8388608 | 6.970 ms | 1.20 | 9.63 | 12% | ok | 1.0x (13%) |
| blas1 | sum | f64 | n=8388608 | 3.942 ms | 2.13 | 17.02 | 21% | ok | 1.0x (13%) |
| blas1 | dot_k3 | f64 | n=8388608 | 76.239 ms | 2.42 | 1.76 | 2% | ok | 1.0x (13%) |
| blas2 | gemv | f64 | n=4096 | 1.440 ms | 23.31 | 93.28 | 114% | ok | 2.5x (31%) |
| blas2 | gemv | f32 | n=4096 | 0.541 ms | 62.08 | 124.21 | 152% ! | ok | 3.2x (40%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 1.447 ms | 23.18 | 92.77 | 113% | ok | 2.6x (32%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 0.738 ms | 45.49 | 91.02 | 111% | ok | 2.2x (28%) |
| blas2 | symv | f64 | n=4096 | 0.638 ms | 52.62 | 105.34 | 129% | ok | 3.0x (38%) |
| blas2 | trmv | f64 | n=4096 | 0.612 ms | 27.39 | 109.68 | 134% | ok | 3.1x (38%) |
| blas2 | trmv | f32 | n=4096 | 0.208 ms | 80.68 | 161.52 | 197% ! | ok | 4.6x (57%) |
| blas2 | trsv | f64 | n=4096 | 1.778 ms | 9.43 | 37.77 | 46% | ok | 1.0x (13%) |
| blas2 | trsv | f32 | n=4096 | 0.860 ms | 19.52 | 39.08 | 48% | ok | 1.0x (13%) |
| blas2 | ger | f64 | n=4096 | 3.664 ms | 9.16 | 73.28 | 90% | ok | 1.9x (23%) |
| blas3 | gemm | f64 | 512x512x512 | 0.549 ms | 489.05 | 11.46 | 81% | ok | 6.8x (85%) |
| blas3 | gemm | f32 | 512x512x512 | 0.268 ms | 1000.80 | 11.73 | 83% | ok | 6.8x (86%) |
| blas3 | gemmt | f64 | 512x512x512 | 0.730 ms | 183.91 | 8.62 | 31% | ok | 3.5x (44%) |
| blas3 | symm | f64 | 512x512x512 | 0.548 ms | 490.26 | 11.49 | 82% | ok | 6.8x (85%) |
| blas3 | syrk | f64 | 512x512x512 | 0.778 ms | 172.61 | 5.39 | 29% | ok | 3.3x (41%) |
| blas3 | syr2k | f64 | 512x512x512 | 1.140 ms | 235.47 | 5.52 | 39% | ok | 4.2x (52%) |
| blas3 | trmm | f64 | 512x512x512 | 0.340 ms | 394.57 | 15.41 | 66% | ok | 6.2x (78%) |
| blas3 | trsm | f64 | 512x512x512 | 0.340 ms | 395.07 | 15.43 | 66% | ok | 6.3x (79%) |
| blas3 | trsm | f32 | 512x512x512 | 0.162 ms | 829.86 | 16.21 | 69% | ok | 6.0x (75%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 13.124 ms | 0.40 | 3.24 | 4% | ok | 1.0x (13%) |
| factor | lu | f64 | 512x512 | 1.181 ms | 75.75 | 3.55 | 13% | ok | 2.0x (25%) |
| factor | lu | f32 | 512x512 | 0.687 ms | 130.19 | 3.05 | 11% | ok | 1.8x (22%) |
| factor | cholesky | f64 | 512x512 | 0.291 ms | 153.79 | 14.42 | 26% | ok | 3.4x (42%) |
| factor | cholesky | f32 | 512x512 | 0.211 ms | 212.49 | 9.96 | 18% | ok | 2.3x (29%) |
| factor | ldlt | f64 | 512x512 | 7.241 ms | 6.18 | 0.58 | 1% | ok | 1.1x (13%) |
| factor | ldlt_bk | f64 | 512x512 | 4.556 ms | 9.82 | 0.92 | 2% | ok | 1.1x (13%) |
| factor | qr | f64 | 512x512 | 3.308 ms | 54.10 | 1.27 | 9% | ok | 1.5x (19%) |
| factor | lq | f64 | 512x512 | 16.602 ms | 10.78 | 0.25 | 2% | ok | 1.6x (20%) |
| factor | hessenberg | f64 | 512x512 | 152.972 ms | 2.92 | 0.03 | 0% | ok | 1.9x (23%) |
| factor | householder | f64 | 512x512 | 0.409 ms | 2.57 | 10.25 | 13%\* | ok | 4.4x (55%) |
| factor | inv | f64 | 512x512 | 45.313 ms | 5.92 | 0.09 | 1% | ok | 1.0x (13%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 2.173 ms | 41.17 | 1.93 | 7% | ok | 1.5x (19%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 1.680 ms | 13.31 | 0.62 | 2% | ok | 1.1x (13%) |
| eigen | eigen_symmetric | f64 | 256x256 | 57.836 ms | 2.61 | 0.02 | 0% | ok | 1.0x (13%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 745.554 ms | 0.20 | 0.00 | 0% | ok | 1.0x (13%) |
| eigen | eigenvalue | f64 | 256x256 | 17.723 ms | 9.47 | 0.06 | 2% | ok | 0.9x (12%) |
| eigen | schur | f64 | 256x256 | 22.026 ms | 19.04 | 0.05 | 3% | ok | 1.0x (12%) |
| eigen | svd | f64 | 256x256 | 6.240 ms | 59.15 | 0.17 | 10% | ok | 1.1x (14%) |
| eigen | expm | f64 | 256x256 | 8.620 ms | 29.20 | 0.12 | 5% | ok | 1.3x (16%) |
| eigen | sqrtm | f64 | 256x256 | 24.007 ms | 20.97 | 0.04 | 3% | ok | 1.0x (12%) |
| eigen | logm | f64 | 256x256 | 52.507 ms | 11.18 | 0.02 | 2% | ok | 1.0x (13%) |
| eigen | sylvester | f64 | 256x256 | 55.806 ms | 18.04 | 0.03 | 3% | ok | 1.0x (12%) |
| elementwise | exp | f64 | n=8388608 | 39.720 ms | 0.21 | 3.38 | 4% | ok | 1.0x (13%) |
| elementwise | log | f64 | n=8388608 | 45.688 ms | 0.18 | 2.94 | 4% | ok | 1.1x (13%) |
| elementwise | sin | f64 | n=8388608 | 60.004 ms | 0.14 | 2.24 | 3% | ok | 1.0x (13%) |
| elementwise | sqrt | f64 | n=8388608 | 29.005 ms | 0.29 | 4.63 | 6% | ok | 1.0x (13%) |
| elementwise | erf | f64 | n=8388608 | 203.390 ms | 0.04 | 0.66 | 1% | ok | 1.0x (13%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.112 ms | 23.27 | 242.14 | 296% ! | ok | 6.8x (85%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.908 ms | 2.88 | 30.00 | 37% | ok | 1.1x (14%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 1.328 ms | 31.53 | 66.28 | 81% | ok | 3.6x (45%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.765 ms | 0.68 | 2.41 | 3%\* | ok | 1.1x (13%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 446.697 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.542 ms | 1.30 | 10.80 | 13%\* | ok | 1.0x (12%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 14.466 ms | 0.77 | 0.05 | 0% | ok | 1.0x (13%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.673 ms | 0.45 | 0.03 | 0% | ok | 1.0x (13%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 8.495 ms | 1.32 | 0.09 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 40.581 ms | 0.55 | 0.02 | 0% | ok | 1.0x (13%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 44.722 ms | 0.50 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 20.958 ms | 1.07 | 0.03 | 0% | ok | 0.8x (10%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 24.452 ms | 0.08 | 0.01 | 0% | ok | 1.0x (13%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.288 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.868 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 57.210 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.174 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 14.985 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.054 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.573 ms | 0.89 | 0.06 | 0% | ok | 1.0x (13%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.253 ms | 2.99 | 11.96 | 15%\* | ok | 1.0x (12%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 3.990 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.029 ms | 2.78 | 0.18 | 0% | ok | 1.0x (13%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.258 ms | 2.93 | 11.71 | 14%\* | ok | 1.0x (12%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.069 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 36.890 ms | 0.61 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.655 ms | 1.15 | 4.62 | 6%\* | ok | 1.0x (12%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.397 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 38.922 ms | 0.57 | 0.02 | 0% | ok | 1.0x (13%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.603 ms | 1.25 | 5.02 | 6%\* | ok | 1.1x (14%) |
| direct | ref_cholmod | f64 | 96^2 grid, nnz 45696 | 6.025 ms | 1.86 | 0.12 | 0% | ok | 1.0x (12%) |
| direct | ref_cholmod.analyze | f64 | 96^2 grid, nnz 45696 | 1.852 ms | 0.00 | 0.00 | n/a | ok | 1.6x (20%) |
| direct | ref_cholmod.factor | f64 | 96^2 grid, nnz 45696 | 3.680 ms | 3.04 | 0.20 | 1% | ok | 1.8x (22%) |
| direct | ref_cholmod.solve | f64 | 96^2 grid, nnz 45696 | 0.331 ms | 2.28 | 9.14 | 11%\* | ok | 1.9x (23%) |
| direct | ref_pardiso_spd | f64 | 96^2 grid, nnz 45696 | 3.226 ms | 3.47 | 0.23 | 1% | ok | 2.6x (32%) |
| direct | ref_pardiso_spd.analyze | f64 | 96^2 grid, nnz 45696 | 1.999 ms | 0.00 | 0.00 | n/a | ok | 1.6x (21%) |
| direct | ref_pardiso_spd.factor | f64 | 96^2 grid, nnz 45696 | 0.622 ms | 17.97 | 1.17 | 3% | ok | 6.5x (81%) |
| direct | ref_pardiso_spd.solve | f64 | 96^2 grid, nnz 45696 | 0.499 ms | 1.51 | 6.06 | 7%\* | ok | 1.7x (21%) |
| direct | ref_pardiso_lu | f64 | 96^2 grid, nnz 45696 | 5.556 ms | 4.03 | 0.13 | 1% | ok | 2.6x (33%) |
| direct | ref_pardiso_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.517 ms | 0.00 | 0.00 | n/a | ok | 1.8x (22%) |
| direct | ref_pardiso_lu.factor | f64 | 96^2 grid, nnz 45696 | 1.096 ms | 20.41 | 0.67 | 3% | ok | 6.2x (78%) |
| direct | ref_pardiso_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.646 ms | 1.17 | 4.68 | 6%\* | ok | 1.9x (24%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 4.864 ms | 0.00 | 0.00 | n/a | ok | 1.5x (19%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 194.056 ms | 1.59 | 0.00 | 0% | ok | 1.8x (23%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.614 ms | 2.09 | 8.35 | 10%\* | ok | 2.2x (28%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 9.505 ms | 0.00 | 0.00 | n/a | ok | 1.7x (21%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 58.031 ms | 5.32 | 0.01 | 1% | ok | 1.9x (23%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.659 ms | 2.03 | 8.13 | 10%\* | ok | 2.3x (29%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.771 ms | 0.00 | 0.00 | n/a | ok | 1.6x (20%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 545.883 ms | 1.13 | 0.00 | 0% | ok | 2.0x (25%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.810 ms | 0.43 | 1.73 | 2%\* | ok | 1.7x (21%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.124 ms | 0.00 | 0.00 | n/a | ok | 1.5x (19%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 450.546 ms | 1.37 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.783 ms | 0.43 | 1.73 | 2%\* | ok | 1.0x (13%) |
| direct3d | ref_cholmod.analyze | f64 | 20^3 grid, nnz 53600 | 3.858 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | ref_cholmod.factor | f64 | 20^3 grid, nnz 53600 | 8.523 ms | 36.21 | 0.10 | 6% | ok | 1.4x (17%) |
| direct3d | ref_cholmod.solve | f64 | 20^3 grid, nnz 53600 | 0.516 ms | 6.53 | 26.12 | 32%\* | ok | 1.0x (12%) |
| direct3d | ref_pardiso_spd.analyze | f64 | 20^3 grid, nnz 53600 | 7.081 ms | 0.00 | 0.00 | n/a | ok | 1.1x (14%) |
| direct3d | ref_pardiso_spd.factor | f64 | 20^3 grid, nnz 53600 | 2.288 ms | 134.90 | 0.37 | 22% | ok | 4.3x (54%) |
| direct3d | ref_pardiso_spd.solve | f64 | 20^3 grid, nnz 53600 | 0.956 ms | 3.52 | 14.10 | 17%\* | ok | 0.9x (11%) |
| direct3d | ref_pardiso_lu.analyze | f64 | 20^3 grid, nnz 53600 | 8.223 ms | 0.00 | 0.00 | n/a | ok | 1.1x (14%) |
| direct3d | ref_pardiso_lu.factor | f64 | 20^3 grid, nnz 53600 | 5.596 ms | 110.28 | 0.15 | 18% | ok | 3.5x (44%) |
| direct3d | ref_pardiso_lu.solve | f64 | 20^3 grid, nnz 53600 | 1.178 ms | 2.86 | 11.44 | 14%\* | ok | 0.9x (12%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 30.719 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 34.401 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 22.521 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 12.394 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 14.935 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 13.831 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 27.192 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 25.232 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 13.976 ms | 0.00 | 0.00 | n/a | ok | 1.3x (17%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 17.768 ms | 0.00 | 0.00 | n/a | ok | 1.4x (18%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 16.347 ms | 0.00 | 0.00 | n/a | ok | 1.4x (18%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 15.943 ms | 0.00 | 0.00 | n/a | ok | 1.4x (18%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 18.810 ms | 0.00 | 0.00 | n/a | ok | 1.5x (19%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.039 ms | 0.00 | 0.00 | n/a | ok | 1.6x (19%) |
| pc | ilu_0 | f64 | 128^2 grid | 1.533 ms | 0.00 | 0.00 | n/a | ok | 1.6x (20%) |
| pc | ilut | f64 | 128^2 grid | 11.289 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ic_0 | f64 | 128^2 grid | 1.085 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ildl | f64 | 128^2 grid | 0.992 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ssor | f64 | 128^2 grid | 0.026 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.113 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.992 ms | 2.64 | 29.57 | 36% | ok | 1.0x (13%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.209 ms | 2.16 | 24.25 | 30% | ok | 1.0x (13%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.545 ms | 1.69 | 18.98 | 23% | ok | 1.0x (13%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.591 ms | 2.83 | 21.39 | 26% | ok | 1.0x (12%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 29.726 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 31.306 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 32.744 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 4.904 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| mixed | dot | f32>f64 | n=8388608 | 4.817 ms | 3.48 | 13.93 | 17% | ok | 1.0x (13%) |
| mixed | gemm | f32>f64 | 512x512x512 | 5.127 ms | 52.36 | 0.82 | 9% | ok | 7.7x (96%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.546 ms | 30.71 | 32.62 | 40%\* | ok | 1.0x (13%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.313 ms | 7.25 | 29.01 | n/a | ok | 1.0x (13%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.995 ms | 16.86 | 33.72 | n/a | ok | 1.0x (13%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.689 ms | 9.93 | 9.93 | n/a | ok | 1.0x (13%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.694 ms | 9.90 | 9.90 | n/a | ok | 1.0x (13%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 2.466 ms | 108.85 | 1.28 | n/a | ok | 7.1x (89%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 2.746 ms | 97.74 | 0.76 | n/a | ok | 7.6x (95%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 1.354 ms | 198.23 | 1.16 | n/a | ok | 7.6x (95%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 1.354 ms | 198.21 | 1.16 | n/a | ok | 7.6x (95%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 3.543 ms | 75.77 | 0.44 | n/a | ok | 7.6x (95%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

