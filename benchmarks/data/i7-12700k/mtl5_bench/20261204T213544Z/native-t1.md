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

