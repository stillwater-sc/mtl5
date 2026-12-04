## arduino-ventuno-q -- native-fast, 1 thread, class medium

| | |
|---|---|
| CPU | 0xd4b (aarch64, 8 logical cores) |
| OS | Linux Ubuntu 24.04.5 LTS (6.8.0-1089-qcom) |
| compiler | GCC 13.3.0 |
| build | ` -O3 -DNDEBUG [MTL5_NATIVE_ARCH=ON: -march=armv8.2-a+dotprod+fp16+rcpc -mtune=cortex-a78c]`, SIMD NEON_WITHOUT_AES |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 16.4 GFLOP/s, f32 32.8 GFLOP/s |
| ... hardware, NEON | f64 16.4, f32 32.7 GFLOP/s |
| ... this build, NEON_WITHOUT_AES | f64 16.4, f32 32.8 GFLOP/s |
| bandwidth | read 16.8, update 19.4, triad 18.2 GB/s (ceiling 19.4) |
| last-level cache | 0 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 120% | 132% | 0 |
| blas2 | 10 | 83% | 94% | 0 |
| blas3 | 10 | 49% | 59% | 0 |
| factor | 12 | 14% | 32% | 0 |
| eigen | 10 | 15% | 32% | 0 |
| elementwise | 5 | 6% | 10% | 0 |
| sparse | 6 | 38% | 85% | 0 |
| direct | 19 | 2% | 9% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 12 | 3% | 10% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 60% | 70% | 0 |
| mg | 1 | 46% | 46% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 85% | 135% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 5.763 ms | 2.91 | 23.29 | 120% | ok |
| blas1 | dot | f32 | n=8388608 | 2.887 ms | 5.81 | 23.25 | 120% | ok |
| blas1 | axpy | f64 | n=8388608 | 7.901 ms | 2.12 | 25.48 | 132% | ok |
| blas1 | axpy | f32 | n=8388608 | 3.980 ms | 4.22 | 25.29 | 131% | ok |
| blas1 | scale | f64 | n=8388608 | 5.251 ms | 1.60 | 25.56 | 132% | ok |
| blas1 | two_norm | f64 | n=8388608 | 3.077 ms | 5.45 | 21.81 | 113% | ok |
| blas1 | one_norm | f64 | n=8388608 | 8.842 ms | 0.95 | 7.59 | 39% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 17.408 ms | 0.48 | 3.86 | 20% | ok |
| blas1 | sum | f64 | n=8388608 | 8.232 ms | 1.02 | 8.15 | 42% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 190.019 ms | 0.97 | 0.71 | 6% | ok |
| blas2 | gemv | f64 | n=4096 | 8.341 ms | 4.02 | 16.10 | 83% | ok |
| blas2 | gemv | f32 | n=4096 | 4.117 ms | 8.15 | 16.31 | 84% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 7.713 ms | 4.35 | 17.41 | 90% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 4.045 ms | 8.30 | 16.60 | 86% | ok |
| blas2 | symv | f64 | n=4096 | 11.593 ms | 2.89 | 5.79 | 30% | ok |
| blas2 | trmv | f64 | n=4096 | 4.673 ms | 3.59 | 14.37 | 74% | ok |
| blas2 | trmv | f32 | n=4096 | 2.738 ms | 6.13 | 12.27 | 63% | ok |
| blas2 | trsv | f64 | n=4096 | 5.040 ms | 3.33 | 13.33 | 69% | ok |
| blas2 | trsv | f32 | n=4096 | 2.803 ms | 5.99 | 11.98 | 62% | ok |
| blas2 | ger | f64 | n=4096 | 14.694 ms | 2.28 | 18.27 | 94% | ok |
| blas3 | gemm | f64 | 512x512x512 | 28.764 ms | 9.33 | 0.22 | 57% | ok |
| blas3 | gemm | f32 | 512x512x512 | 13.799 ms | 19.45 | 0.23 | 59% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 17.963 ms | 7.47 | 0.35 | 46% | ok |
| blas3 | symm | f64 | 512x512x512 | 28.881 ms | 9.29 | 0.22 | 57% | ok |
| blas3 | syrk | f64 | 512x512x512 | 16.574 ms | 8.10 | 0.25 | 49% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 32.808 ms | 8.18 | 0.19 | 50% | ok |
| blas3 | trmm | f64 | 512x512x512 | 18.154 ms | 7.39 | 0.29 | 45% | ok |
| blas3 | trsm | f64 | 512x512x512 | 18.079 ms | 7.42 | 0.29 | 45% | ok |
| blas3 | trsm | f32 | 512x512x512 | 8.578 ms | 15.65 | 0.31 | 48% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 31.174 ms | 0.17 | 1.36 | 7% | ok |
| factor | lu | f64 | 512x512 | 24.429 ms | 3.66 | 0.17 | 22% | ok |
| factor | lu | f32 | 512x512 | 13.330 ms | 6.71 | 0.16 | 20% | ok |
| factor | cholesky | f64 | 512x512 | 22.547 ms | 1.98 | 0.19 | 12% | ok |
| factor | cholesky | f32 | 512x512 | 21.042 ms | 2.13 | 0.10 | 6% | ok |
| factor | ldlt | f64 | 512x512 | 21.378 ms | 2.09 | 0.20 | 13% | ok |
| factor | ldlt_bk | f64 | 512x512 | 11.296 ms | 3.96 | 0.37 | 24% | ok |
| factor | qr | f64 | 512x512 | 244.678 ms | 0.73 | 0.02 | 4% | ok |
| factor | lq | f64 | 512x512 | 61.204 ms | 2.92 | 0.07 | 18% | ok |
| factor | hessenberg | f64 | 512x512 | 343.394 ms | 1.30 | 0.01 | 8% | ok |
| factor | householder | f64 | 512x512 | 1.505 ms | 0.70 | 2.79 | 14% | ok |
| factor | inv | f64 | 512x512 | 146.707 ms | 1.83 | 0.03 | 11% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 16.844 ms | 5.31 | 0.25 | 32% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 39.928 ms | 0.56 | 0.03 | 3% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 99.049 ms | 1.52 | 0.01 | 9% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 591.430 ms | 0.26 | 0.00 | 2% | ok |
| eigen | eigenvalue | f64 | 256x256 | 67.636 ms | 2.48 | 0.02 | 15% | ok |
| eigen | schur | f64 | 256x256 | 152.729 ms | 2.75 | 0.01 | 17% | ok |
| eigen | svd | f64 | 256x256 | 230.258 ms | 1.60 | 0.00 | 10% | ok |
| eigen | expm | f64 | 256x256 | 47.921 ms | 5.25 | 0.02 | 32% | ok |
| eigen | sqrtm | f64 | 256x256 | 171.308 ms | 2.94 | 0.01 | 18% | ok |
| eigen | logm | f64 | 256x256 | 334.435 ms | 1.76 | 0.00 | 11% | ok |
| eigen | sylvester | f64 | 256x256 | 365.147 ms | 2.76 | 0.00 | 17% | ok |
| elementwise | exp | f64 | n=8388608 | 86.745 ms | 0.10 | 1.55 | 8% | ok |
| elementwise | log | f64 | n=8388608 | 106.979 ms | 0.08 | 1.25 | 6% | ok |
| elementwise | sin | f64 | n=8388608 | 145.534 ms | 0.06 | 0.92 | 5% | ok |
| elementwise | sqrt | f64 | n=8388608 | 70.348 ms | 0.12 | 1.91 | 10% | ok |
| elementwise | erf | f64 | n=8388608 | 115.704 ms | 0.07 | 1.16 | 6% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 1.658 ms | 1.58 | 16.43 | 85% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 2.116 ms | 1.24 | 12.87 | 66% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 12.022 ms | 3.48 | 7.32 | 38% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 13.218 ms | 0.25 | 0.87 | 4% | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 1068.216 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 8.856 ms | 0.23 | 1.88 | 10% | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 37.658 ms | 0.30 | 0.02 | 2% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 66.376 ms | 0.17 | 0.01 | 1% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 26.494 ms | 0.42 | 0.03 | 3% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 102.619 ms | 0.22 | 0.01 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 121.281 ms | 0.18 | 0.01 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 42.878 ms | 0.52 | 0.02 | 3% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 86.320 ms | 0.02 | 0.00 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 8.842 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 13.841 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 125.997 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.578 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 42.841 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 5.599 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 29.676 ms | 0.38 | 0.02 | 2% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 1.841 ms | 0.41 | 1.64 | 8% | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 12.090 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 11.965 ms | 0.93 | 0.06 | 6% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 1.728 ms | 0.44 | 1.75 | 9% | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 5.541 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 88.076 ms | 0.25 | 0.01 | 2% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 5.749 ms | 0.13 | 0.53 | 3% | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 8.961 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 102.781 ms | 0.22 | 0.01 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 5.766 ms | 0.13 | 0.52 | 3% | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 12.206 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 669.760 ms | 0.46 | 0.00 | 3% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 7.531 ms | 0.45 | 1.79 | 9% | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 28.126 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 189.658 ms | 1.63 | 0.00 | 10% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 7.437 ms | 0.45 | 1.81 | 9% | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 11.956 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1778.060 ms | 0.35 | 0.00 | 2% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 28.309 ms | 0.12 | 0.48 | 2% | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 17.098 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 1204.055 ms | 0.51 | 0.00 | 3% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 28.310 ms | 0.12 | 0.48 | 2% | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 71.135 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 116.763 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 53.956 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 29.348 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 34.610 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 34.382 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 62.355 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 63.798 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 34.595 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 38.940 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 35.936 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 34.806 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 40.761 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.111 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 5.012 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 30.597 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 3.103 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 2.983 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.082 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.796 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 2.177 ms | 1.20 | 13.47 | 70% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.509 ms | 1.04 | 11.69 | 60% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.972 ms | 0.88 | 9.87 | 51% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 32.389 ms | 1.19 | 8.97 | 46% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 230.683 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 238.565 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 146.557 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 13.166 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 4.063 ms | 4.13 | 16.52 | 85% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 41.507 ms | 6.47 | 0.10 | 39% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.759 ms | 22.10 | 23.48 | 135% | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 3.107 ms | 5.40 | 21.60 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 1.402 ms | 11.97 | 23.94 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.701 ms | 23.92 | 23.92 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.529 ms | 10.97 | 10.97 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 17.356 ms | 15.47 | 0.18 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 16.722 ms | 16.05 | 0.13 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 16.626 ms | 16.15 | 0.09 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 3.718 ms | 72.20 | 0.42 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 13.186 ms | 20.36 | 0.12 | n/a | ok |

