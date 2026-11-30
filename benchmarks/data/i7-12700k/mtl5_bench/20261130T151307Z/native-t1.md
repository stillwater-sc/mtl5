## i7-12700k -- native, 1 thread, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `1f917b44ed3e` |
| FMA peak (ceiling) | f64 78.3 GFLOP/s, f32 156.6 GFLOP/s |
| ... hardware, AVX2+FMA | f64 78.3, f32 156.6 GFLOP/s |
| ... this build, scalar | f64 1.3, f32 1.3 GFLOP/s |
| bandwidth | read 33.1, update 38.5, triad 32.6 GB/s (ceiling 38.5) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 44% | 98% | 0 |
| blas2 | 10 | 79% | 95% | 0 |
| blas3 | 10 | 17% | 18% | 0 |
| factor | 12 | 8% | 19% | 0 |
| eigen | 10 | 6% | 12% | 0 |
| elementwise | 5 | 8% | 12% | 0 |
| sparse | 6 | 49% | 94% | 0 |
| direct | 19 | 1% | 31% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 12 | 5% | 24% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 62% | 77% | 0 |
| mg | 1 | 57% | 57% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 35% | 83% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 5.617 ms | 2.99 | 23.89 | 62% | ok |
| blas1 | dot | f32 | n=8388608 | 4.245 ms | 3.95 | 15.81 | 41% | ok |
| blas1 | axpy | f64 | n=8388608 | 6.313 ms | 2.66 | 31.89 | 83% | ok |
| blas1 | axpy | f32 | n=8388608 | 4.934 ms | 3.40 | 20.40 | 53% | ok |
| blas1 | scale | f64 | n=8388608 | 3.570 ms | 2.35 | 37.60 | 98% | ok |
| blas1 | two_norm | f64 | n=8388608 | 4.875 ms | 3.44 | 13.77 | 36% | ok |
| blas1 | one_norm | f64 | n=8388608 | 4.018 ms | 2.09 | 16.70 | 43% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 7.036 ms | 1.19 | 9.54 | 25% | ok |
| blas1 | sum | f64 | n=8388608 | 3.986 ms | 2.10 | 16.84 | 44% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 76.629 ms | 2.41 | 1.75 | 5% | ok |
| blas2 | gemv | f64 | n=4096 | 3.653 ms | 9.19 | 36.76 | 95% | ok |
| blas2 | gemv | f32 | n=4096 | 2.742 ms | 12.24 | 24.48 | 64% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 4.760 ms | 7.05 | 28.21 | 73% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 2.208 ms | 15.20 | 30.41 | 79% | ok |
| blas2 | symv | f64 | n=4096 | 3.206 ms | 10.46 | 20.95 | 54% | ok |
| blas2 | trmv | f64 | n=4096 | 2.021 ms | 8.30 | 33.23 | 86% | ok |
| blas2 | trmv | f32 | n=4096 | 1.421 ms | 11.81 | 23.64 | 61% | ok |
| blas2 | trsv | f64 | n=4096 | 1.985 ms | 8.45 | 33.85 | 88% | ok |
| blas2 | trsv | f32 | n=4096 | 1.388 ms | 12.09 | 24.20 | 63% | ok |
| blas2 | ger | f64 | n=4096 | 7.701 ms | 4.36 | 34.87 | 90% | ok |
| blas3 | gemm | f64 | 512x512x512 | 19.824 ms | 13.54 | 0.32 | 17% | ok |
| blas3 | gemm | f32 | 512x512x512 | 9.856 ms | 27.24 | 0.32 | 17% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 12.607 ms | 10.65 | 0.50 | 14% | ok |
| blas3 | symm | f64 | 512x512x512 | 19.635 ms | 13.67 | 0.32 | 17% | ok |
| blas3 | syrk | f64 | 512x512x512 | 13.751 ms | 9.76 | 0.31 | 12% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 24.150 ms | 11.12 | 0.26 | 14% | ok |
| blas3 | trmm | f64 | 512x512x512 | 9.453 ms | 14.20 | 0.55 | 18% | ok |
| blas3 | trsm | f64 | 512x512x512 | 9.587 ms | 14.00 | 0.55 | 18% | ok |
| blas3 | trsm | f32 | 512x512x512 | 5.256 ms | 25.53 | 0.50 | 16% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 13.149 ms | 0.40 | 3.23 | 8% | ok |
| factor | lu | f64 | 512x512 | 11.520 ms | 7.77 | 0.36 | 10% | ok |
| factor | lu | f32 | 512x512 | 4.726 ms | 18.93 | 0.44 | 12% | ok |
| factor | cholesky | f64 | 512x512 | 7.352 ms | 6.09 | 0.57 | 8% | ok |
| factor | cholesky | f32 | 512x512 | 6.595 ms | 6.78 | 0.32 | 4% | ok |
| factor | ldlt | f64 | 512x512 | 7.443 ms | 6.01 | 0.56 | 8% | ok |
| factor | ldlt_bk | f64 | 512x512 | 4.748 ms | 9.42 | 0.88 | 12% | ok |
| factor | qr | f64 | 512x512 | 227.918 ms | 0.79 | 0.02 | 1% | ok |
| factor | lq | f64 | 512x512 | 25.900 ms | 6.91 | 0.16 | 9% | ok |
| factor | hessenberg | f64 | 512x512 | 271.790 ms | 1.65 | 0.02 | 2% | ok |
| factor | householder | f64 | 512x512 | 1.640 ms | 0.64 | 2.56 | 7%\* | ok |
| factor | inv | f64 | 512x512 | 54.318 ms | 4.94 | 0.08 | 6% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 6.119 ms | 14.62 | 0.69 | 19% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 17.784 ms | 1.26 | 0.06 | 2% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 58.749 ms | 2.57 | 0.02 | 3% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 755.957 ms | 0.20 | 0.00 | 0% | ok |
| eigen | eigenvalue | f64 | 256x256 | 33.602 ms | 4.99 | 0.03 | 6% | ok |
| eigen | schur | f64 | 256x256 | 82.739 ms | 5.07 | 0.01 | 6% | ok |
| eigen | svd | f64 | 256x256 | 110.068 ms | 3.35 | 0.01 | 4% | ok |
| eigen | expm | f64 | 256x256 | 25.755 ms | 9.77 | 0.04 | 12% | ok |
| eigen | sqrtm | f64 | 256x256 | 91.317 ms | 5.51 | 0.01 | 7% | ok |
| eigen | logm | f64 | 256x256 | 147.526 ms | 3.98 | 0.01 | 5% | ok |
| eigen | sylvester | f64 | 256x256 | 188.232 ms | 5.35 | 0.01 | 7% | ok |
| elementwise | exp | f64 | n=8388608 | 39.384 ms | 0.21 | 3.41 | 9% | ok |
| elementwise | log | f64 | n=8388608 | 46.402 ms | 0.18 | 2.89 | 8% | ok |
| elementwise | sin | f64 | n=8388608 | 60.343 ms | 0.14 | 2.22 | 6% | ok |
| elementwise | sqrt | f64 | n=8388608 | 29.004 ms | 0.29 | 4.63 | 12% | ok |
| elementwise | erf | f64 | n=8388608 | 202.356 ms | 0.04 | 0.66 | 2% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.748 ms | 3.50 | 36.39 | 94% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.913 ms | 2.87 | 29.83 | 77% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 4.666 ms | 8.97 | 18.87 | 49% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.834 ms | 0.67 | 2.38 | 6%\* | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 455.400 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.317 ms | 1.52 | 12.64 | 33%\* | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 14.893 ms | 0.75 | 0.05 | 1% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.990 ms | 0.45 | 0.03 | 1% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 8.400 ms | 1.33 | 0.09 | 2% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 40.268 ms | 0.56 | 0.02 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 44.080 ms | 0.51 | 0.02 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 16.523 ms | 1.35 | 0.04 | 2% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 25.005 ms | 0.08 | 0.01 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.357 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.983 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 58.209 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.185 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 15.219 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.085 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.626 ms | 0.89 | 0.06 | 1% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.249 ms | 3.03 | 12.13 | 31%\* | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.065 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.059 ms | 2.76 | 0.18 | 4% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.250 ms | 3.02 | 12.10 | 31%\* | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.081 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 35.770 ms | 0.63 | 0.02 | 1% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.636 ms | 1.19 | 4.76 | 12%\* | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.440 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 38.323 ms | 0.58 | 0.02 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.634 ms | 1.19 | 4.77 | 12%\* | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 4.923 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 203.968 ms | 1.51 | 0.00 | 2% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.443 ms | 2.33 | 9.34 | 24%\* | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 9.639 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 60.206 ms | 5.13 | 0.01 | 7% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.467 ms | 2.30 | 9.19 | 24%\* | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.866 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 552.714 ms | 1.12 | 0.00 | 1% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.506 ms | 0.45 | 1.80 | 5%\* | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.245 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 453.458 ms | 1.36 | 0.00 | 2% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.545 ms | 0.45 | 1.79 | 5%\* | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 31.333 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 34.743 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 22.990 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 12.590 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 15.101 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 14.091 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 27.570 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 25.318 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 14.304 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 18.171 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 16.648 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 16.249 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 19.189 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.041 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 1.555 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 11.357 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 1.092 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 1.026 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.027 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.705 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.990 ms | 2.64 | 29.62 | 77% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.221 ms | 2.14 | 24.02 | 62% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.563 ms | 1.67 | 18.76 | 49% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.298 ms | 2.89 | 21.86 | 57% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 29.859 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 30.712 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 33.182 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 4.971 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 4.907 ms | 3.42 | 13.68 | 35% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 38.983 ms | 6.89 | 0.11 | 9% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.556 ms | 30.18 | 32.07 | 83%\* | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.305 ms | 7.28 | 29.12 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.997 ms | 16.83 | 33.67 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.722 ms | 9.74 | 9.74 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.722 ms | 9.74 | 9.74 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 17.428 ms | 15.40 | 0.18 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 20.808 ms | 12.90 | 0.10 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 10.226 ms | 26.25 | 0.15 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 10.231 ms | 26.24 | 0.15 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 26.881 ms | 9.99 | 0.06 | n/a | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

