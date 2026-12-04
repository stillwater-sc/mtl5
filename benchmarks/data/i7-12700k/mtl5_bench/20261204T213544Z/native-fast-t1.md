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

