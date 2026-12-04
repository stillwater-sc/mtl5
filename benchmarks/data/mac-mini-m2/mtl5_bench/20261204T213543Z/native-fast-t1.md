## mac-mini-m2 -- native-fast, 1 thread, class medium

| | |
|---|---|
| CPU | Apple M2 (aarch64, 8 logical cores) |
| OS | macOS 26.4.1 |
| compiler | Apple Clang 21.0.0 |
| build | ` -O3 -DNDEBUG`, SIMD NEON |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 55.4 GFLOP/s, f32 110.4 GFLOP/s |
| ... hardware, NEON | f64 55.3, f32 110.4 GFLOP/s |
| ... this build, NEON | f64 55.4, f32 110.2 GFLOP/s |
| bandwidth | read 63.4, update 77.2, triad 72.1 GB/s (ceiling 77.2) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 86% | 102% | 0 |
| blas2 | 10 | 51% | 105% | 0 |
| blas3 | 10 | 67% | 86% | 0 |
| factor | 12 | 7% | 18% | 0 |
| eigen | 10 | 5% | 24% | 0 |
| elementwise | 5 | 5% | 54% | 0 |
| sparse | 6 | 22% | 56% | 0 |
| direct | 19 | 2% | 11% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 12 | 3% | 10% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 19% | 43% | 0 |
| mg | 1 | 20% | 20% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 69% | 124% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 2.032 ms | 8.26 | 66.06 | 86% | ok |
| blas1 | dot | f32 | n=8388608 | 1.011 ms | 16.59 | 66.35 | 86% | ok |
| blas1 | axpy | f64 | n=8388608 | 2.632 ms | 6.37 | 76.49 | 99% | ok |
| blas1 | axpy | f32 | n=8388608 | 1.273 ms | 13.18 | 79.08 | 102% | ok |
| blas1 | scale | f64 | n=8388608 | 1.755 ms | 4.78 | 76.50 | 99% | ok |
| blas1 | two_norm | f64 | n=8388608 | 1.229 ms | 13.65 | 54.60 | 71% | ok |
| blas1 | one_norm | f64 | n=8388608 | 7.191 ms | 1.17 | 9.33 | 12% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 19.174 ms | 0.44 | 3.50 | 5% | ok |
| blas1 | sum | f64 | n=8388608 | 7.191 ms | 1.17 | 9.33 | 12% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 42.895 ms | 4.30 | 3.13 | 8% | ok |
| blas2 | gemv | f64 | n=4096 | 3.015 ms | 11.13 | 44.54 | 58% | ok |
| blas2 | gemv | f32 | n=4096 | 1.648 ms | 20.36 | 40.74 | 53% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 8.260 ms | 4.06 | 16.26 | 21% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 2.924 ms | 11.47 | 22.96 | 30% | ok |
| blas2 | symv | f64 | n=4096 | 4.505 ms | 7.45 | 14.91 | 19% | ok |
| blas2 | trmv | f64 | n=4096 | 1.677 ms | 10.00 | 40.06 | 52% | ok |
| blas2 | trmv | f32 | n=4096 | 0.966 ms | 17.36 | 34.76 | 45% | ok |
| blas2 | trsv | f64 | n=4096 | 1.708 ms | 9.82 | 39.34 | 51% | ok |
| blas2 | trsv | f32 | n=4096 | 0.973 ms | 17.24 | 34.51 | 45% | ok |
| blas2 | ger | f64 | n=4096 | 3.300 ms | 10.17 | 81.36 | 105% | ok |
| blas3 | gemm | f64 | 512x512x512 | 5.693 ms | 47.15 | 1.11 | 85% | ok |
| blas3 | gemm | f32 | 512x512x512 | 2.831 ms | 94.82 | 1.11 | 86% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 3.665 ms | 36.62 | 1.72 | 66% | ok |
| blas3 | symm | f64 | 512x512x512 | 5.904 ms | 45.47 | 1.07 | 82% | ok |
| blas3 | syrk | f64 | 512x512x512 | 3.613 ms | 37.15 | 1.16 | 67% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 7.153 ms | 37.53 | 0.88 | 68% | ok |
| blas3 | trmm | f64 | 512x512x512 | 4.031 ms | 33.30 | 1.30 | 60% | ok |
| blas3 | trsm | f64 | 512x512x512 | 3.999 ms | 33.56 | 1.31 | 61% | ok |
| blas3 | trsm | f32 | 512x512x512 | 1.998 ms | 67.18 | 1.31 | 61% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 4.415 ms | 1.20 | 9.62 | 12% | ok |
| factor | lu | f64 | 512x512 | 20.948 ms | 4.27 | 0.20 | 8% | ok |
| factor | lu | f32 | 512x512 | 16.653 ms | 5.37 | 0.13 | 5% | ok |
| factor | cholesky | f64 | 512x512 | 11.768 ms | 3.80 | 0.36 | 7% | ok |
| factor | cholesky | f32 | 512x512 | 10.958 ms | 4.08 | 0.19 | 4% | ok |
| factor | ldlt | f64 | 512x512 | 11.757 ms | 3.81 | 0.36 | 7% | ok |
| factor | ldlt_bk | f64 | 512x512 | 4.507 ms | 9.93 | 0.93 | 18% | ok |
| factor | qr | f64 | 512x512 | 233.816 ms | 0.77 | 0.02 | 1% | ok |
| factor | lq | f64 | 512x512 | 44.028 ms | 4.06 | 0.10 | 7% | ok |
| factor | hessenberg | f64 | 512x512 | 298.199 ms | 1.50 | 0.01 | 3% | ok |
| factor | householder | f64 | 512x512 | 1.413 ms | 0.74 | 2.97 | 4%\* | ok |
| factor | inv | f64 | 512x512 | 98.933 ms | 2.71 | 0.04 | 5% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 19.018 ms | 4.70 | 0.22 | 8% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 27.958 ms | 0.80 | 0.04 | 1% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 98.158 ms | 1.54 | 0.01 | 3% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 505.237 ms | 0.30 | 0.00 | 1% | ok |
| eigen | eigenvalue | f64 | 256x256 | 47.777 ms | 3.51 | 0.02 | 6% | ok |
| eigen | schur | f64 | 256x256 | 143.476 ms | 2.92 | 0.01 | 5% | ok |
| eigen | svd | f64 | 256x256 | 163.131 ms | 2.26 | 0.01 | 4% | ok |
| eigen | expm | f64 | 256x256 | 19.232 ms | 13.09 | 0.05 | 24% | ok |
| eigen | sqrtm | f64 | 256x256 | 152.237 ms | 3.31 | 0.01 | 6% | ok |
| eigen | logm | f64 | 256x256 | 210.066 ms | 2.80 | 0.00 | 5% | ok |
| eigen | sylvester | f64 | 256x256 | 311.874 ms | 3.23 | 0.01 | 6% | ok |
| elementwise | exp | f64 | n=8388608 | 47.772 ms | 0.18 | 2.81 | 4% | ok |
| elementwise | log | f64 | n=8388608 | 35.716 ms | 0.23 | 3.76 | 5% | ok |
| elementwise | sin | f64 | n=8388608 | 32.295 ms | 0.26 | 4.16 | 5% | ok |
| elementwise | sqrt | f64 | n=8388608 | 3.222 ms | 2.60 | 41.66 | 54% | ok |
| elementwise | erf | f64 | n=8388608 | 86.924 ms | 0.10 | 1.54 | 2% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.629 ms | 4.16 | 43.30 | 56% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 1.014 ms | 2.58 | 26.84 | 35% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 5.302 ms | 7.90 | 16.61 | 22% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.765 ms | 0.68 | 2.41 | 3%\* | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 524.757 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.243 ms | 1.61 | 13.39 | 17%\* | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 15.233 ms | 0.73 | 0.05 | 1% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.656 ms | 0.45 | 0.03 | 1% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 9.120 ms | 1.23 | 0.08 | 2% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 33.389 ms | 0.67 | 0.02 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 35.224 ms | 0.64 | 0.02 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 16.698 ms | 1.34 | 0.04 | 2% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 39.742 ms | 0.05 | 0.00 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 2.972 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.474 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 50.318 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.314 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 17.120 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.363 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.473 ms | 0.90 | 0.06 | 2% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.354 ms | 2.13 | 8.53 | 11%\* | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.538 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.172 ms | 2.68 | 0.18 | 5% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.363 ms | 2.08 | 8.32 | 11%\* | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.129 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.403 ms | 0.74 | 0.02 | 1% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.778 ms | 0.97 | 3.89 | 5%\* | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.438 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.578 ms | 0.73 | 0.02 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.772 ms | 0.98 | 3.92 | 5%\* | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 6.170 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 237.351 ms | 1.30 | 0.00 | 2% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.787 ms | 1.89 | 7.54 | 10%\* | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 11.281 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 67.189 ms | 4.59 | 0.01 | 8% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.834 ms | 1.84 | 7.35 | 10%\* | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.648 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 481.437 ms | 1.28 | 0.00 | 2% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.986 ms | 0.42 | 1.69 | 2%\* | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 6.825 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 331.390 ms | 1.86 | 0.00 | 3% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.921 ms | 0.43 | 1.70 | 2%\* | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 37.379 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 28.601 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 31.501 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 15.992 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 19.014 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 18.649 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 27.162 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 31.738 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 18.341 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 20.685 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 18.620 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 17.397 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 19.112 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.046 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 1.656 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 11.653 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 1.382 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 1.314 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.030 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.552 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.890 ms | 2.94 | 32.96 | 43% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.019 ms | 1.30 | 14.53 | 19% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.314 ms | 1.13 | 12.68 | 16% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 18.859 ms | 2.04 | 15.41 | 20% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 56.095 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 58.841 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 50.979 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 5.909 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 1.255 ms | 13.37 | 53.48 | 69% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 8.899 ms | 30.16 | 0.47 | 54% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.244 ms | 68.68 | 72.97 | 124% | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.809 ms | 9.28 | 37.10 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.902 ms | 18.60 | 37.20 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.450 ms | 37.26 | 37.26 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.755 ms | 22.22 | 22.22 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 3.874 ms | 69.29 | 0.81 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 3.786 ms | 70.90 | 0.55 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 4.109 ms | 65.33 | 0.38 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 1.076 ms | 249.57 | 1.46 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 2.967 ms | 90.48 | 0.53 | n/a | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

