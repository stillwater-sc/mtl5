## mac-mini-m2 -- native, 1 thread, class medium

| | |
|---|---|
| CPU | Apple M2 (aarch64, 8 logical cores) |
| OS | macOS 26.4.1 |
| compiler | Apple Clang 21.0.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 55.2 GFLOP/s, f32 110.6 GFLOP/s |
| ... hardware, NEON | f64 55.2, f32 110.6 GFLOP/s |
| ... this build, scalar | f64 27.7, f32 27.6 GFLOP/s |
| bandwidth | read 36.9, update 77.3, triad 73.3 GB/s (ceiling 77.3) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 36% | 118% | 0 |
| blas2 | 10 | 33% | 105% | 0 |
| blas3 | 10 | 26% | 26% | 0 |
| factor | 12 | 7% | 18% | 0 |
| eigen | 10 | 5% | 15% | 0 |
| elementwise | 5 | 5% | 57% | 0 |
| sparse | 6 | 22% | 57% | 0 |
| direct | 19 | 2% | 11% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 12 | 3% | 10% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 19% | 43% | 0 |
| mg | 1 | 20% | 20% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 36% | 60% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 2.426 ms | 6.92 | 55.33 | 72% | ok |
| blas1 | dot | f32 | n=8388608 | 2.399 ms | 6.99 | 27.97 | 36% | ok |
| blas1 | axpy | f64 | n=8388608 | 2.622 ms | 6.40 | 76.77 | 99% | ok |
| blas1 | axpy | f32 | n=8388608 | 1.257 ms | 13.35 | 80.08 | 104% | ok |
| blas1 | scale | f64 | n=8388608 | 1.477 ms | 5.68 | 90.90 | 118% | ok |
| blas1 | two_norm | f64 | n=8388608 | 2.402 ms | 6.99 | 27.94 | 36% | ok |
| blas1 | one_norm | f64 | n=8388608 | 7.185 ms | 1.17 | 9.34 | 12% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 19.166 ms | 0.44 | 3.50 | 5% | ok |
| blas1 | sum | f64 | n=8388608 | 7.185 ms | 1.17 | 9.34 | 12% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 44.118 ms | 4.18 | 3.04 | 8% | ok |
| blas2 | gemv | f64 | n=4096 | 5.113 ms | 6.56 | 26.26 | 34% | ok |
| blas2 | gemv | f32 | n=4096 | 4.864 ms | 6.90 | 13.80 | 18% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 5.475 ms | 6.13 | 24.53 | 32% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 1.187 ms | 28.27 | 56.56 | 73% | ok |
| blas2 | symv | f64 | n=4096 | 4.499 ms | 7.46 | 14.93 | 19% | ok |
| blas2 | trmv | f64 | n=4096 | 2.585 ms | 6.49 | 25.99 | 34% | ok |
| blas2 | trmv | f32 | n=4096 | 2.484 ms | 6.76 | 13.52 | 17% | ok |
| blas2 | trsv | f64 | n=4096 | 2.596 ms | 6.46 | 25.87 | 33% | ok |
| blas2 | trsv | f32 | n=4096 | 2.467 ms | 6.80 | 13.61 | 18% | ok |
| blas2 | ger | f64 | n=4096 | 3.307 ms | 10.15 | 81.19 | 105% | ok |
| blas3 | gemm | f64 | 512x512x512 | 18.389 ms | 14.60 | 0.34 | 26% | ok |
| blas3 | gemm | f32 | 512x512x512 | 9.473 ms | 28.34 | 0.33 | 26% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 11.023 ms | 12.18 | 0.57 | 22% | ok |
| blas3 | symm | f64 | 512x512x512 | 18.988 ms | 14.14 | 0.33 | 26% | ok |
| blas3 | syrk | f64 | 512x512x512 | 12.273 ms | 10.94 | 0.34 | 20% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 20.546 ms | 13.07 | 0.31 | 24% | ok |
| blas3 | trmm | f64 | 512x512x512 | 9.277 ms | 14.47 | 0.57 | 26% | ok |
| blas3 | trsm | f64 | 512x512x512 | 9.246 ms | 14.52 | 0.57 | 26% | ok |
| blas3 | trsm | f32 | 512x512x512 | 4.736 ms | 28.34 | 0.55 | 26% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 4.406 ms | 1.20 | 9.64 | 12% | ok |
| factor | lu | f64 | 512x512 | 20.929 ms | 4.28 | 0.20 | 8% | ok |
| factor | lu | f32 | 512x512 | 16.755 ms | 5.34 | 0.13 | 5% | ok |
| factor | cholesky | f64 | 512x512 | 11.758 ms | 3.80 | 0.36 | 7% | ok |
| factor | cholesky | f32 | 512x512 | 10.960 ms | 4.08 | 0.19 | 4% | ok |
| factor | ldlt | f64 | 512x512 | 11.764 ms | 3.80 | 0.36 | 7% | ok |
| factor | ldlt_bk | f64 | 512x512 | 4.494 ms | 9.96 | 0.93 | 18% | ok |
| factor | qr | f64 | 512x512 | 231.768 ms | 0.77 | 0.02 | 1% | ok |
| factor | lq | f64 | 512x512 | 43.979 ms | 4.07 | 0.10 | 7% | ok |
| factor | hessenberg | f64 | 512x512 | 297.319 ms | 1.50 | 0.01 | 3% | ok |
| factor | householder | f64 | 512x512 | 1.410 ms | 0.74 | 2.97 | 4%\* | ok |
| factor | inv | f64 | 512x512 | 98.898 ms | 2.71 | 0.04 | 5% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 19.032 ms | 4.70 | 0.22 | 9% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 27.720 ms | 0.81 | 0.04 | 1% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 98.374 ms | 1.53 | 0.01 | 3% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 500.099 ms | 0.30 | 0.00 | 1% | ok |
| eigen | eigenvalue | f64 | 256x256 | 47.759 ms | 3.51 | 0.02 | 6% | ok |
| eigen | schur | f64 | 256x256 | 143.408 ms | 2.92 | 0.01 | 5% | ok |
| eigen | svd | f64 | 256x256 | 162.940 ms | 2.27 | 0.01 | 4% | ok |
| eigen | expm | f64 | 256x256 | 30.393 ms | 8.28 | 0.03 | 15% | ok |
| eigen | sqrtm | f64 | 256x256 | 155.597 ms | 3.23 | 0.01 | 6% | ok |
| eigen | logm | f64 | 256x256 | 233.084 ms | 2.52 | 0.00 | 5% | ok |
| eigen | sylvester | f64 | 256x256 | 319.995 ms | 3.15 | 0.00 | 6% | ok |
| elementwise | exp | f64 | n=8388608 | 47.359 ms | 0.18 | 2.83 | 4% | ok |
| elementwise | log | f64 | n=8388608 | 35.579 ms | 0.24 | 3.77 | 5% | ok |
| elementwise | sin | f64 | n=8388608 | 31.645 ms | 0.27 | 4.24 | 5% | ok |
| elementwise | sqrt | f64 | n=8388608 | 3.038 ms | 2.76 | 44.18 | 57% | ok |
| elementwise | erf | f64 | n=8388608 | 86.708 ms | 0.10 | 1.55 | 2% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.615 ms | 4.25 | 44.25 | 57% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.991 ms | 2.64 | 27.46 | 36% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 5.154 ms | 8.13 | 17.09 | 22% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.646 ms | 0.70 | 2.48 | 3%\* | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 524.332 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.230 ms | 1.63 | 13.54 | 18%\* | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 15.214 ms | 0.74 | 0.05 | 1% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.797 ms | 0.45 | 0.03 | 1% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 9.106 ms | 1.23 | 0.08 | 2% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 33.137 ms | 0.68 | 0.02 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 35.325 ms | 0.63 | 0.02 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 16.570 ms | 1.35 | 0.04 | 2% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 39.695 ms | 0.05 | 0.00 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 2.979 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.529 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 50.438 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.311 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 17.381 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.347 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.446 ms | 0.90 | 0.06 | 2% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.355 ms | 2.13 | 8.53 | 11%\* | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.493 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.137 ms | 2.70 | 0.18 | 5% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.362 ms | 2.09 | 8.36 | 11%\* | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.131 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.204 ms | 0.74 | 0.02 | 1% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.770 ms | 0.98 | 3.93 | 5%\* | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.445 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.557 ms | 0.73 | 0.02 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.781 ms | 0.97 | 3.87 | 5%\* | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 6.176 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 216.854 ms | 1.42 | 0.00 | 3% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.786 ms | 1.89 | 7.54 | 10%\* | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 11.211 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 67.056 ms | 4.60 | 0.01 | 8% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.833 ms | 1.84 | 7.35 | 10%\* | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.674 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 488.421 ms | 1.26 | 0.00 | 2% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.906 ms | 0.43 | 1.70 | 2%\* | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 6.863 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 333.589 ms | 1.85 | 0.00 | 3% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.955 ms | 0.42 | 1.69 | 2%\* | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 38.192 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 30.048 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 31.994 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 16.407 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 19.493 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 18.900 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 29.215 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 32.380 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 18.644 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 21.651 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 19.553 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 18.376 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 20.446 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.046 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 1.645 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 11.690 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 1.377 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 1.312 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.030 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.555 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.890 ms | 2.94 | 32.95 | 43% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.022 ms | 1.29 | 14.51 | 19% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.317 ms | 1.13 | 12.66 | 16% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 18.920 ms | 2.03 | 15.36 | 20% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 55.790 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 58.759 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 50.249 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 6.086 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 2.400 ms | 6.99 | 27.96 | 36% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 18.797 ms | 14.28 | 0.22 | 26% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.509 ms | 32.94 | 35.00 | 60% | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.020 ms | 16.44 | 65.76 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 2.572 ms | 6.52 | 13.05 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.983 ms | 17.07 | 17.07 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.991 ms | 16.93 | 16.93 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 9.495 ms | 28.27 | 0.33 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 13.260 ms | 20.24 | 0.16 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 13.812 ms | 19.44 | 0.11 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 13.807 ms | 19.44 | 0.11 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 13.412 ms | 20.01 | 0.12 | n/a | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

