# mtl5_bench platform characterization

Class `medium`, variants native native-fast blas, threads 1,4,8, CPUs unpinned, clock policy not applied (macOS manages clocks), 2026-12-04T21:51:23Z.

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

## mac-mini-m2 -- native, 4 threads, class medium

| | |
|---|---|
| CPU | Apple M2 (aarch64, 8 logical cores) |
| OS | macOS 26.4.1 |
| compiler | Apple Clang 21.0.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 201.2 GFLOP/s, f32 400.6 GFLOP/s |
| ... hardware, NEON | f64 201.2, f32 400.6 GFLOP/s |
| ... this build, scalar | f64 100.8, f32 100.7 GFLOP/s |
| bandwidth | read 63.6, update 76.8, triad 70.6 GB/s (ceiling 76.8) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 87% | 128% | 0 | 27% |
| blas2 | 10 | 65% | 106% | 0 | 25% |
| blas3 | 10 | 7% | 18% | 0 | 25% |
| factor | 12 | 2% | 11% | 0 | 35% |
| eigen | 10 | 1% | 6% | 0 | 25% |
| elementwise | 5 | 5% | 57% | 0 | 25% |
| sparse | 6 | 36% | 97% | 0 | 25% |
| direct | 19 | 0% | 10% | 0 | 25% |
| ordering | 5 | n/a | n/a | 0 | 25% |
| direct3d | 12 | 2% | 9% | 0 | 25% |
| krylov | 13 | n/a | n/a | 0 | 25% |
| pc | 7 | n/a | n/a | 0 | 25% |
| smoother | 3 | 19% | 43% | 0 | 25% |
| mg | 1 | 20% | 20% | 0 | 24% |
| sparse_eig | 4 | n/a | n/a | 0 | 25% |
| mixed | 3 | 36% | 46% | 0 | 25% |
| integer | 9 | n/a | n/a | 0 | 63% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 2.059 ms | 8.15 | 65.18 | 85% | ok | 1.2x (29%) |
| blas1 | dot | f32 | n=8388608 | 1.002 ms | 16.75 | 66.98 | 87% | ok | 2.4x (60%) |
| blas1 | axpy | f64 | n=8388608 | 2.586 ms | 6.49 | 77.84 | 101% | ok | 1.0x (25%) |
| blas1 | axpy | f32 | n=8388608 | 1.167 ms | 14.38 | 86.29 | 112% | ok | 1.1x (27%) |
| blas1 | scale | f64 | n=8388608 | 1.368 ms | 6.13 | 98.12 | 128% | ok | 1.1x (27%) |
| blas1 | two_norm | f64 | n=8388608 | 1.004 ms | 16.72 | 66.87 | 87% | ok | 2.4x (60%) |
| blas1 | one_norm | f64 | n=8388608 | 7.191 ms | 1.17 | 9.33 | 12% | ok | 1.0x (25%) |
| blas1 | infinity_norm | f64 | n=8388608 | 19.194 ms | 0.44 | 3.50 | 5% | ok | 1.0x (25%) |
| blas1 | sum | f64 | n=8388608 | 7.191 ms | 1.17 | 9.33 | 12% | ok | 1.0x (25%) |
| blas1 | dot_k3 | f64 | n=8388608 | 43.264 ms | 4.27 | 3.10 | 4% | ok | 1.0x (25%) |
| blas2 | gemv | f64 | n=4096 | 2.039 ms | 16.46 | 65.87 | 86% | ok | 2.5x (63%) |
| blas2 | gemv | f32 | n=4096 | 1.346 ms | 24.94 | 49.90 | 65% | ok | 3.6x (90%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 2.295 ms | 14.62 | 58.52 | 76% | ok | 2.4x (60%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 1.175 ms | 28.55 | 57.13 | 74% | ok | 1.0x (25%) |
| blas2 | symv | f64 | n=4096 | 4.095 ms | 8.19 | 16.40 | 21% | ok | 1.1x (27%) |
| blas2 | trmv | f64 | n=4096 | 2.585 ms | 6.49 | 25.98 | 34% | ok | 1.0x (25%) |
| blas2 | trmv | f32 | n=4096 | 2.486 ms | 6.75 | 13.51 | 18% | ok | 1.0x (25%) |
| blas2 | trsv | f64 | n=4096 | 2.594 ms | 6.47 | 25.89 | 34% | ok | 1.0x (25%) |
| blas2 | trsv | f32 | n=4096 | 2.471 ms | 6.79 | 13.59 | 18% | ok | 1.0x (25%) |
| blas2 | ger | f64 | n=4096 | 3.306 ms | 10.15 | 81.22 | 106% | ok | 1.0x (25%) |
| blas3 | gemm | f64 | 512x512x512 | 7.446 ms | 36.05 | 0.84 | 18% | ok | 2.5x (62%) |
| blas3 | gemm | f32 | 512x512x512 | 3.738 ms | 71.82 | 0.84 | 18% | ok | 2.5x (63%) |
| blas3 | gemmt | f64 | 512x512x512 | 11.334 ms | 11.84 | 0.56 | 6% | ok | 1.0x (24%) |
| blas3 | symm | f64 | 512x512x512 | 19.016 ms | 14.12 | 0.33 | 7% | ok | 1.0x (25%) |
| blas3 | syrk | f64 | 512x512x512 | 12.351 ms | 10.87 | 0.34 | 5% | ok | 1.0x (25%) |
| blas3 | syr2k | f64 | 512x512x512 | 20.590 ms | 13.04 | 0.31 | 6% | ok | 1.0x (25%) |
| blas3 | trmm | f64 | 512x512x512 | 9.871 ms | 13.60 | 0.53 | 7% | ok | 0.9x (23%) |
| blas3 | trsm | f64 | 512x512x512 | 9.494 ms | 14.14 | 0.55 | 7% | ok | 1.0x (24%) |
| blas3 | trsm | f32 | 512x512x512 | 4.739 ms | 28.32 | 0.55 | 7% | ok | 1.0x (25%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 4.411 ms | 1.20 | 9.63 | 13% | ok | 1.0x (25%) |
| factor | lu | f64 | 512x512 | 14.136 ms | 6.33 | 0.30 | 3% | ok | 1.5x (37%) |
| factor | lu | f32 | 512x512 | 11.117 ms | 8.05 | 0.19 | 2% | ok | 1.5x (38%) |
| factor | cholesky | f64 | 512x512 | 11.756 ms | 3.81 | 0.36 | 2% | ok | 1.0x (25%) |
| factor | cholesky | f32 | 512x512 | 10.960 ms | 4.08 | 0.19 | 1% | ok | 1.0x (25%) |
| factor | ldlt | f64 | 512x512 | 11.772 ms | 3.80 | 0.36 | 2% | ok | 1.0x (25%) |
| factor | ldlt_bk | f64 | 512x512 | 4.495 ms | 9.95 | 0.93 | 5% | ok | 1.0x (25%) |
| factor | qr | f64 | 512x512 | 164.884 ms | 1.09 | 0.03 | 1% | ok | 1.4x (35%) |
| factor | lq | f64 | 512x512 | 28.715 ms | 6.23 | 0.15 | 3% | ok | 1.5x (38%) |
| factor | hessenberg | f64 | 512x512 | 224.231 ms | 2.00 | 0.02 | 1% | ok | 1.3x (33%) |
| factor | householder | f64 | 512x512 | 0.487 ms | 2.15 | 8.61 | 11%\* | ok | 2.9x (72%) |
| factor | inv | f64 | 512x512 | 92.216 ms | 2.91 | 0.05 | 1% | ok | 1.1x (27%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 13.436 ms | 6.66 | 0.31 | 3% | ok | 1.4x (35%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 27.687 ms | 0.81 | 0.04 | 0% | ok | 1.0x (25%) |
| eigen | eigen_symmetric | f64 | 256x256 | 98.459 ms | 1.53 | 0.01 | 1% | ok | 1.0x (25%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 505.845 ms | 0.30 | 0.00 | 0% | ok | 1.0x (25%) |
| eigen | eigenvalue | f64 | 256x256 | 47.790 ms | 3.51 | 0.02 | 2% | ok | 1.0x (25%) |
| eigen | schur | f64 | 256x256 | 142.727 ms | 2.94 | 0.01 | 1% | ok | 1.0x (25%) |
| eigen | svd | f64 | 256x256 | 162.857 ms | 2.27 | 0.01 | 1% | ok | 1.0x (25%) |
| eigen | expm | f64 | 256x256 | 21.050 ms | 11.96 | 0.05 | 6% | ok | 1.4x (36%) |
| eigen | sqrtm | f64 | 256x256 | 151.595 ms | 3.32 | 0.01 | 2% | ok | 1.0x (26%) |
| eigen | logm | f64 | 256x256 | 212.871 ms | 2.76 | 0.00 | 1% | ok | 1.1x (27%) |
| eigen | sylvester | f64 | 256x256 | 312.243 ms | 3.22 | 0.01 | 2% | ok | 1.0x (26%) |
| elementwise | exp | f64 | n=8388608 | 47.946 ms | 0.17 | 2.80 | 4% | ok | 1.0x (25%) |
| elementwise | log | f64 | n=8388608 | 35.630 ms | 0.24 | 3.77 | 5% | ok | 1.0x (25%) |
| elementwise | sin | f64 | n=8388608 | 32.361 ms | 0.26 | 4.15 | 5% | ok | 1.0x (24%) |
| elementwise | sqrt | f64 | n=8388608 | 3.045 ms | 2.76 | 44.08 | 57% | ok | 1.0x (25%) |
| elementwise | erf | f64 | n=8388608 | 86.701 ms | 0.10 | 1.55 | 2% | ok | 1.0x (25%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.366 ms | 7.16 | 74.45 | 97% | ok | 1.7x (42%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.987 ms | 2.65 | 27.59 | 36% | ok | 1.0x (25%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 1.739 ms | 24.08 | 50.62 | 66% | ok | 3.0x (74%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.677 ms | 0.70 | 2.46 | 3%\* | ok | 1.0x (25%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 530.752 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.317 ms | 1.52 | 12.64 | 16%\* | ok | 0.9x (23%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 15.329 ms | 0.73 | 0.05 | 0% | ok | 1.0x (25%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.932 ms | 0.45 | 0.03 | 0% | ok | 1.0x (25%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 9.226 ms | 1.21 | 0.08 | 1% | ok | 1.0x (25%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 33.143 ms | 0.68 | 0.02 | 0% | ok | 1.0x (25%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 35.395 ms | 0.63 | 0.02 | 0% | ok | 1.0x (25%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 16.720 ms | 1.34 | 0.04 | 1% | ok | 1.0x (25%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 39.628 ms | 0.05 | 0.00 | 0% | ok | 1.0x (25%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 2.978 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.538 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 50.240 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.310 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 17.187 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.358 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.408 ms | 0.90 | 0.06 | 0% | ok | 1.0x (25%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.386 ms | 1.96 | 7.84 | 10%\* | ok | 0.9x (23%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.498 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.151 ms | 2.69 | 0.18 | 1% | ok | 1.0x (25%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.395 ms | 1.91 | 7.66 | 10%\* | ok | 0.9x (23%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.124 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.226 ms | 0.74 | 0.02 | 0% | ok | 1.0x (25%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.772 ms | 0.98 | 3.92 | 5%\* | ok | 1.0x (25%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.439 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.599 ms | 0.73 | 0.02 | 0% | ok | 1.0x (25%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.768 ms | 0.98 | 3.94 | 5%\* | ok | 1.0x (25%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 6.170 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 216.408 ms | 1.43 | 0.00 | 1% | ok | 1.0x (25%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.890 ms | 1.78 | 7.13 | 9%\* | ok | 0.9x (24%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 11.235 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 67.092 ms | 4.60 | 0.01 | 2% | ok | 1.0x (25%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.939 ms | 1.74 | 6.95 | 9%\* | ok | 0.9x (24%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.672 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 490.178 ms | 1.26 | 0.00 | 1% | ok | 1.0x (25%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.974 ms | 0.42 | 1.69 | 2%\* | ok | 1.0x (25%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 6.870 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 334.636 ms | 1.84 | 0.00 | 1% | ok | 1.0x (25%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.987 ms | 0.42 | 1.69 | 2%\* | ok | 1.0x (25%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 38.168 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 30.100 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 31.915 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 16.403 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 19.499 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 18.911 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 29.145 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 32.461 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 18.652 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 21.651 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 19.526 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 18.362 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 20.444 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.046 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | ilu_0 | f64 | 128^2 grid | 1.657 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | ilut | f64 | 128^2 grid | 11.700 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | ic_0 | f64 | 128^2 grid | 1.380 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | ildl | f64 | 128^2 grid | 1.314 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | ssor | f64 | 128^2 grid | 0.030 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.555 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.890 ms | 2.94 | 32.97 | 43% | ok | 1.0x (25%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.020 ms | 1.30 | 14.52 | 19% | ok | 1.0x (25%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.315 ms | 1.13 | 12.67 | 17% | ok | 1.0x (25%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 19.313 ms | 1.99 | 15.05 | 20% | ok | 1.0x (24%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 56.100 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 58.966 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 49.966 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 6.104 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| mixed | dot | f32>f64 | n=8388608 | 2.400 ms | 6.99 | 27.96 | 36% | ok | 1.0x (25%) |
| mixed | gemm | f32>f64 | 512x512x512 | 5.191 ms | 51.71 | 0.81 | 26% | ok | 3.6x (91%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.510 ms | 32.91 | 34.97 | 46% | ok | 1.0x (25%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.022 ms | 16.42 | 65.66 | n/a | ok | 1.0x (25%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 2.569 ms | 6.53 | 13.06 | n/a | ok | 1.0x (25%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.985 ms | 17.03 | 17.03 | n/a | ok | 1.0x (25%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.985 ms | 17.04 | 17.04 | n/a | ok | 1.0x (25%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 3.741 ms | 71.76 | 0.84 | n/a | ok | 2.5x (63%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 3.681 ms | 72.93 | 0.57 | n/a | ok | 3.6x (90%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 3.957 ms | 67.84 | 0.40 | n/a | ok | 3.5x (87%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 3.957 ms | 67.84 | 0.40 | n/a | ok | 3.5x (87%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 3.738 ms | 71.81 | 0.42 | n/a | ok | 3.6x (90%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

## mac-mini-m2 -- native, 8 threads, class medium

| | |
|---|---|
| CPU | Apple M2 (aarch64, 8 logical cores) |
| OS | macOS 26.4.1 |
| compiler | Apple Clang 21.0.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 272.8 GFLOP/s, f32 545.6 GFLOP/s |
| ... hardware, NEON | f64 272.8, f32 545.6 GFLOP/s |
| ... this build, scalar | f64 137.1, f32 136.6 GFLOP/s |
| bandwidth | read 62.0, update 76.0, triad 60.8 GB/s (ceiling 76.0) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 87% | 133% | 0 | 14% |
| blas2 | 10 | 39% | 107% | 0 | 13% |
| blas3 | 10 | 5% | 20% | 0 | 13% |
| factor | 12 | 1% | 7% | 0 | 16% |
| eigen | 10 | 1% | 4% | 0 | 13% |
| elementwise | 5 | 5% | 58% | 0 | 12% |
| sparse | 6 | 36% | 116% | 0 | 13% |
| direct | 19 | 0% | 10% | 0 | 12% |
| ordering | 5 | n/a | n/a | 0 | 12% |
| direct3d | 12 | 2% | 9% | 0 | 12% |
| krylov | 13 | n/a | n/a | 0 | 13% |
| pc | 7 | n/a | n/a | 0 | 13% |
| smoother | 3 | 19% | 43% | 0 | 13% |
| mg | 1 | 18% | 18% | 0 | 11% |
| sparse_eig | 4 | n/a | n/a | 0 | 13% |
| mixed | 3 | 37% | 46% | 0 | 12% |
| integer | 9 | n/a | n/a | 0 | 44% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 2.016 ms | 8.32 | 66.58 | 88% | ok | 1.2x (15%) |
| blas1 | dot | f32 | n=8388608 | 1.010 ms | 16.61 | 66.43 | 87% | ok | 2.4x (30%) |
| blas1 | axpy | f64 | n=8388608 | 2.539 ms | 6.61 | 79.30 | 104% | ok | 1.0x (13%) |
| blas1 | axpy | f32 | n=8388608 | 1.164 ms | 14.42 | 86.49 | 114% | ok | 1.1x (14%) |
| blas1 | scale | f64 | n=8388608 | 1.330 ms | 6.31 | 100.90 | 133% | ok | 1.1x (14%) |
| blas1 | two_norm | f64 | n=8388608 | 1.014 ms | 16.55 | 66.18 | 87% | ok | 2.4x (30%) |
| blas1 | one_norm | f64 | n=8388608 | 7.191 ms | 1.17 | 9.33 | 12% | ok | 1.0x (12%) |
| blas1 | infinity_norm | f64 | n=8388608 | 19.179 ms | 0.44 | 3.50 | 5% | ok | 1.0x (12%) |
| blas1 | sum | f64 | n=8388608 | 7.191 ms | 1.17 | 9.33 | 12% | ok | 1.0x (12%) |
| blas1 | dot_k3 | f64 | n=8388608 | 42.997 ms | 4.29 | 3.12 | 4% | ok | 1.0x (13%) |
| blas2 | gemv | f64 | n=4096 | 2.058 ms | 16.30 | 65.24 | 86% | ok | 2.5x (31%) |
| blas2 | gemv | f32 | n=4096 | 1.066 ms | 31.47 | 62.97 | 83% | ok | 4.6x (57%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 3.605 ms | 9.31 | 37.24 | 49% | ok | 1.5x (19%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 2.287 ms | 14.67 | 29.36 | 39% | ok | 0.5x (6%) |
| blas2 | symv | f64 | n=4096 | 4.557 ms | 7.36 | 14.74 | 19% | ok | 1.0x (12%) |
| blas2 | trmv | f64 | n=4096 | 2.587 ms | 6.49 | 25.97 | 34% | ok | 1.0x (12%) |
| blas2 | trmv | f32 | n=4096 | 2.486 ms | 6.75 | 13.51 | 18% | ok | 1.0x (12%) |
| blas2 | trsv | f64 | n=4096 | 2.596 ms | 6.46 | 25.88 | 34% | ok | 1.0x (13%) |
| blas2 | trsv | f32 | n=4096 | 2.469 ms | 6.79 | 13.60 | 18% | ok | 1.0x (12%) |
| blas2 | ger | f64 | n=4096 | 3.299 ms | 10.17 | 81.38 | 107% | ok | 1.0x (13%) |
| blas3 | gemm | f64 | 512x512x512 | 4.910 ms | 54.67 | 1.28 | 20% | ok | 3.7x (47%) |
| blas3 | gemm | f32 | 512x512x512 | 2.710 ms | 99.04 | 1.16 | 18% | ok | 3.5x (44%) |
| blas3 | gemmt | f64 | 512x512x512 | 11.608 ms | 11.56 | 0.54 | 4% | ok | 0.9x (12%) |
| blas3 | symm | f64 | 512x512x512 | 18.953 ms | 14.16 | 0.33 | 5% | ok | 1.0x (13%) |
| blas3 | syrk | f64 | 512x512x512 | 12.399 ms | 10.82 | 0.34 | 4% | ok | 1.0x (12%) |
| blas3 | syr2k | f64 | 512x512x512 | 20.840 ms | 12.88 | 0.30 | 5% | ok | 1.0x (12%) |
| blas3 | trmm | f64 | 512x512x512 | 9.542 ms | 14.07 | 0.55 | 5% | ok | 1.0x (12%) |
| blas3 | trsm | f64 | 512x512x512 | 9.508 ms | 14.12 | 0.55 | 5% | ok | 1.0x (12%) |
| blas3 | trsm | f32 | 512x512x512 | 4.731 ms | 28.37 | 0.55 | 5% | ok | 1.0x (13%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 4.401 ms | 1.21 | 9.65 | 13% | ok | 1.0x (13%) |
| factor | lu | f64 | 512x512 | 16.746 ms | 5.34 | 0.25 | 2% | ok | 1.2x (16%) |
| factor | lu | f32 | 512x512 | 13.449 ms | 6.65 | 0.16 | 1% | ok | 1.2x (16%) |
| factor | cholesky | f64 | 512x512 | 11.800 ms | 3.79 | 0.36 | 1% | ok | 1.0x (12%) |
| factor | cholesky | f32 | 512x512 | 10.992 ms | 4.07 | 0.19 | 1% | ok | 1.0x (12%) |
| factor | ldlt | f64 | 512x512 | 11.819 ms | 3.79 | 0.35 | 1% | ok | 1.0x (12%) |
| factor | ldlt_bk | f64 | 512x512 | 4.474 ms | 10.00 | 0.94 | 4% | ok | 1.0x (13%) |
| factor | qr | f64 | 512x512 | 167.742 ms | 1.07 | 0.03 | 0% | ok | 1.4x (17%) |
| factor | lq | f64 | 512x512 | 30.734 ms | 5.82 | 0.14 | 2% | ok | 1.4x (18%) |
| factor | hessenberg | f64 | 512x512 | 236.767 ms | 1.89 | 0.02 | 1% | ok | 1.3x (16%) |
| factor | householder | f64 | 512x512 | 0.807 ms | 1.30 | 5.20 | 7%\* | ok | 1.7x (22%) |
| factor | inv | f64 | 512x512 | 94.330 ms | 2.85 | 0.04 | 1% | ok | 1.0x (13%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 15.714 ms | 5.69 | 0.27 | 2% | ok | 1.2x (15%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 27.825 ms | 0.80 | 0.04 | 0% | ok | 1.0x (12%) |
| eigen | eigen_symmetric | f64 | 256x256 | 97.989 ms | 1.54 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 506.726 ms | 0.30 | 0.00 | 0% | ok | 1.0x (12%) |
| eigen | eigenvalue | f64 | 256x256 | 47.765 ms | 3.51 | 0.02 | 1% | ok | 1.0x (12%) |
| eigen | schur | f64 | 256x256 | 143.550 ms | 2.92 | 0.01 | 1% | ok | 1.0x (12%) |
| eigen | svd | f64 | 256x256 | 163.159 ms | 2.26 | 0.01 | 1% | ok | 1.0x (12%) |
| eigen | expm | f64 | 256x256 | 22.541 ms | 11.16 | 0.05 | 4% | ok | 1.3x (17%) |
| eigen | sqrtm | f64 | 256x256 | 152.185 ms | 3.31 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | logm | f64 | 256x256 | 215.784 ms | 2.72 | 0.00 | 1% | ok | 1.1x (14%) |
| eigen | sylvester | f64 | 256x256 | 311.529 ms | 3.23 | 0.01 | 1% | ok | 1.0x (13%) |
| elementwise | exp | f64 | n=8388608 | 47.104 ms | 0.18 | 2.85 | 4% | ok | 1.0x (13%) |
| elementwise | log | f64 | n=8388608 | 35.646 ms | 0.24 | 3.77 | 5% | ok | 1.0x (12%) |
| elementwise | sin | f64 | n=8388608 | 32.101 ms | 0.26 | 4.18 | 6% | ok | 1.0x (12%) |
| elementwise | sqrt | f64 | n=8388608 | 3.041 ms | 2.76 | 44.14 | 58% | ok | 1.0x (12%) |
| elementwise | erf | f64 | n=8388608 | 85.874 ms | 0.10 | 1.56 | 2% | ok | 1.0x (13%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.310 ms | 8.46 | 87.97 | 116% | ok | 2.0x (25%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 1.006 ms | 2.60 | 27.05 | 36% | ok | 1.0x (12%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 1.763 ms | 23.76 | 49.95 | 66% | ok | 2.9x (37%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.663 ms | 0.70 | 2.47 | 3%\* | ok | 1.0x (12%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 524.228 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.401 ms | 1.43 | 11.88 | 16%\* | ok | 0.9x (11%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 15.467 ms | 0.72 | 0.05 | 0% | ok | 1.0x (12%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.960 ms | 0.45 | 0.03 | 0% | ok | 1.0x (12%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 9.305 ms | 1.20 | 0.08 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 33.191 ms | 0.67 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 35.566 ms | 0.63 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 16.869 ms | 1.33 | 0.04 | 0% | ok | 1.0x (12%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 39.866 ms | 0.05 | 0.00 | 0% | ok | 1.0x (12%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 2.985 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.552 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 50.392 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.314 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 17.376 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.358 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.419 ms | 0.90 | 0.06 | 0% | ok | 1.0x (13%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.402 ms | 1.88 | 7.53 | 10%\* | ok | 0.9x (11%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.494 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.137 ms | 2.70 | 0.18 | 1% | ok | 1.0x (13%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.407 ms | 1.86 | 7.43 | 10%\* | ok | 0.9x (11%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.129 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.117 ms | 0.74 | 0.02 | 0% | ok | 1.0x (13%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.773 ms | 0.98 | 3.91 | 5%\* | ok | 1.0x (12%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.443 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.563 ms | 0.73 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.776 ms | 0.97 | 3.90 | 5%\* | ok | 1.0x (13%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 6.181 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 216.646 ms | 1.42 | 0.00 | 1% | ok | 1.0x (13%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.969 ms | 1.71 | 6.84 | 9%\* | ok | 0.9x (11%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 11.260 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 67.020 ms | 4.60 | 0.01 | 2% | ok | 1.0x (13%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 2.015 ms | 1.67 | 6.69 | 9%\* | ok | 0.9x (11%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.675 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 490.551 ms | 1.26 | 0.00 | 0% | ok | 1.0x (12%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 8.243 ms | 0.41 | 1.63 | 2%\* | ok | 1.0x (12%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 6.865 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 334.600 ms | 1.84 | 0.00 | 1% | ok | 1.0x (12%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 8.167 ms | 0.41 | 1.65 | 2%\* | ok | 1.0x (12%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 38.169 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 30.005 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 31.906 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 16.384 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 19.476 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 18.884 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 29.150 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 32.348 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 18.634 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 21.644 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 19.508 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 18.361 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 20.432 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.046 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ilu_0 | f64 | 128^2 grid | 1.660 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ilut | f64 | 128^2 grid | 11.659 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ic_0 | f64 | 128^2 grid | 1.378 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ildl | f64 | 128^2 grid | 1.293 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ssor | f64 | 128^2 grid | 0.030 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.553 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.889 ms | 2.94 | 32.98 | 43% | ok | 1.0x (13%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.021 ms | 1.29 | 14.51 | 19% | ok | 1.0x (13%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.316 ms | 1.13 | 12.66 | 17% | ok | 1.0x (13%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 21.597 ms | 1.78 | 13.46 | 18% | ok | 0.9x (11%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 55.994 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 58.909 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 50.132 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 6.083 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| mixed | dot | f32>f64 | n=8388608 | 2.400 ms | 6.99 | 27.96 | 37% | ok | 1.0x (12%) |
| mixed | gemm | f32>f64 | 512x512x512 | 4.096 ms | 65.54 | 1.02 | 24% | ok | 4.6x (57%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.510 ms | 32.90 | 34.96 | 46% | ok | 1.0x (12%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.018 ms | 16.48 | 65.92 | n/a | ok | 1.0x (13%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 2.572 ms | 6.52 | 13.05 | n/a | ok | 1.0x (13%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.992 ms | 16.91 | 16.91 | n/a | ok | 1.0x (12%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.991 ms | 16.93 | 16.93 | n/a | ok | 1.0x (13%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 2.708 ms | 99.12 | 1.16 | n/a | ok | 3.5x (44%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 2.850 ms | 94.18 | 0.74 | n/a | ok | 4.7x (58%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 3.314 ms | 81.00 | 0.47 | n/a | ok | 4.2x (52%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 3.313 ms | 81.03 | 0.47 | n/a | ok | 4.2x (52%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 2.963 ms | 90.60 | 0.53 | n/a | ok | 4.5x (57%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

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

## mac-mini-m2 -- native-fast, 4 threads, class medium

| | |
|---|---|
| CPU | Apple M2 (aarch64, 8 logical cores) |
| OS | macOS 26.4.1 |
| compiler | Apple Clang 21.0.0 |
| build | ` -O3 -DNDEBUG`, SIMD NEON |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 202.2 GFLOP/s, f32 405.1 GFLOP/s |
| ... hardware, NEON | f64 202.2, f32 405.1 GFLOP/s |
| ... this build, NEON | f64 202.1, f32 404.0 GFLOP/s |
| bandwidth | read 58.0, update 72.2, triad 65.9 GB/s (ceiling 72.2) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 80% | 103% | 0 | 24% |
| blas2 | 10 | 75% | 97% | 0 | 25% |
| blas3 | 10 | 51% | 81% | 0 | 69% |
| factor | 12 | 2% | 12% | 0 | 35% |
| eigen | 10 | 1% | 8% | 0 | 25% |
| elementwise | 5 | 5% | 58% | 0 | 25% |
| sparse | 6 | 37% | 89% | 0 | 25% |
| direct | 19 | 0% | 11% | 0 | 25% |
| ordering | 5 | n/a | n/a | 0 | 25% |
| direct3d | 12 | 2% | 10% | 0 | 25% |
| krylov | 13 | n/a | n/a | 0 | 25% |
| pc | 7 | n/a | n/a | 0 | 25% |
| smoother | 3 | 20% | 44% | 0 | 25% |
| mg | 1 | 21% | 21% | 0 | 25% |
| sparse_eig | 4 | n/a | n/a | 0 | 25% |
| mixed | 3 | 76% | 112% | 0 | 28% |
| integer | 9 | n/a | n/a | 0 | 83% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 2.399 ms | 6.99 | 55.94 | 78% | ok | 0.8x (21%) |
| blas1 | dot | f32 | n=8388608 | 1.162 ms | 14.43 | 57.73 | 80% | ok | 0.9x (22%) |
| blas1 | axpy | f64 | n=8388608 | 3.038 ms | 5.52 | 66.27 | 92% | ok | 0.9x (22%) |
| blas1 | axpy | f32 | n=8388608 | 1.615 ms | 10.39 | 62.32 | 86% | ok | 0.8x (20%) |
| blas1 | scale | f64 | n=8388608 | 1.799 ms | 4.66 | 74.59 | 103% | ok | 1.0x (24%) |
| blas1 | two_norm | f64 | n=8388608 | 1.094 ms | 15.34 | 61.37 | 85% | ok | 1.1x (28%) |
| blas1 | one_norm | f64 | n=8388608 | 7.191 ms | 1.17 | 9.33 | 13% | ok | 1.0x (25%) |
| blas1 | infinity_norm | f64 | n=8388608 | 19.171 ms | 0.44 | 3.50 | 5% | ok | 1.0x (25%) |
| blas1 | sum | f64 | n=8388608 | 7.188 ms | 1.17 | 9.34 | 13% | ok | 1.0x (25%) |
| blas1 | dot_k3 | f64 | n=8388608 | 44.474 ms | 4.15 | 3.02 | 4% | ok | 1.0x (24%) |
| blas2 | gemv | f64 | n=4096 | 2.355 ms | 14.25 | 57.03 | 79% | ok | 1.3x (32%) |
| blas2 | gemv | f32 | n=4096 | 1.239 ms | 27.09 | 54.21 | 75% | ok | 1.3x (33%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 2.471 ms | 13.58 | 54.34 | 75% | ok | 3.3x (84%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 1.180 ms | 28.44 | 56.90 | 79% | ok | 2.5x (62%) |
| blas2 | symv | f64 | n=4096 | 4.587 ms | 7.32 | 14.65 | 20% | ok | 1.0x (25%) |
| blas2 | trmv | f64 | n=4096 | 1.950 ms | 8.60 | 34.44 | 48% | ok | 0.9x (21%) |
| blas2 | trmv | f32 | n=4096 | 1.079 ms | 15.55 | 31.14 | 43% | ok | 0.9x (22%) |
| blas2 | trsv | f64 | n=4096 | 1.909 ms | 8.79 | 35.19 | 49% | ok | 0.9x (22%) |
| blas2 | trsv | f32 | n=4096 | 1.097 ms | 15.29 | 30.60 | 42% | ok | 0.9x (22%) |
| blas2 | ger | f64 | n=4096 | 3.831 ms | 8.76 | 70.09 | 97% | ok | 0.9x (22%) |
| blas3 | gemm | f64 | 512x512x512 | 1.686 ms | 159.23 | 3.73 | 79% | ok | 3.4x (84%) |
| blas3 | gemm | f32 | 512x512x512 | 0.815 ms | 329.32 | 3.86 | 81% | ok | 3.5x (87%) |
| blas3 | gemmt | f64 | 512x512x512 | 1.321 ms | 101.58 | 4.76 | 50% | ok | 2.8x (69%) |
| blas3 | symm | f64 | 512x512x512 | 1.956 ms | 137.26 | 3.22 | 68% | ok | 3.0x (75%) |
| blas3 | syrk | f64 | 512x512x512 | 1.303 ms | 103.02 | 3.22 | 51% | ok | 2.8x (69%) |
| blas3 | syr2k | f64 | 512x512x512 | 2.539 ms | 105.72 | 2.48 | 52% | ok | 2.8x (70%) |
| blas3 | trmm | f64 | 512x512x512 | 2.186 ms | 61.40 | 2.40 | 30% | ok | 1.8x (46%) |
| blas3 | trsm | f64 | 512x512x512 | 2.152 ms | 62.37 | 2.44 | 31% | ok | 1.9x (46%) |
| blas3 | trsm | f32 | 512x512x512 | 1.047 ms | 128.14 | 2.50 | 32% | ok | 1.9x (48%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 4.627 ms | 1.15 | 9.18 | 13% | ok | 1.0x (24%) |
| factor | lu | f64 | 512x512 | 14.414 ms | 6.21 | 0.29 | 3% | ok | 1.5x (36%) |
| factor | lu | f32 | 512x512 | 11.451 ms | 7.81 | 0.18 | 2% | ok | 1.5x (36%) |
| factor | cholesky | f64 | 512x512 | 11.745 ms | 3.81 | 0.36 | 2% | ok | 1.0x (25%) |
| factor | cholesky | f32 | 512x512 | 10.953 ms | 4.08 | 0.19 | 1% | ok | 1.0x (25%) |
| factor | ldlt | f64 | 512x512 | 11.764 ms | 3.80 | 0.36 | 2% | ok | 1.0x (25%) |
| factor | ldlt_bk | f64 | 512x512 | 4.630 ms | 9.66 | 0.91 | 5% | ok | 1.0x (24%) |
| factor | qr | f64 | 512x512 | 166.752 ms | 1.07 | 0.03 | 1% | ok | 1.4x (35%) |
| factor | lq | f64 | 512x512 | 28.980 ms | 6.18 | 0.14 | 3% | ok | 1.5x (38%) |
| factor | hessenberg | f64 | 512x512 | 226.369 ms | 1.98 | 0.02 | 1% | ok | 1.3x (33%) |
| factor | householder | f64 | 512x512 | 0.492 ms | 2.13 | 8.53 | 12%\* | ok | 2.9x (72%) |
| factor | inv | f64 | 512x512 | 92.421 ms | 2.90 | 0.05 | 1% | ok | 1.1x (27%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 13.770 ms | 6.50 | 0.30 | 3% | ok | 1.4x (35%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 27.703 ms | 0.81 | 0.04 | 0% | ok | 1.0x (25%) |
| eigen | eigen_symmetric | f64 | 256x256 | 97.781 ms | 1.54 | 0.01 | 1% | ok | 1.0x (25%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 505.891 ms | 0.30 | 0.00 | 0% | ok | 1.0x (25%) |
| eigen | eigenvalue | f64 | 256x256 | 47.996 ms | 3.50 | 0.02 | 2% | ok | 1.0x (25%) |
| eigen | schur | f64 | 256x256 | 143.407 ms | 2.92 | 0.01 | 1% | ok | 1.0x (25%) |
| eigen | svd | f64 | 256x256 | 162.915 ms | 2.27 | 0.01 | 1% | ok | 1.0x (25%) |
| eigen | expm | f64 | 256x256 | 15.972 ms | 15.76 | 0.07 | 8% | ok | 1.2x (30%) |
| eigen | sqrtm | f64 | 256x256 | 151.205 ms | 3.33 | 0.01 | 2% | ok | 1.0x (25%) |
| eigen | logm | f64 | 256x256 | 202.453 ms | 2.90 | 0.01 | 1% | ok | 1.0x (26%) |
| eigen | sylvester | f64 | 256x256 | 308.899 ms | 3.26 | 0.01 | 2% | ok | 1.0x (25%) |
| elementwise | exp | f64 | n=8388608 | 47.719 ms | 0.18 | 2.81 | 4% | ok | 1.0x (25%) |
| elementwise | log | f64 | n=8388608 | 35.503 ms | 0.24 | 3.78 | 5% | ok | 1.0x (25%) |
| elementwise | sin | f64 | n=8388608 | 32.361 ms | 0.26 | 4.15 | 6% | ok | 1.0x (25%) |
| elementwise | sqrt | f64 | n=8388608 | 3.229 ms | 2.60 | 41.56 | 58% | ok | 1.0x (25%) |
| elementwise | erf | f64 | n=8388608 | 85.978 ms | 0.10 | 1.56 | 2% | ok | 1.0x (25%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.423 ms | 6.19 | 64.39 | 89% | ok | 1.5x (37%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 1.011 ms | 2.59 | 26.94 | 37% | ok | 1.0x (25%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 2.026 ms | 20.67 | 43.45 | 60% | ok | 2.6x (65%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.903 ms | 0.66 | 2.35 | 3%\* | ok | 1.0x (24%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 530.818 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.352 ms | 1.48 | 12.31 | 17%\* | ok | 0.9x (23%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 15.368 ms | 0.73 | 0.05 | 0% | ok | 1.0x (25%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.770 ms | 0.45 | 0.03 | 0% | ok | 1.0x (25%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 9.255 ms | 1.21 | 0.08 | 1% | ok | 1.0x (25%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 33.593 ms | 0.67 | 0.02 | 0% | ok | 1.0x (25%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 35.554 ms | 0.63 | 0.02 | 0% | ok | 1.0x (25%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 16.899 ms | 1.32 | 0.04 | 1% | ok | 1.0x (25%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 39.602 ms | 0.05 | 0.00 | 0% | ok | 1.0x (25%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 2.968 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.486 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 50.175 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.311 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 17.104 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.356 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.442 ms | 0.90 | 0.06 | 0% | ok | 1.0x (25%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.387 ms | 1.95 | 7.81 | 11%\* | ok | 0.9x (23%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.512 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.263 ms | 2.62 | 0.17 | 1% | ok | 1.0x (24%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.397 ms | 1.91 | 7.62 | 11%\* | ok | 0.9x (23%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.180 ms | 0.00 | 0.00 | n/a | ok | 1.0x (24%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.564 ms | 0.73 | 0.02 | 0% | ok | 1.0x (25%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.772 ms | 0.98 | 3.92 | 5%\* | ok | 1.0x (25%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.423 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.533 ms | 0.73 | 0.02 | 0% | ok | 1.0x (25%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.785 ms | 0.96 | 3.85 | 5%\* | ok | 1.0x (25%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 6.160 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 217.813 ms | 1.42 | 0.00 | 1% | ok | 1.1x (27%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.890 ms | 1.78 | 7.13 | 10%\* | ok | 0.9x (24%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 11.204 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 69.116 ms | 4.46 | 0.01 | 2% | ok | 1.0x (24%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.935 ms | 1.74 | 6.96 | 10%\* | ok | 0.9x (24%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.652 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 503.500 ms | 1.23 | 0.00 | 1% | ok | 1.0x (24%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 8.018 ms | 0.42 | 1.68 | 2%\* | ok | 1.0x (25%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 6.837 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 333.151 ms | 1.85 | 0.00 | 1% | ok | 1.0x (25%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.981 ms | 0.42 | 1.69 | 2%\* | ok | 1.0x (25%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 37.373 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 28.614 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 31.525 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 15.988 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 19.023 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 18.647 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 27.193 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 31.914 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 18.418 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 20.700 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 18.635 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 17.414 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 19.119 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.046 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | ilu_0 | f64 | 128^2 grid | 1.653 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | ilut | f64 | 128^2 grid | 11.687 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | ic_0 | f64 | 128^2 grid | 1.383 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | ildl | f64 | 128^2 grid | 1.311 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | ssor | f64 | 128^2 grid | 0.030 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.558 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.914 ms | 2.86 | 32.08 | 44% | ok | 1.0x (24%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.020 ms | 1.30 | 14.52 | 20% | ok | 1.0x (25%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.316 ms | 1.13 | 12.66 | 18% | ok | 1.0x (25%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 19.235 ms | 2.00 | 15.11 | 21% | ok | 1.0x (25%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 56.136 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 58.896 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 51.126 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 5.910 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| mixed | dot | f32>f64 | n=8388608 | 1.220 ms | 13.76 | 55.02 | 76% | ok | 1.0x (26%) |
| mixed | gemm | f32>f64 | 512x512x512 | 2.264 ms | 118.55 | 1.85 | 59% | ok | 3.9x (98%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.220 ms | 76.26 | 81.03 | 112% | ok | 1.1x (28%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.802 ms | 9.31 | 37.25 | n/a | ok | 1.0x (25%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.899 ms | 18.67 | 37.33 | n/a | ok | 1.0x (25%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.449 ms | 37.35 | 37.35 | n/a | ok | 1.0x (25%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.755 ms | 22.22 | 22.22 | n/a | ok | 1.0x (25%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 1.140 ms | 235.53 | 2.76 | n/a | ok | 3.4x (85%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 1.108 ms | 242.29 | 1.89 | n/a | ok | 3.4x (85%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 1.194 ms | 224.88 | 1.32 | n/a | ok | 3.4x (86%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 0.324 ms | 828.50 | 4.85 | n/a | ok | 3.3x (83%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 0.839 ms | 320.12 | 1.88 | n/a | ok | 3.5x (88%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

## mac-mini-m2 -- native-fast, 8 threads, class medium

| | |
|---|---|
| CPU | Apple M2 (aarch64, 8 logical cores) |
| OS | macOS 26.4.1 |
| compiler | Apple Clang 21.0.0 |
| build | ` -O3 -DNDEBUG`, SIMD NEON |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 273.3 GFLOP/s, f32 546.5 GFLOP/s |
| ... hardware, NEON | f64 269.4, f32 546.5 GFLOP/s |
| ... this build, NEON | f64 273.3, f32 542.7 GFLOP/s |
| bandwidth | read 62.3, update 76.4, triad 60.8 GB/s (ceiling 76.4) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 87% | 119% | 0 | 13% |
| blas2 | 10 | 51% | 106% | 0 | 12% |
| blas3 | 10 | 17% | 45% | 0 | 16% |
| factor | 12 | 1% | 7% | 0 | 15% |
| eigen | 10 | 1% | 5% | 0 | 13% |
| elementwise | 5 | 5% | 58% | 0 | 13% |
| sparse | 6 | 34% | 110% | 0 | 13% |
| direct | 19 | 0% | 9% | 0 | 12% |
| ordering | 5 | n/a | n/a | 0 | 13% |
| direct3d | 12 | 2% | 9% | 0 | 12% |
| krylov | 13 | n/a | n/a | 0 | 12% |
| pc | 7 | n/a | n/a | 0 | 12% |
| smoother | 3 | 19% | 42% | 0 | 12% |
| mg | 1 | 18% | 18% | 0 | 11% |
| sparse_eig | 4 | n/a | n/a | 0 | 13% |
| mixed | 3 | 72% | 107% | 0 | 14% |
| integer | 9 | n/a | n/a | 0 | 28% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 2.017 ms | 8.32 | 66.53 | 87% | ok | 1.0x (13%) |
| blas1 | dot | f32 | n=8388608 | 1.005 ms | 16.70 | 66.81 | 87% | ok | 1.0x (13%) |
| blas1 | axpy | f64 | n=8388608 | 2.605 ms | 6.44 | 77.29 | 101% | ok | 1.0x (13%) |
| blas1 | axpy | f32 | n=8388608 | 1.179 ms | 14.23 | 85.40 | 112% | ok | 1.1x (13%) |
| blas1 | scale | f64 | n=8388608 | 1.477 ms | 5.68 | 90.84 | 119% | ok | 1.2x (15%) |
| blas1 | two_norm | f64 | n=8388608 | 0.941 ms | 17.83 | 71.34 | 93% | ok | 1.3x (16%) |
| blas1 | one_norm | f64 | n=8388608 | 7.191 ms | 1.17 | 9.33 | 12% | ok | 1.0x (12%) |
| blas1 | infinity_norm | f64 | n=8388608 | 19.186 ms | 0.44 | 3.50 | 5% | ok | 1.0x (12%) |
| blas1 | sum | f64 | n=8388608 | 7.191 ms | 1.17 | 9.33 | 12% | ok | 1.0x (12%) |
| blas1 | dot_k3 | f64 | n=8388608 | 43.302 ms | 4.26 | 3.10 | 4% | ok | 1.0x (12%) |
| blas2 | gemv | f64 | n=4096 | 2.074 ms | 16.18 | 64.76 | 85% | ok | 1.5x (18%) |
| blas2 | gemv | f32 | n=4096 | 1.007 ms | 33.31 | 66.64 | 87% | ok | 1.6x (20%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 3.427 ms | 9.79 | 39.18 | 51% | ok | 2.4x (30%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 1.867 ms | 17.97 | 35.96 | 47% | ok | 1.6x (20%) |
| blas2 | symv | f64 | n=4096 | 4.507 ms | 7.45 | 14.91 | 20% | ok | 1.0x (12%) |
| blas2 | trmv | f64 | n=4096 | 1.681 ms | 9.98 | 39.97 | 52% | ok | 1.0x (12%) |
| blas2 | trmv | f32 | n=4096 | 0.982 ms | 17.09 | 34.22 | 45% | ok | 1.0x (12%) |
| blas2 | trsv | f64 | n=4096 | 1.730 ms | 9.70 | 38.83 | 51% | ok | 1.0x (12%) |
| blas2 | trsv | f32 | n=4096 | 0.975 ms | 17.21 | 34.46 | 45% | ok | 1.0x (12%) |
| blas2 | ger | f64 | n=4096 | 3.309 ms | 10.14 | 81.13 | 106% | ok | 1.0x (12%) |
| blas3 | gemm | f64 | 512x512x512 | 2.184 ms | 122.92 | 2.88 | 45% | ok | 2.6x (33%) |
| blas3 | gemm | f32 | 512x512x512 | 1.136 ms | 236.20 | 2.77 | 43% | ok | 2.5x (31%) |
| blas3 | gemmt | f64 | 512x512x512 | 2.889 ms | 46.45 | 2.18 | 17% | ok | 1.3x (16%) |
| blas3 | symm | f64 | 512x512x512 | 2.462 ms | 109.04 | 2.56 | 40% | ok | 2.4x (30%) |
| blas3 | syrk | f64 | 512x512x512 | 2.904 ms | 46.22 | 1.44 | 17% | ok | 1.2x (16%) |
| blas3 | syr2k | f64 | 512x512x512 | 5.589 ms | 48.03 | 1.13 | 18% | ok | 1.3x (16%) |
| blas3 | trmm | f64 | 512x512x512 | 4.330 ms | 31.00 | 1.21 | 11% | ok | 0.9x (12%) |
| blas3 | trsm | f64 | 512x512x512 | 4.097 ms | 32.76 | 1.28 | 12% | ok | 1.0x (12%) |
| blas3 | trsm | f32 | 512x512x512 | 2.268 ms | 59.19 | 1.16 | 11% | ok | 0.9x (11%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 4.395 ms | 1.21 | 9.66 | 13% | ok | 1.0x (13%) |
| factor | lu | f64 | 512x512 | 16.025 ms | 5.58 | 0.26 | 2% | ok | 1.3x (16%) |
| factor | lu | f32 | 512x512 | 13.309 ms | 6.72 | 0.16 | 1% | ok | 1.3x (16%) |
| factor | cholesky | f64 | 512x512 | 11.751 ms | 3.81 | 0.36 | 1% | ok | 1.0x (13%) |
| factor | cholesky | f32 | 512x512 | 10.959 ms | 4.08 | 0.19 | 1% | ok | 1.0x (12%) |
| factor | ldlt | f64 | 512x512 | 11.777 ms | 3.80 | 0.36 | 1% | ok | 1.0x (12%) |
| factor | ldlt_bk | f64 | 512x512 | 4.503 ms | 9.94 | 0.93 | 4% | ok | 1.0x (13%) |
| factor | qr | f64 | 512x512 | 177.241 ms | 1.01 | 0.02 | 0% | ok | 1.3x (16%) |
| factor | lq | f64 | 512x512 | 31.296 ms | 5.72 | 0.13 | 2% | ok | 1.4x (18%) |
| factor | hessenberg | f64 | 512x512 | 243.502 ms | 1.84 | 0.02 | 1% | ok | 1.2x (15%) |
| factor | householder | f64 | 512x512 | 0.811 ms | 1.30 | 5.17 | 7%\* | ok | 1.7x (22%) |
| factor | inv | f64 | 512x512 | 94.438 ms | 2.84 | 0.04 | 1% | ok | 1.0x (13%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 15.371 ms | 5.82 | 0.27 | 2% | ok | 1.2x (15%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 27.694 ms | 0.81 | 0.04 | 0% | ok | 1.0x (13%) |
| eigen | eigen_symmetric | f64 | 256x256 | 98.473 ms | 1.53 | 0.01 | 1% | ok | 1.0x (12%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 502.741 ms | 0.30 | 0.00 | 0% | ok | 1.0x (13%) |
| eigen | eigenvalue | f64 | 256x256 | 47.779 ms | 3.51 | 0.02 | 1% | ok | 1.0x (12%) |
| eigen | schur | f64 | 256x256 | 142.200 ms | 2.95 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | svd | f64 | 256x256 | 163.036 ms | 2.26 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | expm | f64 | 256x256 | 17.889 ms | 14.07 | 0.06 | 5% | ok | 1.1x (13%) |
| eigen | sqrtm | f64 | 256x256 | 150.346 ms | 3.35 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | logm | f64 | 256x256 | 206.724 ms | 2.84 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | sylvester | f64 | 256x256 | 310.830 ms | 3.24 | 0.01 | 1% | ok | 1.0x (13%) |
| elementwise | exp | f64 | n=8388608 | 47.061 ms | 0.18 | 2.85 | 4% | ok | 1.0x (13%) |
| elementwise | log | f64 | n=8388608 | 35.593 ms | 0.24 | 3.77 | 5% | ok | 1.0x (13%) |
| elementwise | sin | f64 | n=8388608 | 31.657 ms | 0.26 | 4.24 | 6% | ok | 1.0x (13%) |
| elementwise | sqrt | f64 | n=8388608 | 3.044 ms | 2.76 | 44.09 | 58% | ok | 1.1x (13%) |
| elementwise | erf | f64 | n=8388608 | 85.584 ms | 0.10 | 1.57 | 2% | ok | 1.0x (13%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.325 ms | 8.06 | 83.81 | 110% | ok | 1.9x (24%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 1.035 ms | 2.53 | 26.32 | 34% | ok | 1.0x (12%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 1.784 ms | 23.47 | 49.35 | 65% | ok | 3.0x (37%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.703 ms | 0.69 | 2.45 | 3%\* | ok | 1.0x (13%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 525.917 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.468 ms | 1.37 | 11.34 | 15%\* | ok | 0.8x (11%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 15.481 ms | 0.72 | 0.05 | 0% | ok | 1.0x (12%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.859 ms | 0.45 | 0.03 | 0% | ok | 1.0x (12%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 9.318 ms | 1.20 | 0.08 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 33.401 ms | 0.67 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 35.194 ms | 0.64 | 0.02 | 0% | ok | 1.0x (13%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 17.077 ms | 1.31 | 0.04 | 0% | ok | 1.0x (12%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 39.729 ms | 0.05 | 0.00 | 0% | ok | 1.0x (13%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 2.969 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.490 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 50.227 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.313 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 17.150 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.362 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.480 ms | 0.90 | 0.06 | 0% | ok | 1.0x (12%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.429 ms | 1.76 | 7.05 | 9%\* | ok | 0.8x (10%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.520 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.269 ms | 2.62 | 0.17 | 1% | ok | 1.0x (12%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.433 ms | 1.75 | 6.98 | 9%\* | ok | 0.8x (10%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.128 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.456 ms | 0.73 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.758 ms | 1.00 | 3.99 | 5%\* | ok | 1.0x (13%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.432 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.453 ms | 0.73 | 0.02 | 0% | ok | 1.0x (13%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.764 ms | 0.99 | 3.96 | 5%\* | ok | 1.0x (13%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 6.175 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 217.075 ms | 1.42 | 0.00 | 1% | ok | 1.1x (14%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.971 ms | 1.71 | 6.84 | 9%\* | ok | 0.9x (11%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 11.232 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 67.174 ms | 4.59 | 0.01 | 2% | ok | 1.0x (13%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 2.015 ms | 1.67 | 6.69 | 9%\* | ok | 0.9x (11%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.652 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 491.830 ms | 1.25 | 0.00 | 0% | ok | 1.0x (12%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 8.133 ms | 0.41 | 1.66 | 2%\* | ok | 1.0x (12%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 6.825 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 333.629 ms | 1.85 | 0.00 | 1% | ok | 1.0x (12%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 8.103 ms | 0.42 | 1.66 | 2%\* | ok | 1.0x (12%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 37.405 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 28.625 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 31.617 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 15.998 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 19.014 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 18.648 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 27.740 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 31.857 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 18.355 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 20.701 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 18.642 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 17.422 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 19.137 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.046 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ilu_0 | f64 | 128^2 grid | 1.661 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ilut | f64 | 128^2 grid | 11.657 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ic_0 | f64 | 128^2 grid | 1.385 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ildl | f64 | 128^2 grid | 1.303 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ssor | f64 | 128^2 grid | 0.031 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.560 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.920 ms | 2.85 | 31.89 | 42% | ok | 1.0x (12%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.027 ms | 1.29 | 14.47 | 19% | ok | 1.0x (12%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.343 ms | 1.12 | 12.51 | 16% | ok | 1.0x (12%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 21.658 ms | 1.78 | 13.42 | 18% | ok | 0.9x (11%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 55.582 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 58.601 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 51.021 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 5.912 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| mixed | dot | f32>f64 | n=8388608 | 1.221 ms | 13.74 | 54.95 | 72% | ok | 1.0x (13%) |
| mixed | gemm | f32>f64 | 512x512x512 | 3.047 ms | 88.09 | 1.38 | 32% | ok | 2.9x (37%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.219 ms | 76.71 | 81.50 | 107% | ok | 1.1x (14%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.801 ms | 9.32 | 37.26 | n/a | ok | 1.0x (13%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.899 ms | 18.67 | 37.34 | n/a | ok | 1.0x (13%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.449 ms | 37.35 | 37.35 | n/a | ok | 1.0x (13%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.755 ms | 22.23 | 22.23 | n/a | ok | 1.0x (13%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 1.498 ms | 179.19 | 2.10 | n/a | ok | 2.6x (32%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 1.475 ms | 182.02 | 1.42 | n/a | ok | 2.6x (32%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 1.635 ms | 164.21 | 0.96 | n/a | ok | 2.5x (31%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 0.474 ms | 566.07 | 3.32 | n/a | ok | 2.3x (28%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 1.157 ms | 232.04 | 1.36 | n/a | ok | 2.6x (32%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

## mac-mini-m2 -- blas, 1 thread, class medium

| | |
|---|---|
| CPU | Apple M2 (aarch64, 8 logical cores) |
| OS | macOS 26.4.1 |
| compiler | Apple Clang 21.0.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 55.3 GFLOP/s, f32 110.0 GFLOP/s |
| ... hardware, NEON | f64 55.3, f32 110.0 GFLOP/s |
| ... this build, scalar | f64 27.6, f32 27.6 GFLOP/s |
| bandwidth | read 36.9, update 76.9, triad 73.3 GB/s (ceiling 76.9) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 36% | 118% | 0 |
| blas2 | 10 | 48% | 107% | 0 |
| blas3 | 10 | 586% | 1247% | 0 |
| factor | 12 | 40% | 397% | 0 |
| eigen | 10 | 32% | 96% | 0 |
| elementwise | 5 | 5% | 57% | 0 |
| sparse | 6 | 22% | 58% | 0 |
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
| blas1 | dot | f64 | n=8388608 | 2.426 ms | 6.91 | 55.31 | 72% | ok |
| blas1 | dot | f32 | n=8388608 | 2.399 ms | 6.99 | 27.98 | 36% | ok |
| blas1 | axpy | f64 | n=8388608 | 2.621 ms | 6.40 | 76.82 | 100% | ok |
| blas1 | axpy | f32 | n=8388608 | 1.227 ms | 13.67 | 82.05 | 107% | ok |
| blas1 | scale | f64 | n=8388608 | 1.474 ms | 5.69 | 91.06 | 118% | ok |
| blas1 | two_norm | f64 | n=8388608 | 2.400 ms | 6.99 | 27.97 | 36% | ok |
| blas1 | one_norm | f64 | n=8388608 | 7.191 ms | 1.17 | 9.33 | 12% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 20.369 ms | 0.41 | 3.29 | 4% | ok |
| blas1 | sum | f64 | n=8388608 | 7.191 ms | 1.17 | 9.33 | 12% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 43.617 ms | 4.23 | 3.08 | 8% | ok |
| blas2 | gemv | f64 | n=4096 | 2.235 ms | 15.02 | 60.09 | 78% | ok |
| blas2 | gemv | f32 | n=4096 | 1.172 ms | 28.63 | 57.28 | 74% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 5.847 ms | 5.74 | 22.96 | 30% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 2.778 ms | 12.08 | 24.17 | 31% | ok |
| blas2 | symv | f64 | n=4096 | 4.721 ms | 7.11 | 14.23 | 18% | ok |
| blas2 | trmv | f64 | n=4096 | 1.807 ms | 9.29 | 37.18 | 48% | ok |
| blas2 | trmv | f32 | n=4096 | 0.975 ms | 17.21 | 34.45 | 45% | ok |
| blas2 | trsv | f64 | n=4096 | 1.679 ms | 9.99 | 40.00 | 52% | ok |
| blas2 | trsv | f32 | n=4096 | 1.001 ms | 16.77 | 33.57 | 44% | ok |
| blas2 | ger | f64 | n=4096 | 3.269 ms | 10.26 | 82.14 | 107% | ok |
| blas3 | gemm | f64 | 512x512x512 | 0.756 ms | 355.01 | 8.32 | 642% | ok |
| blas3 | gemm | f32 | 512x512x512 | 0.196 ms | 1371.61 | 16.07 | 1247% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 0.675 ms | 198.88 | 9.32 | 360% | ok |
| blas3 | symm | f64 | 512x512x512 | 0.786 ms | 341.67 | 8.01 | 618% | ok |
| blas3 | syrk | f64 | 512x512x512 | 0.824 ms | 162.80 | 5.09 | 294% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 1.298 ms | 206.83 | 4.85 | 374% | ok |
| blas3 | trmm | f64 | 512x512x512 | 0.414 ms | 324.26 | 12.67 | 586% | ok |
| blas3 | trsm | f64 | 512x512x512 | 0.729 ms | 184.21 | 7.20 | 333% | ok |
| blas3 | trsm | f32 | 512x512x512 | 0.205 ms | 653.66 | 12.77 | 594% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 4.413 ms | 1.20 | 9.62 | 13% | ok |
| factor | lu | f64 | 512x512 | 1.117 ms | 80.12 | 3.76 | 145% | ok |
| factor | lu | f32 | 512x512 | 0.691 ms | 129.53 | 3.04 | 118% | ok |
| factor | cholesky | f64 | 512x512 | 0.262 ms | 170.98 | 16.03 | 309% | ok |
| factor | cholesky | f32 | 512x512 | 0.103 ms | 436.30 | 20.45 | 397% | ok |
| factor | ldlt | f64 | 512x512 | 11.778 ms | 3.80 | 0.36 | 7% | ok |
| factor | ldlt_bk | f64 | 512x512 | 4.513 ms | 9.91 | 0.93 | 18% | ok |
| factor | qr | f64 | 512x512 | 2.785 ms | 64.26 | 1.51 | 116% | ok |
| factor | lq | f64 | 512x512 | 44.067 ms | 4.06 | 0.10 | 7% | ok |
| factor | hessenberg | f64 | 512x512 | 298.009 ms | 1.50 | 0.01 | 3% | ok |
| factor | householder | f64 | 512x512 | 1.412 ms | 0.74 | 2.97 | 4%\* | ok |
| factor | inv | f64 | 512x512 | 79.082 ms | 3.39 | 0.05 | 6% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 3.997 ms | 22.38 | 1.05 | 40% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 2.838 ms | 7.88 | 0.37 | 14% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 97.985 ms | 1.54 | 0.01 | 3% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 505.801 ms | 0.30 | 0.00 | 1% | ok |
| eigen | eigenvalue | f64 | 256x256 | 17.413 ms | 9.64 | 0.06 | 17% | ok |
| eigen | schur | f64 | 256x256 | 22.091 ms | 18.99 | 0.05 | 34% | ok |
| eigen | svd | f64 | 256x256 | 6.954 ms | 53.08 | 0.15 | 96% | ok |
| eigen | expm | f64 | 256x256 | 12.705 ms | 19.81 | 0.08 | 36% | ok |
| eigen | sqrtm | f64 | 256x256 | 23.455 ms | 21.46 | 0.04 | 39% | ok |
| eigen | logm | f64 | 256x256 | 73.156 ms | 8.03 | 0.01 | 15% | ok |
| eigen | sylvester | f64 | 256x256 | 56.581 ms | 17.79 | 0.03 | 32% | ok |
| elementwise | exp | f64 | n=8388608 | 47.083 ms | 0.18 | 2.85 | 4% | ok |
| elementwise | log | f64 | n=8388608 | 35.707 ms | 0.23 | 3.76 | 5% | ok |
| elementwise | sin | f64 | n=8388608 | 31.636 ms | 0.27 | 4.24 | 6% | ok |
| elementwise | sqrt | f64 | n=8388608 | 3.040 ms | 2.76 | 44.15 | 57% | ok |
| elementwise | erf | f64 | n=8388608 | 86.633 ms | 0.10 | 1.55 | 2% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.615 ms | 4.25 | 44.26 | 58% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.989 ms | 2.65 | 27.54 | 36% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 5.294 ms | 7.91 | 16.63 | 22% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.749 ms | 0.69 | 2.42 | 3%\* | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 525.634 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.230 ms | 1.63 | 13.53 | 18%\* | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 15.400 ms | 0.73 | 0.05 | 1% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.799 ms | 0.45 | 0.03 | 1% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 9.133 ms | 1.22 | 0.08 | 2% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 33.364 ms | 0.67 | 0.02 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 35.338 ms | 0.63 | 0.02 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 16.868 ms | 1.33 | 0.04 | 2% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 40.764 ms | 0.05 | 0.00 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 2.991 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.562 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 50.621 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.316 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 17.378 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.389 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.584 ms | 0.89 | 0.06 | 2% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.355 ms | 2.13 | 8.53 | 11%\* | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.547 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.140 ms | 2.70 | 0.18 | 5% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.362 ms | 2.09 | 8.36 | 11%\* | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.125 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.422 ms | 0.74 | 0.02 | 1% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.762 ms | 0.99 | 3.97 | 5%\* | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.425 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.484 ms | 0.73 | 0.02 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.763 ms | 0.99 | 3.96 | 5%\* | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 6.206 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 216.286 ms | 1.43 | 0.00 | 3% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.789 ms | 1.88 | 7.53 | 10%\* | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 11.239 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 66.885 ms | 4.61 | 0.01 | 8% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.835 ms | 1.84 | 7.34 | 10%\* | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.666 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 491.726 ms | 1.26 | 0.00 | 2% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.951 ms | 0.42 | 1.70 | 2%\* | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 6.837 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 333.719 ms | 1.85 | 0.00 | 3% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.946 ms | 0.42 | 1.70 | 2%\* | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 38.170 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 29.916 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 31.941 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 16.395 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 19.494 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 18.898 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 29.144 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 32.363 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 18.646 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 21.669 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 19.524 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 18.356 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 20.467 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.046 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 1.640 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 11.690 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 1.380 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 1.400 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.030 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.011 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.890 ms | 2.94 | 32.94 | 43% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.020 ms | 1.30 | 14.52 | 19% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.316 ms | 1.13 | 12.66 | 16% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 18.924 ms | 2.03 | 15.36 | 20% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 56.073 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 59.142 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 51.205 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 6.078 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 2.401 ms | 6.99 | 27.95 | 36% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 18.788 ms | 14.29 | 0.22 | 26% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.509 ms | 32.96 | 35.02 | 60% | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.020 ms | 16.44 | 65.77 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 2.571 ms | 6.53 | 13.05 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.988 ms | 16.98 | 16.98 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.986 ms | 17.01 | 17.01 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 9.490 ms | 28.29 | 0.33 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 13.257 ms | 20.25 | 0.16 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 13.808 ms | 19.44 | 0.11 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 13.812 ms | 19.44 | 0.11 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 13.397 ms | 20.04 | 0.12 | n/a | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

Skipped in this build:

- CHOLMOD not found when this build was configured: `direct/ref_cholmod/f64`, `direct/ref_cholmod.analyze/f64`, `direct/ref_cholmod.factor/f64`, `direct/ref_cholmod.solve/f64`, `direct3d/ref_cholmod.analyze/f64`, `direct3d/ref_cholmod.factor/f64`, `direct3d/ref_cholmod.solve/f64`
- libmkl_rt not found: `direct/ref_pardiso_spd/f64`, `direct/ref_pardiso_spd.analyze/f64`, `direct/ref_pardiso_spd.factor/f64`, `direct/ref_pardiso_spd.solve/f64`, `direct/ref_pardiso_lu/f64`, `direct/ref_pardiso_lu.analyze/f64`, `direct/ref_pardiso_lu.factor/f64`, `direct/ref_pardiso_lu.solve/f64`, `direct3d/ref_pardiso_spd.analyze/f64`, `direct3d/ref_pardiso_spd.factor/f64`, `direct3d/ref_pardiso_spd.solve/f64`, `direct3d/ref_pardiso_lu.analyze/f64`, `direct3d/ref_pardiso_lu.factor/f64`, `direct3d/ref_pardiso_lu.solve/f64`

## mac-mini-m2 -- blas, 4 threads, class medium

| | |
|---|---|
| CPU | Apple M2 (aarch64, 8 logical cores) |
| OS | macOS 26.4.1 |
| compiler | Apple Clang 21.0.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 200.7 GFLOP/s, f32 401.5 GFLOP/s |
| ... hardware, NEON | f64 200.7, f32 401.5 GFLOP/s |
| ... this build, scalar | f64 100.8, f32 100.6 GFLOP/s |
| bandwidth | read 63.5, update 76.7, triad 70.5 GB/s (ceiling 76.7) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 87% | 128% | 0 | 27% |
| blas2 | 10 | 49% | 107% | 0 | 25% |
| blas3 | 10 | 161% | 342% | 0 | 25% |
| factor | 12 | 11% | 109% | 0 | 25% |
| eigen | 10 | 9% | 26% | 0 | 25% |
| elementwise | 5 | 5% | 58% | 0 | 25% |
| sparse | 6 | 36% | 99% | 0 | 25% |
| direct | 19 | 0% | 10% | 0 | 25% |
| ordering | 5 | n/a | n/a | 0 | 25% |
| direct3d | 12 | 2% | 9% | 0 | 25% |
| krylov | 13 | n/a | n/a | 0 | 25% |
| pc | 7 | n/a | n/a | 0 | 25% |
| smoother | 3 | 19% | 43% | 0 | 25% |
| mg | 1 | 20% | 20% | 0 | 25% |
| sparse_eig | 4 | n/a | n/a | 0 | 25% |
| mixed | 3 | 36% | 46% | 0 | 25% |
| integer | 9 | n/a | n/a | 0 | 63% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 2.057 ms | 8.16 | 65.26 | 85% | ok | 1.2x (29%) |
| blas1 | dot | f32 | n=8388608 | 1.002 ms | 16.74 | 66.95 | 87% | ok | 2.4x (60%) |
| blas1 | axpy | f64 | n=8388608 | 2.584 ms | 6.49 | 77.91 | 102% | ok | 1.0x (25%) |
| blas1 | axpy | f32 | n=8388608 | 1.165 ms | 14.40 | 86.42 | 113% | ok | 1.1x (26%) |
| blas1 | scale | f64 | n=8388608 | 1.368 ms | 6.13 | 98.10 | 128% | ok | 1.1x (27%) |
| blas1 | two_norm | f64 | n=8388608 | 1.003 ms | 16.72 | 66.89 | 87% | ok | 2.4x (60%) |
| blas1 | one_norm | f64 | n=8388608 | 7.191 ms | 1.17 | 9.33 | 12% | ok | 1.0x (25%) |
| blas1 | infinity_norm | f64 | n=8388608 | 19.174 ms | 0.44 | 3.50 | 5% | ok | 1.1x (27%) |
| blas1 | sum | f64 | n=8388608 | 7.191 ms | 1.17 | 9.33 | 12% | ok | 1.0x (25%) |
| blas1 | dot_k3 | f64 | n=8388608 | 43.151 ms | 4.28 | 3.11 | 4% | ok | 1.0x (25%) |
| blas2 | gemv | f64 | n=4096 | 2.222 ms | 15.10 | 60.43 | 79% | ok | 1.0x (25%) |
| blas2 | gemv | f32 | n=4096 | 1.173 ms | 28.61 | 57.24 | 75% | ok | 1.0x (25%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 5.814 ms | 5.77 | 23.10 | 30% | ok | 1.0x (25%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 2.793 ms | 12.02 | 24.04 | 31% | ok | 1.0x (25%) |
| blas2 | symv | f64 | n=4096 | 4.706 ms | 7.13 | 14.27 | 19% | ok | 1.0x (25%) |
| blas2 | trmv | f64 | n=4096 | 1.799 ms | 9.33 | 37.35 | 49% | ok | 1.0x (25%) |
| blas2 | trmv | f32 | n=4096 | 0.977 ms | 17.17 | 34.37 | 45% | ok | 1.0x (25%) |
| blas2 | trsv | f64 | n=4096 | 1.681 ms | 9.98 | 39.95 | 52% | ok | 1.0x (25%) |
| blas2 | trsv | f32 | n=4096 | 0.957 ms | 17.53 | 35.10 | 46% | ok | 1.0x (26%) |
| blas2 | ger | f64 | n=4096 | 3.262 ms | 10.29 | 82.31 | 107% | ok | 1.0x (25%) |
| blas3 | gemm | f64 | 512x512x512 | 0.756 ms | 355.05 | 8.32 | 177% | ok | 1.0x (25%) |
| blas3 | gemm | f32 | 512x512x512 | 0.196 ms | 1371.90 | 16.08 | 342% | ok | 1.0x (25%) |
| blas3 | gemmt | f64 | 512x512x512 | 0.675 ms | 198.76 | 9.32 | 99% | ok | 1.0x (25%) |
| blas3 | symm | f64 | 512x512x512 | 0.785 ms | 341.76 | 8.01 | 170% | ok | 1.0x (25%) |
| blas3 | syrk | f64 | 512x512x512 | 0.825 ms | 162.65 | 5.08 | 81% | ok | 1.0x (25%) |
| blas3 | syr2k | f64 | 512x512x512 | 1.299 ms | 206.71 | 4.84 | 103% | ok | 1.0x (25%) |
| blas3 | trmm | f64 | 512x512x512 | 0.415 ms | 323.77 | 12.65 | 161% | ok | 1.0x (25%) |
| blas3 | trsm | f64 | 512x512x512 | 0.729 ms | 184.10 | 7.19 | 92% | ok | 1.0x (25%) |
| blas3 | trsm | f32 | 512x512x512 | 0.205 ms | 653.66 | 12.77 | 163% | ok | 1.0x (25%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 4.409 ms | 1.20 | 9.63 | 13% | ok | 1.0x (25%) |
| factor | lu | f64 | 512x512 | 1.118 ms | 80.02 | 3.75 | 40% | ok | 1.0x (25%) |
| factor | lu | f32 | 512x512 | 0.690 ms | 129.59 | 3.04 | 32% | ok | 1.0x (25%) |
| factor | cholesky | f64 | 512x512 | 0.262 ms | 171.06 | 16.04 | 85% | ok | 1.0x (25%) |
| factor | cholesky | f32 | 512x512 | 0.102 ms | 436.48 | 20.46 | 109% | ok | 1.0x (25%) |
| factor | ldlt | f64 | 512x512 | 11.773 ms | 3.80 | 0.36 | 2% | ok | 1.0x (25%) |
| factor | ldlt_bk | f64 | 512x512 | 4.510 ms | 9.92 | 0.93 | 5% | ok | 1.0x (25%) |
| factor | qr | f64 | 512x512 | 2.782 ms | 64.32 | 1.51 | 32% | ok | 1.0x (25%) |
| factor | lq | f64 | 512x512 | 28.768 ms | 6.22 | 0.15 | 3% | ok | 1.5x (38%) |
| factor | hessenberg | f64 | 512x512 | 224.521 ms | 1.99 | 0.02 | 1% | ok | 1.3x (33%) |
| factor | householder | f64 | 512x512 | 0.488 ms | 2.15 | 8.59 | 11%\* | ok | 2.9x (72%) |
| factor | inv | f64 | 512x512 | 79.203 ms | 3.39 | 0.05 | 2% | ok | 1.0x (25%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 3.998 ms | 22.38 | 1.05 | 11% | ok | 1.0x (25%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 2.839 ms | 7.88 | 0.37 | 4% | ok | 1.0x (25%) |
| eigen | eigen_symmetric | f64 | 256x256 | 98.654 ms | 1.53 | 0.01 | 1% | ok | 1.0x (25%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 506.171 ms | 0.30 | 0.00 | 0% | ok | 1.0x (25%) |
| eigen | eigenvalue | f64 | 256x256 | 17.374 ms | 9.66 | 0.06 | 5% | ok | 1.0x (25%) |
| eigen | schur | f64 | 256x256 | 22.095 ms | 18.98 | 0.05 | 9% | ok | 1.0x (25%) |
| eigen | svd | f64 | 256x256 | 6.984 ms | 52.85 | 0.15 | 26% | ok | 1.0x (25%) |
| eigen | expm | f64 | 256x256 | 12.700 ms | 19.82 | 0.08 | 10% | ok | 1.0x (25%) |
| eigen | sqrtm | f64 | 256x256 | 23.445 ms | 21.47 | 0.04 | 11% | ok | 1.0x (25%) |
| eigen | logm | f64 | 256x256 | 73.190 ms | 8.02 | 0.01 | 4% | ok | 1.0x (25%) |
| eigen | sylvester | f64 | 256x256 | 56.684 ms | 17.76 | 0.03 | 9% | ok | 1.0x (25%) |
| elementwise | exp | f64 | n=8388608 | 47.059 ms | 0.18 | 2.85 | 4% | ok | 1.0x (25%) |
| elementwise | log | f64 | n=8388608 | 35.571 ms | 0.24 | 3.77 | 5% | ok | 1.0x (25%) |
| elementwise | sin | f64 | n=8388608 | 31.660 ms | 0.26 | 4.24 | 6% | ok | 1.0x (25%) |
| elementwise | sqrt | f64 | n=8388608 | 3.041 ms | 2.76 | 44.13 | 58% | ok | 1.0x (25%) |
| elementwise | erf | f64 | n=8388608 | 85.887 ms | 0.10 | 1.56 | 2% | ok | 1.0x (25%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.360 ms | 7.28 | 75.71 | 99% | ok | 1.7x (43%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.995 ms | 2.63 | 27.36 | 36% | ok | 1.0x (25%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 1.731 ms | 24.19 | 50.86 | 66% | ok | 3.1x (76%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.706 ms | 0.69 | 2.44 | 3%\* | ok | 1.0x (25%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 524.163 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.327 ms | 1.51 | 12.54 | 16%\* | ok | 0.9x (23%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 15.518 ms | 0.72 | 0.05 | 0% | ok | 1.0x (25%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.949 ms | 0.45 | 0.03 | 0% | ok | 1.0x (25%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 9.250 ms | 1.21 | 0.08 | 1% | ok | 1.0x (25%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 33.377 ms | 0.67 | 0.02 | 0% | ok | 1.0x (25%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 35.280 ms | 0.63 | 0.02 | 0% | ok | 1.0x (25%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 16.934 ms | 1.32 | 0.04 | 1% | ok | 1.0x (25%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 39.879 ms | 0.05 | 0.00 | 0% | ok | 1.0x (26%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 2.987 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.552 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 50.446 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.314 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 17.373 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.378 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.585 ms | 0.89 | 0.06 | 0% | ok | 1.0x (25%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.387 ms | 1.96 | 7.82 | 10%\* | ok | 0.9x (23%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.522 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.127 ms | 2.71 | 0.18 | 1% | ok | 1.0x (25%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.396 ms | 1.91 | 7.64 | 10%\* | ok | 0.9x (23%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.127 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.407 ms | 0.74 | 0.02 | 0% | ok | 1.0x (25%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.769 ms | 0.98 | 3.93 | 5%\* | ok | 1.0x (25%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.431 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.491 ms | 0.73 | 0.02 | 0% | ok | 1.0x (25%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.770 ms | 0.98 | 3.93 | 5%\* | ok | 1.0x (25%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 6.204 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 216.924 ms | 1.42 | 0.00 | 1% | ok | 1.0x (25%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.889 ms | 1.78 | 7.13 | 9%\* | ok | 0.9x (24%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 11.232 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 67.108 ms | 4.60 | 0.01 | 2% | ok | 1.0x (25%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.936 ms | 1.74 | 6.96 | 9%\* | ok | 0.9x (24%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.663 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 490.703 ms | 1.26 | 0.00 | 1% | ok | 1.0x (25%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.985 ms | 0.42 | 1.69 | 2%\* | ok | 1.0x (25%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 6.840 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 334.192 ms | 1.85 | 0.00 | 1% | ok | 1.0x (25%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.985 ms | 0.42 | 1.69 | 2%\* | ok | 1.0x (25%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 38.159 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 29.995 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 31.919 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 16.400 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 19.504 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 18.893 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 29.168 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 32.418 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 18.645 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 21.659 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 19.526 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 18.373 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 20.454 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.046 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | ilu_0 | f64 | 128^2 grid | 1.659 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | ilut | f64 | 128^2 grid | 11.670 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | ic_0 | f64 | 128^2 grid | 1.378 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | ildl | f64 | 128^2 grid | 1.401 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | ssor | f64 | 128^2 grid | 0.031 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.010 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.892 ms | 2.93 | 32.89 | 43% | ok | 1.0x (25%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.021 ms | 1.29 | 14.51 | 19% | ok | 1.0x (25%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.317 ms | 1.13 | 12.66 | 16% | ok | 1.0x (25%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 19.247 ms | 2.00 | 15.10 | 20% | ok | 1.0x (25%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 55.549 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 59.186 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 51.071 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 6.093 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| mixed | dot | f32>f64 | n=8388608 | 2.400 ms | 6.99 | 27.96 | 36% | ok | 1.0x (25%) |
| mixed | gemm | f32>f64 | 512x512x512 | 5.192 ms | 51.70 | 0.81 | 26% | ok | 3.6x (90%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.510 ms | 32.91 | 34.97 | 46% | ok | 1.0x (25%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.019 ms | 16.46 | 65.85 | n/a | ok | 1.0x (25%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 2.574 ms | 6.52 | 13.03 | n/a | ok | 1.0x (25%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.986 ms | 17.02 | 17.02 | n/a | ok | 1.0x (25%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.992 ms | 16.91 | 16.91 | n/a | ok | 1.0x (25%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 3.756 ms | 71.47 | 0.84 | n/a | ok | 2.5x (63%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 3.681 ms | 72.93 | 0.57 | n/a | ok | 3.6x (90%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 3.957 ms | 67.84 | 0.40 | n/a | ok | 3.5x (87%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 3.952 ms | 67.92 | 0.40 | n/a | ok | 3.5x (87%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 3.744 ms | 71.70 | 0.42 | n/a | ok | 3.6x (89%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

Skipped in this build:

- CHOLMOD not found when this build was configured: `direct/ref_cholmod/f64`, `direct/ref_cholmod.analyze/f64`, `direct/ref_cholmod.factor/f64`, `direct/ref_cholmod.solve/f64`, `direct3d/ref_cholmod.analyze/f64`, `direct3d/ref_cholmod.factor/f64`, `direct3d/ref_cholmod.solve/f64`
- libmkl_rt not found: `direct/ref_pardiso_spd/f64`, `direct/ref_pardiso_spd.analyze/f64`, `direct/ref_pardiso_spd.factor/f64`, `direct/ref_pardiso_spd.solve/f64`, `direct/ref_pardiso_lu/f64`, `direct/ref_pardiso_lu.analyze/f64`, `direct/ref_pardiso_lu.factor/f64`, `direct/ref_pardiso_lu.solve/f64`, `direct3d/ref_pardiso_spd.analyze/f64`, `direct3d/ref_pardiso_spd.factor/f64`, `direct3d/ref_pardiso_spd.solve/f64`, `direct3d/ref_pardiso_lu.analyze/f64`, `direct3d/ref_pardiso_lu.factor/f64`, `direct3d/ref_pardiso_lu.solve/f64`

## mac-mini-m2 -- blas, 8 threads, class medium

| | |
|---|---|
| CPU | Apple M2 (aarch64, 8 logical cores) |
| OS | macOS 26.4.1 |
| compiler | Apple Clang 21.0.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 271.9 GFLOP/s, f32 545.3 GFLOP/s |
| ... hardware, NEON | f64 271.9, f32 545.3 GFLOP/s |
| ... this build, scalar | f64 135.4, f32 135.0 GFLOP/s |
| bandwidth | read 62.3, update 75.9, triad 60.8 GB/s (ceiling 75.9) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 87% | 133% | 0 | 13% |
| blas2 | 10 | 49% | 108% | 0 | 13% |
| blas3 | 10 | 119% | 252% | 0 | 13% |
| factor | 12 | 8% | 80% | 0 | 13% |
| eigen | 10 | 7% | 20% | 0 | 12% |
| elementwise | 5 | 5% | 58% | 0 | 13% |
| sparse | 6 | 36% | 84% | 0 | 13% |
| direct | 19 | 0% | 10% | 0 | 12% |
| ordering | 5 | n/a | n/a | 0 | 13% |
| direct3d | 12 | 2% | 9% | 0 | 12% |
| krylov | 13 | n/a | n/a | 0 | 13% |
| pc | 7 | n/a | n/a | 0 | 12% |
| smoother | 3 | 19% | 43% | 0 | 13% |
| mg | 1 | 18% | 18% | 0 | 11% |
| sparse_eig | 4 | n/a | n/a | 0 | 13% |
| mixed | 3 | 37% | 46% | 0 | 13% |
| integer | 9 | n/a | n/a | 0 | 44% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 2.022 ms | 8.30 | 66.38 | 87% | ok | 1.2x (15%) |
| blas1 | dot | f32 | n=8388608 | 1.013 ms | 16.56 | 66.24 | 87% | ok | 2.4x (30%) |
| blas1 | axpy | f64 | n=8388608 | 2.570 ms | 6.53 | 78.33 | 103% | ok | 1.0x (13%) |
| blas1 | axpy | f32 | n=8388608 | 1.164 ms | 14.41 | 86.47 | 114% | ok | 1.1x (13%) |
| blas1 | scale | f64 | n=8388608 | 1.332 ms | 6.30 | 100.76 | 133% | ok | 1.1x (14%) |
| blas1 | two_norm | f64 | n=8388608 | 1.014 ms | 16.54 | 66.15 | 87% | ok | 2.4x (30%) |
| blas1 | one_norm | f64 | n=8388608 | 7.188 ms | 1.17 | 9.34 | 12% | ok | 1.0x (13%) |
| blas1 | infinity_norm | f64 | n=8388608 | 19.178 ms | 0.44 | 3.50 | 5% | ok | 1.1x (13%) |
| blas1 | sum | f64 | n=8388608 | 7.191 ms | 1.17 | 9.33 | 12% | ok | 1.0x (12%) |
| blas1 | dot_k3 | f64 | n=8388608 | 43.042 ms | 4.29 | 3.12 | 4% | ok | 1.0x (13%) |
| blas2 | gemv | f64 | n=4096 | 2.216 ms | 15.15 | 60.61 | 80% | ok | 1.0x (13%) |
| blas2 | gemv | f32 | n=4096 | 1.166 ms | 28.77 | 57.57 | 76% | ok | 1.0x (13%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 6.113 ms | 5.49 | 21.97 | 29% | ok | 1.0x (12%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 2.790 ms | 12.03 | 24.06 | 32% | ok | 1.0x (12%) |
| blas2 | symv | f64 | n=4096 | 4.703 ms | 7.14 | 14.28 | 19% | ok | 1.0x (13%) |
| blas2 | trmv | f64 | n=4096 | 1.790 ms | 9.37 | 37.53 | 49% | ok | 1.0x (13%) |
| blas2 | trmv | f32 | n=4096 | 0.978 ms | 17.15 | 34.34 | 45% | ok | 1.0x (12%) |
| blas2 | trsv | f64 | n=4096 | 1.679 ms | 9.99 | 40.01 | 53% | ok | 1.0x (13%) |
| blas2 | trsv | f32 | n=4096 | 0.957 ms | 17.53 | 35.09 | 46% | ok | 1.0x (13%) |
| blas2 | ger | f64 | n=4096 | 3.266 ms | 10.27 | 82.21 | 108% | ok | 1.0x (13%) |
| blas3 | gemm | f64 | 512x512x512 | 0.756 ms | 355.23 | 8.33 | 131% | ok | 1.0x (13%) |
| blas3 | gemm | f32 | 512x512x512 | 0.196 ms | 1372.19 | 16.08 | 252% | ok | 1.0x (13%) |
| blas3 | gemmt | f64 | 512x512x512 | 0.675 ms | 198.80 | 9.32 | 73% | ok | 1.0x (12%) |
| blas3 | symm | f64 | 512x512x512 | 0.785 ms | 341.79 | 8.01 | 126% | ok | 1.0x (13%) |
| blas3 | syrk | f64 | 512x512x512 | 0.824 ms | 162.81 | 5.09 | 60% | ok | 1.0x (13%) |
| blas3 | syr2k | f64 | 512x512x512 | 1.298 ms | 206.88 | 4.85 | 76% | ok | 1.0x (13%) |
| blas3 | trmm | f64 | 512x512x512 | 0.414 ms | 324.30 | 12.67 | 119% | ok | 1.0x (13%) |
| blas3 | trsm | f64 | 512x512x512 | 0.728 ms | 184.26 | 7.20 | 68% | ok | 1.0x (13%) |
| blas3 | trsm | f32 | 512x512x512 | 0.205 ms | 653.66 | 12.77 | 120% | ok | 1.0x (12%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 4.404 ms | 1.21 | 9.64 | 13% | ok | 1.0x (13%) |
| factor | lu | f64 | 512x512 | 1.116 ms | 80.14 | 3.76 | 29% | ok | 1.0x (13%) |
| factor | lu | f32 | 512x512 | 0.691 ms | 129.42 | 3.03 | 24% | ok | 1.0x (12%) |
| factor | cholesky | f64 | 512x512 | 0.261 ms | 171.11 | 16.04 | 63% | ok | 1.0x (13%) |
| factor | cholesky | f32 | 512x512 | 0.102 ms | 436.48 | 20.46 | 80% | ok | 1.0x (13%) |
| factor | ldlt | f64 | 512x512 | 11.773 ms | 3.80 | 0.36 | 1% | ok | 1.0x (13%) |
| factor | ldlt_bk | f64 | 512x512 | 4.510 ms | 9.92 | 0.93 | 4% | ok | 1.0x (13%) |
| factor | qr | f64 | 512x512 | 2.780 ms | 64.37 | 1.51 | 24% | ok | 1.0x (13%) |
| factor | lq | f64 | 512x512 | 30.382 ms | 5.89 | 0.14 | 2% | ok | 1.5x (18%) |
| factor | hessenberg | f64 | 512x512 | 238.181 ms | 1.88 | 0.02 | 1% | ok | 1.3x (16%) |
| factor | householder | f64 | 512x512 | 0.812 ms | 1.29 | 5.17 | 7%\* | ok | 1.7x (22%) |
| factor | inv | f64 | 512x512 | 79.140 ms | 3.39 | 0.05 | 1% | ok | 1.0x (12%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 3.999 ms | 22.38 | 1.05 | 8% | ok | 1.0x (12%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 2.839 ms | 7.88 | 0.37 | 3% | ok | 1.0x (12%) |
| eigen | eigen_symmetric | f64 | 256x256 | 98.525 ms | 1.53 | 0.01 | 1% | ok | 1.0x (12%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 505.981 ms | 0.30 | 0.00 | 0% | ok | 1.0x (12%) |
| eigen | eigenvalue | f64 | 256x256 | 17.387 ms | 9.65 | 0.06 | 4% | ok | 1.0x (13%) |
| eigen | schur | f64 | 256x256 | 22.104 ms | 18.98 | 0.05 | 7% | ok | 1.0x (12%) |
| eigen | svd | f64 | 256x256 | 6.960 ms | 53.03 | 0.15 | 20% | ok | 1.0x (12%) |
| eigen | expm | f64 | 256x256 | 12.707 ms | 19.80 | 0.08 | 7% | ok | 1.0x (12%) |
| eigen | sqrtm | f64 | 256x256 | 23.484 ms | 21.43 | 0.04 | 8% | ok | 1.0x (12%) |
| eigen | logm | f64 | 256x256 | 73.169 ms | 8.03 | 0.01 | 3% | ok | 1.0x (12%) |
| eigen | sylvester | f64 | 256x256 | 56.553 ms | 17.80 | 0.03 | 7% | ok | 1.0x (13%) |
| elementwise | exp | f64 | n=8388608 | 47.102 ms | 0.18 | 2.85 | 4% | ok | 1.0x (12%) |
| elementwise | log | f64 | n=8388608 | 35.681 ms | 0.24 | 3.76 | 5% | ok | 1.0x (13%) |
| elementwise | sin | f64 | n=8388608 | 32.523 ms | 0.26 | 4.13 | 5% | ok | 1.0x (12%) |
| elementwise | sqrt | f64 | n=8388608 | 3.040 ms | 2.76 | 44.16 | 58% | ok | 1.0x (13%) |
| elementwise | erf | f64 | n=8388608 | 85.734 ms | 0.10 | 1.57 | 2% | ok | 1.0x (13%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.428 ms | 6.11 | 63.60 | 84% | ok | 1.4x (18%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 1.010 ms | 2.59 | 26.97 | 36% | ok | 1.0x (12%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 1.901 ms | 22.03 | 46.32 | 61% | ok | 2.8x (35%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.752 ms | 0.69 | 2.42 | 3%\* | ok | 1.0x (12%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 524.207 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.406 ms | 1.43 | 11.84 | 16%\* | ok | 0.9x (11%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 15.628 ms | 0.72 | 0.05 | 0% | ok | 1.0x (12%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.993 ms | 0.45 | 0.03 | 0% | ok | 1.0x (12%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 9.330 ms | 1.20 | 0.08 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 33.401 ms | 0.67 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 35.235 ms | 0.63 | 0.02 | 0% | ok | 1.0x (13%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 17.248 ms | 1.30 | 0.04 | 0% | ok | 1.0x (12%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 39.595 ms | 0.05 | 0.00 | 0% | ok | 1.0x (13%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 2.981 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.515 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 50.360 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.314 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 17.170 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.381 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.570 ms | 0.89 | 0.06 | 0% | ok | 1.0x (13%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.396 ms | 1.91 | 7.64 | 10%\* | ok | 0.9x (11%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.520 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.241 ms | 2.64 | 0.17 | 1% | ok | 1.0x (12%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.401 ms | 1.88 | 7.54 | 10%\* | ok | 0.9x (11%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.123 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.430 ms | 0.74 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.756 ms | 1.00 | 4.00 | 5%\* | ok | 1.0x (13%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.419 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.435 ms | 0.74 | 0.02 | 0% | ok | 1.0x (13%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.768 ms | 0.98 | 3.94 | 5%\* | ok | 1.0x (12%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 6.200 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 216.615 ms | 1.42 | 0.00 | 1% | ok | 1.0x (12%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.968 ms | 1.71 | 6.85 | 9%\* | ok | 0.9x (11%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 11.267 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 68.741 ms | 4.49 | 0.01 | 2% | ok | 1.0x (12%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 2.009 ms | 1.68 | 6.71 | 9%\* | ok | 0.9x (11%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.669 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 500.625 ms | 1.23 | 0.00 | 0% | ok | 1.0x (12%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 8.213 ms | 0.41 | 1.64 | 2%\* | ok | 1.0x (12%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 6.839 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 333.067 ms | 1.85 | 0.00 | 1% | ok | 1.0x (13%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 8.263 ms | 0.41 | 1.63 | 2%\* | ok | 1.0x (12%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 38.151 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 30.005 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 31.929 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 16.393 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 19.487 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 18.902 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 29.155 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 32.331 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 18.641 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 21.660 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 19.527 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 18.352 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 20.434 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.046 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ilu_0 | f64 | 128^2 grid | 1.653 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ilut | f64 | 128^2 grid | 11.662 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ic_0 | f64 | 128^2 grid | 1.378 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ildl | f64 | 128^2 grid | 1.399 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ssor | f64 | 128^2 grid | 0.030 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.011 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.889 ms | 2.94 | 32.99 | 43% | ok | 1.0x (13%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.021 ms | 1.30 | 14.51 | 19% | ok | 1.0x (12%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.316 ms | 1.13 | 12.67 | 17% | ok | 1.0x (13%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 21.554 ms | 1.78 | 13.48 | 18% | ok | 0.9x (11%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 55.523 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 59.068 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 51.151 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 6.087 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| mixed | dot | f32>f64 | n=8388608 | 2.400 ms | 6.99 | 27.96 | 37% | ok | 1.0x (13%) |
| mixed | gemm | f32>f64 | 512x512x512 | 4.107 ms | 65.37 | 1.02 | 24% | ok | 4.6x (57%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.510 ms | 32.91 | 34.97 | 46% | ok | 1.0x (12%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.022 ms | 16.42 | 65.69 | n/a | ok | 1.0x (12%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 2.569 ms | 6.53 | 13.06 | n/a | ok | 1.0x (13%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.988 ms | 16.99 | 16.99 | n/a | ok | 1.0x (13%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.994 ms | 16.88 | 16.88 | n/a | ok | 1.0x (12%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 2.712 ms | 98.99 | 1.16 | n/a | ok | 3.5x (44%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 2.842 ms | 94.45 | 0.74 | n/a | ok | 4.7x (58%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 3.328 ms | 80.66 | 0.47 | n/a | ok | 4.1x (52%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 3.354 ms | 80.04 | 0.47 | n/a | ok | 4.1x (51%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 3.649 ms | 73.56 | 0.43 | n/a | ok | 3.7x (46%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

Skipped in this build:

- CHOLMOD not found when this build was configured: `direct/ref_cholmod/f64`, `direct/ref_cholmod.analyze/f64`, `direct/ref_cholmod.factor/f64`, `direct/ref_cholmod.solve/f64`, `direct3d/ref_cholmod.analyze/f64`, `direct3d/ref_cholmod.factor/f64`, `direct3d/ref_cholmod.solve/f64`
- libmkl_rt not found: `direct/ref_pardiso_spd/f64`, `direct/ref_pardiso_spd.analyze/f64`, `direct/ref_pardiso_spd.factor/f64`, `direct/ref_pardiso_spd.solve/f64`, `direct/ref_pardiso_lu/f64`, `direct/ref_pardiso_lu.analyze/f64`, `direct/ref_pardiso_lu.factor/f64`, `direct/ref_pardiso_lu.solve/f64`, `direct3d/ref_pardiso_spd.analyze/f64`, `direct3d/ref_pardiso_spd.factor/f64`, `direct3d/ref_pardiso_spd.solve/f64`, `direct3d/ref_pardiso_lu.analyze/f64`, `direct3d/ref_pardiso_lu.factor/f64`, `direct3d/ref_pardiso_lu.solve/f64`

