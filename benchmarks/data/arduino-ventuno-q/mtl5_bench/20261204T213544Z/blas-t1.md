## arduino-ventuno-q -- blas, 1 thread, class medium

| | |
|---|---|
| CPU | 0xd4b (aarch64, 8 logical cores) |
| OS | Linux Ubuntu 24.04.5 LTS (6.8.0-1089-qcom) |
| compiler | GCC 13.3.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 16.4 GFLOP/s, f32 32.8 GFLOP/s |
| ... hardware, NEON | f64 16.4, f32 32.8 GFLOP/s |
| ... this build, scalar | f64 8.2, f32 8.2 GFLOP/s |
| bandwidth | read 16.0, update 20.5, triad 20.3 GB/s (ceiling 20.5) |
| last-level cache | 0 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 101% | 124% | 0 |
| blas2 | 10 | 69% | 115% | 0 |
| blas3 | 10 | 85% | 94% | 0 |
| factor | 12 | 53% | 74% | 0 |
| eigen | 10 | 35% | 77% | 0 |
| elementwise | 5 | 6% | 10% | 0 |
| sparse | 6 | 36% | 81% | 0 |
| direct | 23 | 2% | 13% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 15 | 8% | 42% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 57% | 61% | 0 |
| mg | 1 | 44% | 44% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 35% | 40% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 5.698 ms | 2.94 | 23.55 | 115% | ok |
| blas1 | dot | f32 | n=8388608 | 4.314 ms | 3.89 | 15.56 | 76% | ok |
| blas1 | axpy | f64 | n=8388608 | 7.893 ms | 2.13 | 25.51 | 124% | ok |
| blas1 | axpy | f32 | n=8388608 | 3.987 ms | 4.21 | 25.25 | 123% | ok |
| blas1 | scale | f64 | n=8388608 | 5.378 ms | 1.56 | 24.96 | 122% | ok |
| blas1 | two_norm | f64 | n=8388608 | 3.234 ms | 5.19 | 20.75 | 101% | ok |
| blas1 | one_norm | f64 | n=8388608 | 8.397 ms | 1.00 | 7.99 | 39% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 16.674 ms | 0.50 | 4.02 | 20% | ok |
| blas1 | sum | f64 | n=8388608 | 8.437 ms | 0.99 | 7.95 | 39% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 189.742 ms | 0.97 | 0.71 | 6% | ok |
| blas2 | gemv | f64 | n=4096 | 9.070 ms | 3.70 | 14.81 | 72% | ok |
| blas2 | gemv | f32 | n=4096 | 3.712 ms | 9.04 | 18.09 | 88% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 9.440 ms | 3.55 | 14.23 | 69% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 3.727 ms | 9.00 | 18.01 | 88% | ok |
| blas2 | symv | f64 | n=4096 | 11.745 ms | 2.86 | 5.72 | 28% | ok |
| blas2 | trmv | f64 | n=4096 | 6.241 ms | 2.69 | 10.76 | 52% | ok |
| blas2 | trmv | f32 | n=4096 | 3.269 ms | 5.13 | 10.27 | 50% | ok |
| blas2 | trsv | f64 | n=4096 | 6.411 ms | 2.62 | 10.48 | 51% | ok |
| blas2 | trsv | f32 | n=4096 | 3.243 ms | 5.17 | 10.36 | 50% | ok |
| blas2 | ger | f64 | n=4096 | 11.378 ms | 2.95 | 23.60 | 115% | ok |
| blas3 | gemm | f64 | 512x512x512 | 17.786 ms | 15.09 | 0.35 | 92% | ok |
| blas3 | gemm | f32 | 512x512x512 | 8.663 ms | 30.99 | 0.36 | 94% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 11.417 ms | 11.76 | 0.55 | 72% | ok |
| blas3 | symm | f64 | 512x512x512 | 18.109 ms | 14.82 | 0.35 | 90% | ok |
| blas3 | syrk | f64 | 512x512x512 | 9.874 ms | 13.59 | 0.42 | 83% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 19.331 ms | 13.89 | 0.33 | 85% | ok |
| blas3 | trmm | f64 | 512x512x512 | 9.161 ms | 14.65 | 0.57 | 89% | ok |
| blas3 | trsm | f64 | 512x512x512 | 9.699 ms | 13.84 | 0.54 | 84% | ok |
| blas3 | trsm | f32 | 512x512x512 | 5.023 ms | 26.72 | 0.52 | 81% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 31.041 ms | 0.17 | 1.37 | 7% | ok |
| factor | lu | f64 | 512x512 | 8.906 ms | 10.05 | 0.47 | 61% | ok |
| factor | lu | f32 | 512x512 | 5.105 ms | 17.53 | 0.41 | 53% | ok |
| factor | cholesky | f64 | 512x512 | 3.663 ms | 12.21 | 1.14 | 74% | ok |
| factor | cholesky | f32 | 512x512 | 2.331 ms | 19.19 | 0.90 | 59% | ok |
| factor | ldlt | f64 | 512x512 | 21.263 ms | 2.10 | 0.20 | 13% | ok |
| factor | ldlt_bk | f64 | 512x512 | 11.329 ms | 3.95 | 0.37 | 24% | ok |
| factor | qr | f64 | 512x512 | 19.696 ms | 9.09 | 0.21 | 55% | ok |
| factor | lq | f64 | 512x512 | 60.931 ms | 2.94 | 0.07 | 18% | ok |
| factor | hessenberg | f64 | 512x512 | 352.111 ms | 1.27 | 0.01 | 8% | ok |
| factor | householder | f64 | 512x512 | 1.529 ms | 0.69 | 2.74 | 13% | ok |
| factor | inv | f64 | 512x512 | 138.100 ms | 1.94 | 0.03 | 12% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 9.784 ms | 9.15 | 0.43 | 56% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 7.411 ms | 3.02 | 0.14 | 18% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 97.578 ms | 1.55 | 0.01 | 9% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 593.199 ms | 0.25 | 0.00 | 2% | ok |
| eigen | eigenvalue | f64 | 256x256 | 45.021 ms | 3.73 | 0.02 | 23% | ok |
| eigen | schur | f64 | 256x256 | 63.292 ms | 6.63 | 0.02 | 40% | ok |
| eigen | svd | f64 | 256x256 | 29.417 ms | 12.55 | 0.04 | 77% | ok |
| eigen | expm | f64 | 256x256 | 37.560 ms | 6.70 | 0.03 | 41% | ok |
| eigen | sqrtm | f64 | 256x256 | 72.679 ms | 6.93 | 0.01 | 42% | ok |
| eigen | logm | f64 | 256x256 | 222.799 ms | 2.64 | 0.00 | 16% | ok |
| eigen | sylvester | f64 | 256x256 | 175.240 ms | 5.74 | 0.01 | 35% | ok |
| elementwise | exp | f64 | n=8388608 | 85.693 ms | 0.10 | 1.57 | 8% | ok |
| elementwise | log | f64 | n=8388608 | 107.259 ms | 0.08 | 1.25 | 6% | ok |
| elementwise | sin | f64 | n=8388608 | 146.383 ms | 0.06 | 0.92 | 4% | ok |
| elementwise | sqrt | f64 | n=8388608 | 68.738 ms | 0.12 | 1.95 | 10% | ok |
| elementwise | erf | f64 | n=8388608 | 114.882 ms | 0.07 | 1.17 | 6% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 1.649 ms | 1.59 | 16.51 | 81% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 2.122 ms | 1.23 | 12.83 | 63% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 12.062 ms | 3.47 | 7.30 | 36% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 12.746 ms | 0.26 | 0.90 | 4% | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 1072.131 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 9.113 ms | 0.22 | 1.83 | 9% | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 37.411 ms | 0.30 | 0.02 | 2% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 64.348 ms | 0.17 | 0.01 | 1% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 26.385 ms | 0.42 | 0.03 | 3% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 101.473 ms | 0.22 | 0.01 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 119.878 ms | 0.19 | 0.01 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 42.627 ms | 0.52 | 0.02 | 3% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 74.085 ms | 0.03 | 0.00 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 8.830 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 13.948 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 126.188 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.591 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 41.983 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 5.555 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 30.005 ms | 0.37 | 0.02 | 2% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 1.863 ms | 0.41 | 1.62 | 8% | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 12.115 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 11.720 ms | 0.95 | 0.06 | 6% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 1.780 ms | 0.42 | 1.70 | 8% | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 5.701 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 85.883 ms | 0.26 | 0.01 | 2% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 5.983 ms | 0.13 | 0.51 | 2% | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 9.035 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 100.850 ms | 0.22 | 0.01 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 5.965 ms | 0.13 | 0.51 | 2% | ok |
| direct | ref_cholmod | f64 | 96^2 grid, nnz 45696 | 17.011 ms | 0.66 | 0.04 | 4% | ok |
| direct | ref_cholmod.analyze | f64 | 96^2 grid, nnz 45696 | 3.931 ms | 0.00 | 0.00 | n/a | ok |
| direct | ref_cholmod.factor | f64 | 96^2 grid, nnz 45696 | 11.374 ms | 0.98 | 0.06 | 6% | ok |
| direct | ref_cholmod.solve | f64 | 96^2 grid, nnz 45696 | 1.173 ms | 0.64 | 2.58 | 13% | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 11.848 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 680.105 ms | 0.45 | 0.00 | 3% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 7.796 ms | 0.43 | 1.73 | 8% | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 28.020 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 184.616 ms | 1.67 | 0.00 | 10% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 7.559 ms | 0.45 | 1.78 | 9% | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 12.038 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1704.874 ms | 0.36 | 0.00 | 2% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 31.743 ms | 0.11 | 0.42 | 2% | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 17.144 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 1229.119 ms | 0.50 | 0.00 | 3% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 31.285 ms | 0.11 | 0.43 | 2% | ok |
| direct3d | ref_cholmod.analyze | f64 | 20^3 grid, nnz 53600 | 7.510 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | ref_cholmod.factor | f64 | 20^3 grid, nnz 53600 | 45.208 ms | 6.83 | 0.02 | 42% | ok |
| direct3d | ref_cholmod.solve | f64 | 20^3 grid, nnz 53600 | 2.417 ms | 1.39 | 5.58 | 27% | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 71.114 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 118.078 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 53.970 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 29.288 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 34.946 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 34.641 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 63.405 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 64.035 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 35.017 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 39.354 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 36.075 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 34.915 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 41.208 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.112 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 5.119 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 30.740 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 3.137 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 3.042 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.077 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 3.100 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 2.331 ms | 1.12 | 12.58 | 61% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.508 ms | 1.04 | 11.69 | 57% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.970 ms | 0.88 | 9.87 | 48% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 32.212 ms | 1.19 | 9.02 | 44% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 233.183 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 237.107 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 141.898 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 13.380 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 8.140 ms | 2.06 | 8.24 | 40% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 48.779 ms | 5.50 | 0.09 | 34% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 2.942 ms | 5.70 | 6.06 | 35% | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.867 ms | 5.85 | 23.41 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 1.428 ms | 11.75 | 23.49 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 3.652 ms | 4.59 | 4.59 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.150 ms | 14.58 | 14.58 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 24.126 ms | 11.13 | 0.13 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 26.363 ms | 10.18 | 0.08 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 20.330 ms | 13.20 | 0.08 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 20.330 ms | 13.20 | 0.08 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 38.580 ms | 6.96 | 0.04 | n/a | ok |

Skipped in this build:

- libmkl_rt not found: `direct/ref_pardiso_spd/f64`, `direct/ref_pardiso_spd.analyze/f64`, `direct/ref_pardiso_spd.factor/f64`, `direct/ref_pardiso_spd.solve/f64`, `direct/ref_pardiso_lu/f64`, `direct/ref_pardiso_lu.analyze/f64`, `direct/ref_pardiso_lu.factor/f64`, `direct/ref_pardiso_lu.solve/f64`, `direct3d/ref_pardiso_spd.analyze/f64`, `direct3d/ref_pardiso_spd.factor/f64`, `direct3d/ref_pardiso_spd.solve/f64`, `direct3d/ref_pardiso_lu.analyze/f64`, `direct3d/ref_pardiso_lu.factor/f64`, `direct3d/ref_pardiso_lu.solve/f64`

