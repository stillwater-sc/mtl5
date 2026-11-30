## i7-12700k -- blas, 1 thread, class medium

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
| bandwidth | read 33.0, update 38.4, triad 32.3 GB/s (ceiling 38.4) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 44% | 98% | 0 |
| blas2 | 10 | 100% | 109% | 0 |
| blas3 | 10 | 81% | 94% | 0 |
| factor | 12 | 24% | 40% | 0 |
| eigen | 10 | 24% | 71% | 0 |
| elementwise | 5 | 8% | 12% | 0 |
| sparse | 6 | 49% | 96% | 0 |
| direct | 31 | 4% | 32% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 21 | 24% | 69% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 63% | 77% | 0 |
| mg | 1 | 57% | 57% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 36% | 83% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 5.728 ms | 2.93 | 23.43 | 61% | ok |
| blas1 | dot | f32 | n=8388608 | 4.268 ms | 3.93 | 15.72 | 41% | ok |
| blas1 | axpy | f64 | n=8388608 | 6.339 ms | 2.65 | 31.76 | 83% | ok |
| blas1 | axpy | f32 | n=8388608 | 4.906 ms | 3.42 | 20.52 | 53% | ok |
| blas1 | scale | f64 | n=8388608 | 3.577 ms | 2.34 | 37.52 | 98% | ok |
| blas1 | two_norm | f64 | n=8388608 | 4.879 ms | 3.44 | 13.75 | 36% | ok |
| blas1 | one_norm | f64 | n=8388608 | 3.999 ms | 2.10 | 16.78 | 44% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 7.035 ms | 1.19 | 9.54 | 25% | ok |
| blas1 | sum | f64 | n=8388608 | 3.971 ms | 2.11 | 16.90 | 44% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 76.824 ms | 2.40 | 1.75 | 5% | ok |
| blas2 | gemv | f64 | n=4096 | 3.510 ms | 9.56 | 38.26 | 100% | ok |
| blas2 | gemv | f32 | n=4096 | 1.610 ms | 20.84 | 41.70 | 109% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 3.629 ms | 9.25 | 37.01 | 96% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 1.636 ms | 20.51 | 41.03 | 107% | ok |
| blas2 | symv | f64 | n=4096 | 1.935 ms | 17.34 | 34.72 | 90% | ok |
| blas2 | trmv | f64 | n=4096 | 1.870 ms | 8.97 | 35.92 | 94% | ok |
| blas2 | trmv | f32 | n=4096 | 0.945 ms | 17.75 | 35.54 | 93% | ok |
| blas2 | trsv | f64 | n=4096 | 1.798 ms | 9.33 | 37.35 | 97% | ok |
| blas2 | trsv | f32 | n=4096 | 0.870 ms | 19.27 | 38.59 | 101% | ok |
| blas2 | ger | f64 | n=4096 | 6.822 ms | 4.92 | 39.36 | 103% | ok |
| blas3 | gemm | f64 | 512x512x512 | 3.707 ms | 72.41 | 1.70 | 92% | ok |
| blas3 | gemm | f32 | 512x512x512 | 1.831 ms | 146.59 | 1.72 | 94% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 2.574 ms | 52.15 | 2.44 | 67% | ok |
| blas3 | symm | f64 | 512x512x512 | 3.716 ms | 72.23 | 1.69 | 92% | ok |
| blas3 | syrk | f64 | 512x512x512 | 2.544 ms | 52.76 | 1.65 | 67% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 4.707 ms | 57.03 | 1.34 | 73% | ok |
| blas3 | trmm | f64 | 512x512x512 | 2.115 ms | 63.46 | 2.48 | 81% | ok |
| blas3 | trsm | f64 | 512x512x512 | 2.135 ms | 62.87 | 2.46 | 80% | ok |
| blas3 | trsm | f32 | 512x512x512 | 0.962 ms | 139.56 | 2.73 | 89% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 13.237 ms | 0.40 | 3.21 | 8% | ok |
| factor | lu | f64 | 512x512 | 3.270 ms | 27.36 | 1.28 | 35% | ok |
| factor | lu | f32 | 512x512 | 1.882 ms | 47.54 | 1.11 | 30% | ok |
| factor | cholesky | f64 | 512x512 | 2.066 ms | 21.65 | 2.03 | 28% | ok |
| factor | cholesky | f32 | 512x512 | 1.192 ms | 37.54 | 1.76 | 24% | ok |
| factor | ldlt | f64 | 512x512 | 7.471 ms | 5.99 | 0.56 | 8% | ok |
| factor | ldlt_bk | f64 | 512x512 | 4.904 ms | 9.12 | 0.86 | 12% | ok |
| factor | qr | f64 | 512x512 | 5.718 ms | 31.29 | 0.73 | 40% | ok |
| factor | lq | f64 | 512x512 | 25.882 ms | 6.91 | 0.16 | 9% | ok |
| factor | hessenberg | f64 | 512x512 | 269.059 ms | 1.66 | 0.02 | 2% | ok |
| factor | householder | f64 | 512x512 | 1.627 ms | 0.65 | 2.58 | 7%\* | ok |
| factor | inv | f64 | 512x512 | 45.926 ms | 5.84 | 0.09 | 7% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 3.834 ms | 23.34 | 1.09 | 30% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 1.743 ms | 12.83 | 0.60 | 16% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 59.410 ms | 2.54 | 0.02 | 3% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 745.919 ms | 0.20 | 0.00 | 0% | ok |
| eigen | eigenvalue | f64 | 256x256 | 16.020 ms | 10.47 | 0.07 | 13% | ok |
| eigen | schur | f64 | 256x256 | 21.020 ms | 19.95 | 0.05 | 25% | ok |
| eigen | svd | f64 | 256x256 | 6.680 ms | 55.26 | 0.16 | 71% | ok |
| eigen | expm | f64 | 256x256 | 11.162 ms | 22.55 | 0.09 | 29% | ok |
| eigen | sqrtm | f64 | 256x256 | 22.688 ms | 22.18 | 0.05 | 28% | ok |
| eigen | logm | f64 | 256x256 | 54.382 ms | 10.80 | 0.02 | 14% | ok |
| eigen | sylvester | f64 | 256x256 | 54.075 ms | 18.62 | 0.03 | 24% | ok |
| elementwise | exp | f64 | n=8388608 | 39.477 ms | 0.21 | 3.40 | 9% | ok |
| elementwise | log | f64 | n=8388608 | 46.181 ms | 0.18 | 2.91 | 8% | ok |
| elementwise | sin | f64 | n=8388608 | 60.115 ms | 0.14 | 2.23 | 6% | ok |
| elementwise | sqrt | f64 | n=8388608 | 28.984 ms | 0.29 | 4.63 | 12% | ok |
| elementwise | erf | f64 | n=8388608 | 202.146 ms | 0.04 | 0.66 | 2% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.740 ms | 3.54 | 36.78 | 96% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.909 ms | 2.88 | 29.97 | 78% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 4.666 ms | 8.98 | 18.87 | 49% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.863 ms | 0.67 | 2.37 | 6%\* | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 455.678 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.323 ms | 1.52 | 12.59 | 33%\* | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 14.503 ms | 0.77 | 0.05 | 1% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.982 ms | 0.45 | 0.03 | 1% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 8.394 ms | 1.33 | 0.09 | 2% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 39.379 ms | 0.57 | 0.02 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 43.315 ms | 0.52 | 0.02 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 16.628 ms | 1.35 | 0.04 | 2% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 26.477 ms | 0.07 | 0.01 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.352 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 5.014 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 57.734 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.186 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 15.202 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.131 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.512 ms | 0.89 | 0.06 | 1% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.246 ms | 3.07 | 12.28 | 32%\* | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.065 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.066 ms | 2.75 | 0.18 | 4% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.250 ms | 3.02 | 12.08 | 31%\* | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.068 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 35.276 ms | 0.63 | 0.02 | 1% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.623 ms | 1.21 | 4.86 | 13%\* | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.431 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 37.754 ms | 0.59 | 0.02 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.625 ms | 1.21 | 4.84 | 13%\* | ok |
| direct | ref_cholmod | f64 | 96^2 grid, nnz 45696 | 5.542 ms | 2.02 | 0.13 | 3% | ok |
| direct | ref_cholmod.analyze | f64 | 96^2 grid, nnz 45696 | 1.866 ms | 0.00 | 0.00 | n/a | ok |
| direct | ref_cholmod.factor | f64 | 96^2 grid, nnz 45696 | 3.295 ms | 3.39 | 0.22 | 4% | ok |
| direct | ref_cholmod.solve | f64 | 96^2 grid, nnz 45696 | 0.327 ms | 2.31 | 9.24 | 24%\* | ok |
| direct | ref_pardiso_spd | f64 | 96^2 grid, nnz 45696 | 4.519 ms | 2.48 | 0.16 | 3% | ok |
| direct | ref_pardiso_spd.analyze | f64 | 96^2 grid, nnz 45696 | 2.101 ms | 0.00 | 0.00 | n/a | ok |
| direct | ref_pardiso_spd.factor | f64 | 96^2 grid, nnz 45696 | 1.908 ms | 5.86 | 0.38 | 7% | ok |
| direct | ref_pardiso_spd.solve | f64 | 96^2 grid, nnz 45696 | 0.458 ms | 1.65 | 6.60 | 17%\* | ok |
| direct | ref_pardiso_lu | f64 | 96^2 grid, nnz 45696 | 7.464 ms | 3.00 | 0.10 | 4% | ok |
| direct | ref_pardiso_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.588 ms | 0.00 | 0.00 | n/a | ok |
| direct | ref_pardiso_lu.factor | f64 | 96^2 grid, nnz 45696 | 3.230 ms | 6.93 | 0.23 | 9% | ok |
| direct | ref_pardiso_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.575 ms | 1.32 | 5.26 | 14%\* | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 4.950 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 205.465 ms | 1.50 | 0.00 | 2% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.449 ms | 2.33 | 9.30 | 24%\* | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 9.601 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 60.207 ms | 5.13 | 0.01 | 7% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.480 ms | 2.28 | 9.11 | 24%\* | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.850 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 549.574 ms | 1.12 | 0.00 | 1% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.517 ms | 0.45 | 1.79 | 5%\* | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.245 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 462.930 ms | 1.33 | 0.00 | 2% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.517 ms | 0.45 | 1.79 | 5%\* | ok |
| direct3d | ref_cholmod.analyze | f64 | 20^3 grid, nnz 53600 | 3.887 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | ref_cholmod.factor | f64 | 20^3 grid, nnz 53600 | 11.409 ms | 27.05 | 0.08 | 35% | ok |
| direct3d | ref_cholmod.solve | f64 | 20^3 grid, nnz 53600 | 0.506 ms | 6.65 | 26.62 | 69%\* | ok |
| direct3d | ref_pardiso_spd.analyze | f64 | 20^3 grid, nnz 53600 | 7.957 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | ref_pardiso_spd.factor | f64 | 20^3 grid, nnz 53600 | 9.683 ms | 31.87 | 0.09 | 41% | ok |
| direct3d | ref_pardiso_spd.solve | f64 | 20^3 grid, nnz 53600 | 0.869 ms | 3.88 | 15.51 | 40%\* | ok |
| direct3d | ref_pardiso_lu.analyze | f64 | 20^3 grid, nnz 53600 | 9.062 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | ref_pardiso_lu.factor | f64 | 20^3 grid, nnz 53600 | 19.126 ms | 32.27 | 0.04 | 41% | ok |
| direct3d | ref_pardiso_lu.solve | f64 | 20^3 grid, nnz 53600 | 1.049 ms | 3.21 | 12.84 | 33%\* | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 31.264 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 34.715 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 23.023 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 12.596 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 15.120 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 14.104 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 27.691 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 25.299 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 14.331 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 18.197 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 16.665 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 16.186 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 19.041 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.041 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 1.534 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 11.494 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 1.089 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 1.023 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.027 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.155 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.991 ms | 2.64 | 29.61 | 77% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.222 ms | 2.14 | 24.00 | 63% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.565 ms | 1.67 | 18.74 | 49% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.318 ms | 2.89 | 21.82 | 57% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 30.317 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 31.535 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 33.665 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 5.024 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 4.865 ms | 3.45 | 13.79 | 36% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 38.969 ms | 6.89 | 0.11 | 9% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.558 ms | 30.07 | 31.95 | 83%\* | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.312 ms | 7.26 | 29.03 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.997 ms | 16.83 | 33.65 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.721 ms | 9.75 | 9.75 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.723 ms | 9.74 | 9.74 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 17.473 ms | 15.36 | 0.18 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 20.817 ms | 12.90 | 0.10 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 10.229 ms | 26.24 | 0.15 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 10.229 ms | 26.24 | 0.15 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 26.825 ms | 10.01 | 0.06 | n/a | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

