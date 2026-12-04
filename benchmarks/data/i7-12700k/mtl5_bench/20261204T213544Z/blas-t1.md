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

