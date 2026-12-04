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

