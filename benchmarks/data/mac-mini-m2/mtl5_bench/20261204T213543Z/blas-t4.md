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

