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

