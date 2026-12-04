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

