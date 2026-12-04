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

