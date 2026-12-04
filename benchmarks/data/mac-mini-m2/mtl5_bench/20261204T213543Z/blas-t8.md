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

