## ryzen-9-8945hs -- blas, 8 threads, class medium

| | |
|---|---|
| CPU | AMD Ryzen 9 8945HS w/ Radeon 780M Graphics (x86_64, 16 logical cores) |
| OS | Windows 10.0.26300 (26H2) |
| compiler | MSVC 19.52.37029 |
| build | `/DWIN32 /D_WINDOWS /EHsc /O2 /Ob2 /DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 546.0 GFLOP/s, f32 1009.0 GFLOP/s |
| ... hardware, AVX-512F | f64 546.0, f32 1009.0 GFLOP/s |
| ... this build, scalar | f64 14.6, f32 14.6 GFLOP/s |
| bandwidth | read 52.5, update 53.1, triad 40.9 GB/s (ceiling 53.1) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 86% | 127% | 0 | 46% |
| blas2 | 10 | 100% | 111% | 0 | 18% |
| blas3 | 10 | 44% | 72% | 0 | 68% |
| factor | 12 | 2% | 6% | 0 | 11% |
| eigen | 10 | 2% | 5% | 0 | 12% |
| elementwise | 5 | 6% | 10% | 0 | 13% |
| sparse | 6 | 33% | 286% | 0 | 13% |
| direct | 19 | 0% | 16% | 0 | 12% |
| ordering | 5 | n/a | n/a | 0 | 12% |
| direct3d | 12 | 2% | 11% | 0 | 13% |
| krylov | 13 | n/a | n/a | 0 | 13% |
| pc | 7 | n/a | n/a | 0 | 12% |
| smoother | 3 | 29% | 30% | 0 | 12% |
| mg | 1 | 29% | 29% | 0 | 13% |
| sparse_eig | 4 | n/a | n/a | 0 | 13% |
| mixed | 3 | 11% | 20% | 0 | 13% |
| integer | 9 | n/a | n/a | 0 | 95% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 2.290 ms | 7.33 | 58.62 | 110% | ok | 5.4x (67%) |
| blas1 | dot | f32 | n=8388608 | 1.541 ms | 10.89 | 43.54 | 82% | ok | 7.9x (99%) |
| blas1 | axpy | f64 | n=8388608 | 3.526 ms | 4.76 | 57.09 | 108% | ok | 3.7x (46%) |
| blas1 | axpy | f32 | n=8388608 | 1.780 ms | 9.42 | 56.54 | 107% | ok | 7.2x (90%) |
| blas1 | scale | f64 | n=8388608 | 1.998 ms | 4.20 | 67.19 | 127% | ok | 1.3x (16%) |
| blas1 | two_norm | f64 | n=8388608 | 1.475 ms | 11.38 | 45.51 | 86% | ok | 7.9x (99%) |
| blas1 | one_norm | f64 | n=8388608 | 6.397 ms | 1.31 | 10.49 | 20% | ok | 1.0x (13%) |
| blas1 | infinity_norm | f64 | n=8388608 | 6.408 ms | 1.31 | 10.47 | 20% | ok | 1.0x (13%) |
| blas1 | sum | f64 | n=8388608 | 6.393 ms | 1.31 | 10.50 | 20% | ok | 1.0x (13%) |
| blas1 | dot_k3 | f64 | n=8388608 | 106.201 ms | 1.74 | 1.26 | 2% | ok | 1.0x (12%) |
| blas2 | gemv | f64 | n=4096 | 2.605 ms | 12.88 | 51.54 | 97% | ok | 1.4x (18%) |
| blas2 | gemv | f32 | n=4096 | 1.164 ms | 28.83 | 57.69 | 109% | ok | 1.3x (16%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 2.708 ms | 12.39 | 49.60 | 93% | ok | 1.3x (16%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 1.350 ms | 24.86 | 49.75 | 94% | ok | 1.2x (14%) |
| blas2 | symv | f64 | n=4096 | 1.270 ms | 26.42 | 52.89 | 100% | ok | 1.6x (20%) |
| blas2 | trmv | f64 | n=4096 | 1.260 ms | 13.32 | 53.33 | 100% | ok | 1.5x (19%) |
| blas2 | trmv | f32 | n=4096 | 0.568 ms | 29.55 | 59.16 | 111% | ok | 1.7x (21%) |
| blas2 | trsv | f64 | n=4096 | 1.694 ms | 9.90 | 39.65 | 75% | ok | 1.1x (13%) |
| blas2 | trsv | f32 | n=4096 | 0.941 ms | 17.82 | 35.68 | 67% | ok | 1.0x (13%) |
| blas2 | ger | f64 | n=4096 | 4.654 ms | 7.21 | 57.69 | 109% | ok | 1.4x (18%) |
| blas3 | gemm | f64 | 512x512x512 | 0.681 ms | 393.95 | 9.23 | 72% | ok | 6.7x (84%) |
| blas3 | gemm | f32 | 512x512x512 | 0.384 ms | 698.87 | 8.19 | 69% | ok | 6.2x (77%) |
| blas3 | gemmt | f64 | 512x512x512 | 1.669 ms | 80.39 | 3.77 | 15% | ok | 2.1x (26%) |
| blas3 | symm | f64 | 512x512x512 | 0.682 ms | 393.37 | 9.22 | 72% | ok | 7.0x (87%) |
| blas3 | syrk | f64 | 512x512x512 | 1.969 ms | 68.16 | 2.13 | 12% | ok | 1.9x (24%) |
| blas3 | syr2k | f64 | 512x512x512 | 2.681 ms | 100.13 | 2.35 | 18% | ok | 2.3x (28%) |
| blas3 | trmm | f64 | 512x512x512 | 0.457 ms | 293.76 | 11.47 | 54% | ok | 5.2x (65%) |
| blas3 | trsm | f64 | 512x512x512 | 0.623 ms | 215.37 | 8.41 | 39% | ok | 5.6x (70%) |
| blas3 | trsm | f32 | 512x512x512 | 0.301 ms | 445.17 | 8.69 | 44% | ok | 5.4x (68%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 10.508 ms | 0.51 | 4.04 | 8% | ok | 1.0x (12%) |
| factor | lu | f64 | 512x512 | 8.989 ms | 9.95 | 0.47 | 2% | ok | 0.5x (6%) |
| factor | lu | f32 | 512x512 | 4.355 ms | 20.54 | 0.48 | 2% | ok | 0.5x (7%) |
| factor | cholesky | f64 | 512x512 | 2.885 ms | 15.51 | 1.45 | 3% | ok | 0.6x (7%) |
| factor | cholesky | f32 | 512x512 | 1.198 ms | 37.33 | 1.75 | 4% | ok | 0.9x (11%) |
| factor | ldlt | f64 | 512x512 | 14.872 ms | 3.01 | 0.28 | 1% | ok | 1.0x (12%) |
| factor | ldlt_bk | f64 | 512x512 | 12.504 ms | 3.58 | 0.34 | 1% | ok | 1.0x (12%) |
| factor | qr | f64 | 512x512 | 11.601 ms | 15.43 | 0.36 | 3% | ok | 0.9x (11%) |
| factor | lq | f64 | 512x512 | 51.008 ms | 3.51 | 0.08 | 1% | ok | 1.6x (20%) |
| factor | hessenberg | f64 | 512x512 | 567.008 ms | 0.79 | 0.01 | 0% | ok | 1.7x (21%) |
| factor | householder | f64 | 512x512 | 1.252 ms | 0.84 | 3.35 | 6%\* | ok | 3.9x (49%) |
| factor | inv | f64 | 512x512 | 80.936 ms | 3.32 | 0.05 | 1% | ok | 0.9x (11%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 7.970 ms | 11.23 | 0.53 | 2% | ok | 0.8x (10%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 4.352 ms | 5.14 | 0.24 | 1% | ok | 0.5x (6%) |
| eigen | eigen_symmetric | f64 | 256x256 | 160.439 ms | 0.94 | 0.01 | 0% | ok | 1.1x (13%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 640.480 ms | 0.24 | 0.00 | 0% | ok | 1.0x (12%) |
| eigen | eigenvalue | f64 | 256x256 | 25.132 ms | 6.68 | 0.04 | 1% | ok | 0.9x (11%) |
| eigen | schur | f64 | 256x256 | 31.284 ms | 13.41 | 0.03 | 2% | ok | 0.9x (11%) |
| eigen | svd | f64 | 256x256 | 13.676 ms | 26.99 | 0.08 | 5% | ok | 0.8x (10%) |
| eigen | expm | f64 | 256x256 | 20.509 ms | 12.27 | 0.05 | 2% | ok | 0.9x (12%) |
| eigen | sqrtm | f64 | 256x256 | 37.844 ms | 13.30 | 0.03 | 2% | ok | 0.9x (11%) |
| eigen | logm | f64 | 256x256 | 146.438 ms | 4.01 | 0.01 | 1% | ok | 1.0x (12%) |
| eigen | sylvester | f64 | 256x256 | 99.408 ms | 10.13 | 0.02 | 2% | ok | 0.9x (12%) |
| elementwise | exp | f64 | n=8388608 | 32.688 ms | 0.26 | 4.11 | 8% | ok | 1.0x (12%) |
| elementwise | log | f64 | n=8388608 | 51.827 ms | 0.16 | 2.59 | 5% | ok | 1.0x (13%) |
| elementwise | sin | f64 | n=8388608 | 46.918 ms | 0.18 | 2.86 | 5% | ok | 1.0x (13%) |
| elementwise | sqrt | f64 | n=8388608 | 25.654 ms | 0.33 | 5.23 | 10% | ok | 1.0x (13%) |
| elementwise | erf | f64 | n=8388608 | 41.645 ms | 0.20 | 3.22 | 6% | ok | 1.0x (13%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.179 ms | 14.61 | 151.95 | 286% ! | ok | 5.1x (64%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 1.577 ms | 1.66 | 17.27 | 33% | ok | 1.0x (12%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 2.291 ms | 18.28 | 38.43 | 72% | ok | 3.5x (44%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 20.545 ms | 0.16 | 0.56 | 1%\* | ok | 0.9x (12%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 705.053 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.855 ms | 1.08 | 8.98 | 17%\* | ok | 1.0x (13%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 23.717 ms | 0.47 | 0.03 | 0% | ok | 1.0x (12%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 36.308 ms | 0.31 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 18.501 ms | 0.60 | 0.04 | 0% | ok | 0.9x (12%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 64.416 ms | 0.35 | 0.01 | 0% | ok | 1.0x (13%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 70.079 ms | 0.32 | 0.01 | 0% | ok | 1.0x (12%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 30.496 ms | 0.73 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 43.169 ms | 0.04 | 0.00 | 0% | ok | 1.0x (13%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 4.616 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 7.022 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 75.500 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.241 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 17.939 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 3.728 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 17.730 ms | 0.63 | 0.04 | 0% | ok | 1.0x (12%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.350 ms | 2.16 | 8.64 | 16%\* | ok | 1.1x (13%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 8.196 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 7.037 ms | 1.59 | 0.10 | 0% | ok | 1.0x (12%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.346 ms | 2.18 | 8.73 | 16%\* | ok | 1.0x (13%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 4.054 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 57.282 ms | 0.39 | 0.01 | 0% | ok | 1.0x (13%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 1.361 ms | 0.56 | 2.22 | 4%\* | ok | 0.9x (11%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 5.937 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 59.446 ms | 0.38 | 0.01 | 0% | ok | 1.0x (12%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 1.250 ms | 0.61 | 2.42 | 5%\* | ok | 1.0x (13%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 6.974 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 337.146 ms | 0.92 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 2.265 ms | 1.49 | 5.95 | 11%\* | ok | 1.0x (12%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 16.827 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 84.477 ms | 3.65 | 0.01 | 1% | ok | 1.0x (13%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 2.329 ms | 1.45 | 5.79 | 11%\* | ok | 1.0x (12%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.508 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1139.619 ms | 0.54 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 11.346 ms | 0.30 | 1.19 | 2%\* | ok | 1.0x (12%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 10.464 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 632.036 ms | 0.98 | 0.00 | 0% | ok | 1.0x (12%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 11.269 ms | 0.30 | 1.20 | 2%\* | ok | 1.0x (12%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 49.499 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 75.451 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 40.297 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 21.271 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 27.537 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 22.430 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 69.033 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 43.394 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 25.188 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 32.809 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 31.031 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 32.397 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 42.371 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.058 ms | 0.00 | 0.00 | n/a | ok | 0.9x (12%) |
| pc | ilu_0 | f64 | 128^2 grid | 2.965 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ilut | f64 | 128^2 grid | 27.906 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ic_0 | f64 | 128^2 grid | 2.273 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ildl | f64 | 128^2 grid | 2.150 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ssor | f64 | 128^2 grid | 0.036 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 2.073 ms | 0.00 | 0.00 | n/a | ok | 0.8x (10%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 1.851 ms | 1.41 | 15.84 | 30% | ok | 0.9x (11%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.935 ms | 1.35 | 15.15 | 29% | ok | 1.1x (14%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.284 ms | 1.15 | 12.84 | 24% | ok | 1.0x (12%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 18.589 ms | 2.07 | 15.64 | 29% | ok | 1.1x (13%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 40.438 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 41.505 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 67.767 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 9.697 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| mixed | dot | f32>f64 | n=8388608 | 11.740 ms | 1.43 | 5.72 | 11% | ok | 1.0x (13%) |
| mixed | gemm | f32>f64 | 512x512x512 | 4.862 ms | 55.21 | 0.86 | 10% | ok | 7.7x (96%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 1.721 ms | 9.75 | 10.36 | 20% | ok | 1.0x (12%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 4.021 ms | 4.17 | 16.69 | n/a | ok | 1.0x (13%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 3.230 ms | 5.19 | 10.39 | n/a | ok | 1.0x (12%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.727 ms | 9.72 | 9.72 | n/a | ok | 1.0x (13%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.726 ms | 9.72 | 9.72 | n/a | ok | 1.0x (13%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 1.281 ms | 209.57 | 2.46 | n/a | ok | 8.0x (100%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 5.015 ms | 53.52 | 0.42 | n/a | ok | 7.7x (96%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 4.511 ms | 59.51 | 0.35 | n/a | ok | 7.7x (96%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 4.513 ms | 59.48 | 0.35 | n/a | ok | 7.7x (96%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 4.537 ms | 59.17 | 0.35 | n/a | ok | 7.6x (95%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

Skipped in this build:

- CHOLMOD not found when this build was configured: `direct/ref_cholmod/f64`, `direct/ref_cholmod.analyze/f64`, `direct/ref_cholmod.factor/f64`, `direct/ref_cholmod.solve/f64`, `direct3d/ref_cholmod.analyze/f64`, `direct3d/ref_cholmod.factor/f64`, `direct3d/ref_cholmod.solve/f64`
- MKL PARDISO is loaded only on Linux and macOS: `direct/ref_pardiso_spd/f64`, `direct/ref_pardiso_spd.analyze/f64`, `direct/ref_pardiso_spd.factor/f64`, `direct/ref_pardiso_spd.solve/f64`, `direct/ref_pardiso_lu/f64`, `direct/ref_pardiso_lu.analyze/f64`, `direct/ref_pardiso_lu.factor/f64`, `direct/ref_pardiso_lu.solve/f64`, `direct3d/ref_pardiso_spd.analyze/f64`, `direct3d/ref_pardiso_spd.factor/f64`, `direct3d/ref_pardiso_spd.solve/f64`, `direct3d/ref_pardiso_lu.analyze/f64`, `direct3d/ref_pardiso_lu.factor/f64`, `direct3d/ref_pardiso_lu.solve/f64`

