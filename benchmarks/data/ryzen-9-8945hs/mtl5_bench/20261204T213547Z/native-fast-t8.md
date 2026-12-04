## ryzen-9-8945hs -- native-fast, 8 threads, class medium

| | |
|---|---|
| CPU | AMD Ryzen 9 8945HS w/ Radeon 780M Graphics (x86_64, 16 logical cores) |
| OS | Windows 10.0.26300 (26H2) |
| compiler | MSVC 19.52.37029 |
| build | `/DWIN32 /D_WINDOWS /EHsc /O2 /Ob2 /DNDEBUG`, SIMD SSE2 |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 505.2 GFLOP/s, f32 1009.3 GFLOP/s |
| ... hardware, AVX-512F | f64 505.2, f32 1009.3 GFLOP/s |
| ... this build, SSE2 | f64 319.5, f32 639.5 GFLOP/s |
| bandwidth | read 52.5, update 52.9, triad 40.9 GB/s (ceiling 52.9) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 112% | 129% | 0 | 13% |
| blas2 | 10 | 67% | 110% | 0 | 13% |
| blas3 | 10 | 9% | 19% | 0 | 39% |
| factor | 12 | 1% | 6% | 0 | 19% |
| eigen | 10 | 0% | 2% | 0 | 13% |
| elementwise | 5 | 7% | 10% | 0 | 12% |
| sparse | 6 | 33% | 295% | 0 | 13% |
| direct | 19 | 0% | 17% | 0 | 13% |
| ordering | 5 | n/a | n/a | 0 | 12% |
| direct3d | 12 | 2% | 11% | 0 | 13% |
| krylov | 13 | n/a | n/a | 0 | 13% |
| pc | 7 | n/a | n/a | 0 | 12% |
| smoother | 3 | 29% | 35% | 0 | 12% |
| mg | 1 | 29% | 29% | 0 | 13% |
| sparse_eig | 4 | n/a | n/a | 0 | 12% |
| mixed | 3 | 58% | 59% | 0 | 13% |
| integer | 9 | n/a | n/a | 0 | 74% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 2.262 ms | 7.42 | 59.34 | 112% | ok | 1.1x (14%) |
| blas1 | dot | f32 | n=8388608 | 0.985 ms | 17.04 | 68.15 | 129% | ok | 1.2x (15%) |
| blas1 | axpy | f64 | n=8388608 | 3.479 ms | 4.82 | 57.87 | 109% | ok | 1.0x (13%) |
| blas1 | axpy | f32 | n=8388608 | 1.638 ms | 10.25 | 61.47 | 116% | ok | 1.0x (13%) |
| blas1 | scale | f64 | n=8388608 | 1.995 ms | 4.20 | 67.27 | 127% | ok | 1.2x (15%) |
| blas1 | two_norm | f64 | n=8388608 | 1.078 ms | 15.56 | 62.23 | 118% | ok | 1.1x (14%) |
| blas1 | one_norm | f64 | n=8388608 | 6.438 ms | 1.30 | 10.42 | 20% | ok | 1.0x (12%) |
| blas1 | infinity_norm | f64 | n=8388608 | 6.451 ms | 1.30 | 10.40 | 20% | ok | 1.0x (12%) |
| blas1 | sum | f64 | n=8388608 | 6.434 ms | 1.30 | 10.43 | 20% | ok | 1.0x (12%) |
| blas1 | dot_k3 | f64 | n=8388608 | 103.664 ms | 1.78 | 1.29 | 2% | ok | 1.0x (12%) |
| blas2 | gemv | f64 | n=4096 | 2.307 ms | 14.54 | 58.20 | 110% | ok | 1.5x (19%) |
| blas2 | gemv | f32 | n=4096 | 1.153 ms | 29.11 | 58.25 | 110% | ok | 1.6x (20%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 2.331 ms | 14.40 | 57.62 | 109% | ok | 1.8x (22%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 1.212 ms | 27.68 | 55.39 | 105% | ok | 1.9x (24%) |
| blas2 | symv | f64 | n=4096 | 3.856 ms | 8.70 | 17.42 | 33% | ok | 0.9x (11%) |
| blas2 | trmv | f64 | n=4096 | 1.900 ms | 8.83 | 35.36 | 67% | ok | 1.1x (13%) |
| blas2 | trmv | f32 | n=4096 | 1.180 ms | 14.22 | 28.46 | 54% | ok | 0.8x (10%) |
| blas2 | trsv | f64 | n=4096 | 1.898 ms | 8.84 | 35.39 | 67% | ok | 1.1x (13%) |
| blas2 | trsv | f32 | n=4096 | 1.197 ms | 14.02 | 28.06 | 53% | ok | 1.0x (12%) |
| blas2 | ger | f64 | n=4096 | 16.410 ms | 2.04 | 16.36 | 31% | ok | 1.0x (12%) |
| blas3 | gemm | f64 | 512x512x512 | 2.748 ms | 97.70 | 2.29 | 19% | ok | 5.0x (63%) |
| blas3 | gemm | f32 | 512x512x512 | 1.474 ms | 182.13 | 2.13 | 18% | ok | 4.7x (59%) |
| blas3 | gemmt | f64 | 512x512x512 | 3.823 ms | 35.10 | 1.65 | 7% | ok | 2.4x (30%) |
| blas3 | symm | f64 | 512x512x512 | 3.752 ms | 71.55 | 1.68 | 14% | ok | 4.0x (50%) |
| blas3 | syrk | f64 | 512x512x512 | 2.952 ms | 45.47 | 1.42 | 9% | ok | 3.1x (39%) |
| blas3 | syr2k | f64 | 512x512x512 | 5.541 ms | 48.45 | 1.14 | 10% | ok | 3.2x (40%) |
| blas3 | trmm | f64 | 512x512x512 | 7.051 ms | 19.03 | 0.74 | 4% | ok | 1.7x (22%) |
| blas3 | trsm | f64 | 512x512x512 | 6.823 ms | 19.67 | 0.77 | 4% | ok | 1.8x (22%) |
| blas3 | trsm | f32 | 512x512x512 | 5.688 ms | 23.60 | 0.46 | 2% | ok | 1.5x (18%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 10.238 ms | 0.52 | 4.15 | 8% | ok | 1.0x (13%) |
| factor | lu | f64 | 512x512 | 26.068 ms | 3.43 | 0.16 | 1% | ok | 1.5x (19%) |
| factor | lu | f32 | 512x512 | 24.146 ms | 3.71 | 0.09 | 0% | ok | 1.6x (20%) |
| factor | cholesky | f64 | 512x512 | 14.332 ms | 3.12 | 0.29 | 1% | ok | 1.0x (12%) |
| factor | cholesky | f32 | 512x512 | 13.749 ms | 3.25 | 0.15 | 0% | ok | 1.0x (12%) |
| factor | ldlt | f64 | 512x512 | 14.466 ms | 3.09 | 0.29 | 1% | ok | 1.0x (12%) |
| factor | ldlt_bk | f64 | 512x512 | 12.408 ms | 3.61 | 0.34 | 1% | ok | 1.0x (13%) |
| factor | qr | f64 | 512x512 | 502.750 ms | 0.36 | 0.01 | 0% | ok | 1.6x (20%) |
| factor | lq | f64 | 512x512 | 50.835 ms | 3.52 | 0.08 | 1% | ok | 1.6x (20%) |
| factor | hessenberg | f64 | 512x512 | 579.453 ms | 0.77 | 0.01 | 0% | ok | 1.6x (20%) |
| factor | householder | f64 | 512x512 | 1.244 ms | 0.84 | 3.37 | 6%\* | ok | 4.0x (50%) |
| factor | inv | f64 | 512x512 | 95.241 ms | 2.82 | 0.04 | 1% | ok | 1.2x (15%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 27.796 ms | 3.22 | 0.15 | 1% | ok | 1.5x (19%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 48.517 ms | 0.46 | 0.02 | 0% | ok | 1.0x (13%) |
| eigen | eigen_symmetric | f64 | 256x256 | 160.388 ms | 0.94 | 0.01 | 0% | ok | 1.0x (13%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 635.419 ms | 0.24 | 0.00 | 0% | ok | 1.0x (12%) |
| eigen | eigenvalue | f64 | 256x256 | 72.061 ms | 2.33 | 0.01 | 0% | ok | 1.0x (13%) |
| eigen | schur | f64 | 256x256 | 140.272 ms | 2.99 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | svd | f64 | 256x256 | 150.770 ms | 2.45 | 0.01 | 0% | ok | 1.0x (12%) |
| eigen | expm | f64 | 256x256 | 22.215 ms | 11.33 | 0.05 | 2% | ok | 1.5x (18%) |
| eigen | sqrtm | f64 | 256x256 | 155.632 ms | 3.23 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | logm | f64 | 256x256 | 271.923 ms | 2.16 | 0.00 | 0% | ok | 1.1x (13%) |
| eigen | sylvester | f64 | 256x256 | 327.592 ms | 3.07 | 0.00 | 1% | ok | 1.0x (13%) |
| elementwise | exp | f64 | n=8388608 | 32.952 ms | 0.25 | 4.07 | 8% | ok | 1.0x (12%) |
| elementwise | log | f64 | n=8388608 | 51.063 ms | 0.16 | 2.63 | 5% | ok | 1.0x (12%) |
| elementwise | sin | f64 | n=8388608 | 47.384 ms | 0.18 | 2.83 | 5% | ok | 1.0x (12%) |
| elementwise | sqrt | f64 | n=8388608 | 25.515 ms | 0.33 | 5.26 | 10% | ok | 1.0x (13%) |
| elementwise | erf | f64 | n=8388608 | 38.253 ms | 0.22 | 3.51 | 7% | ok | 1.0x (12%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.174 ms | 15.01 | 156.14 | 295% ! | ok | 5.4x (67%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 1.571 ms | 1.67 | 17.33 | 33% | ok | 1.0x (12%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 2.317 ms | 18.08 | 38.01 | 72% | ok | 3.4x (43%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 18.723 ms | 0.17 | 0.61 | 1%\* | ok | 1.0x (13%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 699.152 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.873 ms | 1.07 | 8.89 | 17%\* | ok | 1.0x (13%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 22.982 ms | 0.49 | 0.03 | 0% | ok | 1.0x (13%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 37.262 ms | 0.30 | 0.02 | 0% | ok | 1.0x (13%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 15.985 ms | 0.70 | 0.05 | 0% | ok | 1.1x (13%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 64.383 ms | 0.35 | 0.01 | 0% | ok | 1.0x (12%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 68.713 ms | 0.33 | 0.01 | 0% | ok | 1.0x (13%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 30.051 ms | 0.74 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 42.780 ms | 0.04 | 0.00 | 0% | ok | 1.0x (13%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 4.620 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 7.022 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 74.283 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.250 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 17.814 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 3.707 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 17.653 ms | 0.63 | 0.04 | 0% | ok | 1.0x (12%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.344 ms | 2.20 | 8.80 | 17%\* | ok | 1.1x (13%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 8.195 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 7.054 ms | 1.59 | 0.10 | 0% | ok | 1.0x (12%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.347 ms | 2.18 | 8.73 | 16%\* | ok | 1.0x (12%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 4.049 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 58.080 ms | 0.39 | 0.01 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 1.316 ms | 0.57 | 2.30 | 4%\* | ok | 1.0x (13%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 5.861 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 59.037 ms | 0.38 | 0.01 | 0% | ok | 1.0x (13%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 1.318 ms | 0.57 | 2.30 | 4%\* | ok | 1.0x (13%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 6.961 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 350.998 ms | 0.88 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 2.284 ms | 1.47 | 5.90 | 11%\* | ok | 1.0x (12%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 16.981 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 84.737 ms | 3.64 | 0.01 | 1% | ok | 1.0x (12%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 2.310 ms | 1.46 | 5.83 | 11%\* | ok | 1.0x (12%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.541 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1110.473 ms | 0.56 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 11.254 ms | 0.30 | 1.20 | 2%\* | ok | 1.0x (12%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 10.481 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 619.721 ms | 1.00 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 11.393 ms | 0.30 | 1.18 | 2%\* | ok | 1.0x (13%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 41.530 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 58.867 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 36.325 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 17.145 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 22.819 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 20.038 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 43.509 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 43.302 ms | 0.00 | 0.00 | n/a | ok | 0.9x (11%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 22.036 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 23.713 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 22.320 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 22.418 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 27.350 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.058 ms | 0.00 | 0.00 | n/a | ok | 0.9x (12%) |
| pc | ilu_0 | f64 | 128^2 grid | 2.967 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ilut | f64 | 128^2 grid | 29.085 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ic_0 | f64 | 128^2 grid | 2.265 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ildl | f64 | 128^2 grid | 2.172 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ssor | f64 | 128^2 grid | 0.035 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.802 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 1.589 ms | 1.65 | 18.46 | 35% | ok | 1.1x (14%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.931 ms | 1.36 | 15.19 | 29% | ok | 1.0x (12%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.269 ms | 1.15 | 12.92 | 24% | ok | 1.0x (12%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 18.728 ms | 2.05 | 15.52 | 29% | ok | 1.1x (13%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 40.616 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 41.194 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 69.005 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 8.153 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| mixed | dot | f32>f64 | n=8388608 | 2.178 ms | 7.70 | 30.81 | 58% | ok | 1.0x (12%) |
| mixed | gemm | f32>f64 | 512x512x512 | 3.066 ms | 87.56 | 1.37 | 17% | ok | 6.3x (79%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.572 ms | 29.33 | 31.16 | 59% | ok | 1.0x (13%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.453 ms | 11.55 | 46.20 | n/a | ok | 1.0x (13%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.595 ms | 28.21 | 56.42 | n/a | ok | 1.0x (12%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.430 ms | 39.03 | 39.03 | n/a | ok | 1.0x (13%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.387 ms | 43.35 | 43.35 | n/a | ok | 1.0x (12%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 2.804 ms | 95.72 | 1.12 | n/a | ok | 6.8x (85%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 3.028 ms | 88.65 | 0.69 | n/a | ok | 7.3x (91%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 3.051 ms | 87.98 | 0.52 | n/a | ok | 7.4x (92%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 0.773 ms | 347.31 | 2.04 | n/a | ok | 5.9x (74%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 0.768 ms | 349.43 | 2.05 | n/a | ok | 5.9x (74%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

