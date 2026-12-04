## ryzen-9-8945hs -- native, 8 threads, class medium

| | |
|---|---|
| CPU | AMD Ryzen 9 8945HS w/ Radeon 780M Graphics (x86_64, 16 logical cores) |
| OS | Windows 10.0.26300 (26H2) |
| compiler | MSVC 19.52.37029 |
| build | `/DWIN32 /D_WINDOWS /EHsc /O2 /Ob2 /DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 544.9 GFLOP/s, f32 1006.5 GFLOP/s |
| ... hardware, AVX-512F | f64 544.9, f32 1006.5 GFLOP/s |
| ... this build, scalar | f64 14.6, f32 14.5 GFLOP/s |
| bandwidth | read 52.4, update 53.1, triad 40.9 GB/s (ceiling 53.1) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 86% | 126% | 0 | 51% |
| blas2 | 10 | 64% | 109% | 0 | 13% |
| blas3 | 10 | 2% | 21% | 0 | 13% |
| factor | 12 | 1% | 6% | 0 | 19% |
| eigen | 10 | 0% | 2% | 0 | 13% |
| elementwise | 5 | 7% | 10% | 0 | 13% |
| sparse | 6 | 33% | 280% | 0 | 15% |
| direct | 19 | 0% | 17% | 0 | 12% |
| ordering | 5 | n/a | n/a | 0 | 13% |
| direct3d | 12 | 2% | 11% | 0 | 13% |
| krylov | 13 | n/a | n/a | 0 | 13% |
| pc | 7 | n/a | n/a | 0 | 13% |
| smoother | 3 | 29% | 30% | 0 | 13% |
| mg | 1 | 29% | 29% | 0 | 13% |
| sparse_eig | 4 | n/a | n/a | 0 | 12% |
| mixed | 3 | 10% | 18% | 0 | 13% |
| integer | 9 | n/a | n/a | 0 | 96% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 2.295 ms | 7.31 | 58.50 | 110% | ok | 5.4x (67%) |
| blas1 | dot | f32 | n=8388608 | 1.475 ms | 11.38 | 45.50 | 86% | ok | 8.0x (100%) |
| blas1 | axpy | f64 | n=8388608 | 3.534 ms | 4.75 | 56.97 | 107% | ok | 4.1x (51%) |
| blas1 | axpy | f32 | n=8388608 | 1.784 ms | 9.40 | 56.43 | 106% | ok | 7.2x (90%) |
| blas1 | scale | f64 | n=8388608 | 1.998 ms | 4.20 | 67.18 | 126% | ok | 1.3x (17%) |
| blas1 | two_norm | f64 | n=8388608 | 1.544 ms | 10.87 | 43.46 | 82% | ok | 8.0x (100%) |
| blas1 | one_norm | f64 | n=8388608 | 6.399 ms | 1.31 | 10.49 | 20% | ok | 1.0x (13%) |
| blas1 | infinity_norm | f64 | n=8388608 | 6.409 ms | 1.31 | 10.47 | 20% | ok | 1.0x (13%) |
| blas1 | sum | f64 | n=8388608 | 6.395 ms | 1.31 | 10.49 | 20% | ok | 1.0x (13%) |
| blas1 | dot_k3 | f64 | n=8388608 | 101.002 ms | 1.83 | 1.33 | 3% | ok | 1.0x (13%) |
| blas2 | gemv | f64 | n=4096 | 2.418 ms | 13.87 | 55.52 | 105% | ok | 1.4x (17%) |
| blas2 | gemv | f32 | n=4096 | 1.228 ms | 27.32 | 54.66 | 103% | ok | 2.3x (29%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 2.329 ms | 14.41 | 57.65 | 109% | ok | 3.3x (41%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 1.161 ms | 28.91 | 57.84 | 109% | ok | 2.1x (27%) |
| blas2 | symv | f64 | n=4096 | 3.535 ms | 9.49 | 19.00 | 36% | ok | 1.0x (12%) |
| blas2 | trmv | f64 | n=4096 | 1.962 ms | 8.55 | 34.24 | 64% | ok | 1.0x (12%) |
| blas2 | trmv | f32 | n=4096 | 1.777 ms | 9.44 | 18.90 | 36% | ok | 1.0x (13%) |
| blas2 | trsv | f64 | n=4096 | 2.027 ms | 8.27 | 33.13 | 62% | ok | 1.0x (12%) |
| blas2 | trsv | f32 | n=4096 | 1.785 ms | 9.40 | 18.81 | 35% | ok | 1.0x (13%) |
| blas2 | ger | f64 | n=4096 | 16.237 ms | 2.07 | 16.54 | 31% | ok | 1.0x (13%) |
| blas3 | gemm | f64 | 512x512x512 | 2.538 ms | 105.75 | 2.48 | 19% | ok | 7.7x (96%) |
| blas3 | gemm | f32 | 512x512x512 | 1.255 ms | 213.94 | 2.51 | 21% | ok | 7.9x (99%) |
| blas3 | gemmt | f64 | 512x512x512 | 13.990 ms | 9.59 | 0.45 | 2% | ok | 1.1x (13%) |
| blas3 | symm | f64 | 512x512x512 | 20.952 ms | 12.81 | 0.30 | 2% | ok | 0.9x (12%) |
| blas3 | syrk | f64 | 512x512x512 | 16.907 ms | 7.94 | 0.25 | 1% | ok | 1.1x (13%) |
| blas3 | syr2k | f64 | 512x512x512 | 28.439 ms | 9.44 | 0.22 | 2% | ok | 1.1x (14%) |
| blas3 | trmm | f64 | 512x512x512 | 30.800 ms | 4.36 | 0.17 | 1% | ok | 1.0x (13%) |
| blas3 | trsm | f64 | 512x512x512 | 35.584 ms | 3.77 | 0.15 | 1% | ok | 1.0x (12%) |
| blas3 | trsm | f32 | 512x512x512 | 32.484 ms | 4.13 | 0.08 | 0% | ok | 1.0x (12%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 10.193 ms | 0.52 | 4.17 | 8% | ok | 1.0x (12%) |
| factor | lu | f64 | 512x512 | 26.145 ms | 3.42 | 0.16 | 1% | ok | 1.5x (19%) |
| factor | lu | f32 | 512x512 | 24.381 ms | 3.67 | 0.09 | 0% | ok | 1.6x (20%) |
| factor | cholesky | f64 | 512x512 | 14.307 ms | 3.13 | 0.29 | 1% | ok | 1.0x (13%) |
| factor | cholesky | f32 | 512x512 | 13.722 ms | 3.26 | 0.15 | 0% | ok | 1.0x (13%) |
| factor | ldlt | f64 | 512x512 | 14.430 ms | 3.10 | 0.29 | 1% | ok | 1.0x (13%) |
| factor | ldlt_bk | f64 | 512x512 | 12.688 ms | 3.53 | 0.33 | 1% | ok | 1.0x (13%) |
| factor | qr | f64 | 512x512 | 498.832 ms | 0.36 | 0.01 | 0% | ok | 1.6x (21%) |
| factor | lq | f64 | 512x512 | 51.512 ms | 3.47 | 0.08 | 1% | ok | 1.6x (20%) |
| factor | hessenberg | f64 | 512x512 | 571.365 ms | 0.78 | 0.01 | 0% | ok | 1.6x (21%) |
| factor | householder | f64 | 512x512 | 1.246 ms | 0.84 | 3.37 | 6%\* | ok | 3.9x (49%) |
| factor | inv | f64 | 512x512 | 97.164 ms | 2.76 | 0.04 | 1% | ok | 1.1x (14%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 27.989 ms | 3.20 | 0.15 | 1% | ok | 1.5x (19%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 48.201 ms | 0.46 | 0.02 | 0% | ok | 1.0x (13%) |
| eigen | eigen_symmetric | f64 | 256x256 | 163.526 ms | 0.92 | 0.01 | 0% | ok | 1.0x (13%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 624.262 ms | 0.24 | 0.00 | 0% | ok | 1.0x (12%) |
| eigen | eigenvalue | f64 | 256x256 | 74.612 ms | 2.25 | 0.01 | 0% | ok | 1.0x (13%) |
| eigen | schur | f64 | 256x256 | 142.965 ms | 2.93 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | svd | f64 | 256x256 | 150.050 ms | 2.46 | 0.01 | 0% | ok | 1.0x (13%) |
| eigen | expm | f64 | 256x256 | 22.195 ms | 11.34 | 0.05 | 2% | ok | 1.7x (21%) |
| eigen | sqrtm | f64 | 256x256 | 154.130 ms | 3.27 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | logm | f64 | 256x256 | 265.256 ms | 2.21 | 0.00 | 0% | ok | 1.1x (14%) |
| eigen | sylvester | f64 | 256x256 | 328.319 ms | 3.07 | 0.00 | 1% | ok | 1.0x (13%) |
| elementwise | exp | f64 | n=8388608 | 32.701 ms | 0.26 | 4.10 | 8% | ok | 1.2x (14%) |
| elementwise | log | f64 | n=8388608 | 51.039 ms | 0.16 | 2.63 | 5% | ok | 1.0x (13%) |
| elementwise | sin | f64 | n=8388608 | 46.998 ms | 0.18 | 2.86 | 5% | ok | 1.0x (13%) |
| elementwise | sqrt | f64 | n=8388608 | 25.394 ms | 0.33 | 5.29 | 10% | ok | 1.0x (13%) |
| elementwise | erf | f64 | n=8388608 | 38.060 ms | 0.22 | 3.53 | 7% | ok | 1.0x (12%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.183 ms | 14.32 | 148.96 | 280% ! | ok | 5.1x (64%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 1.556 ms | 1.68 | 17.50 | 33% | ok | 1.2x (15%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 2.278 ms | 18.39 | 38.65 | 73% | ok | 3.6x (45%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 19.457 ms | 0.17 | 0.59 | 1%\* | ok | 1.0x (12%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 697.413 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.894 ms | 1.06 | 8.79 | 17%\* | ok | 1.1x (14%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 23.652 ms | 0.47 | 0.03 | 0% | ok | 1.0x (12%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 35.966 ms | 0.31 | 0.02 | 0% | ok | 1.1x (13%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 18.501 ms | 0.60 | 0.04 | 0% | ok | 1.0x (13%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 65.208 ms | 0.34 | 0.01 | 0% | ok | 1.0x (12%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 70.004 ms | 0.32 | 0.01 | 0% | ok | 1.0x (12%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 30.226 ms | 0.74 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 43.256 ms | 0.04 | 0.00 | 0% | ok | 1.0x (13%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 4.579 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 6.904 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 75.066 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.243 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 17.956 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 3.892 ms | 0.00 | 0.00 | n/a | ok | 0.9x (12%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 17.447 ms | 0.64 | 0.04 | 0% | ok | 1.0x (13%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.345 ms | 2.19 | 8.78 | 17%\* | ok | 1.1x (13%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 8.097 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 6.935 ms | 1.61 | 0.11 | 0% | ok | 1.0x (12%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.346 ms | 2.19 | 8.74 | 16%\* | ok | 1.0x (12%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 4.021 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 57.566 ms | 0.39 | 0.01 | 0% | ok | 1.0x (13%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 1.306 ms | 0.58 | 2.32 | 4%\* | ok | 1.0x (13%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 5.876 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 59.277 ms | 0.38 | 0.01 | 0% | ok | 1.0x (12%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 1.358 ms | 0.56 | 2.23 | 4%\* | ok | 1.0x (12%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 7.050 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 345.568 ms | 0.89 | 0.00 | 0% | ok | 1.0x (12%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 2.289 ms | 1.47 | 5.89 | 11%\* | ok | 1.0x (12%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 16.717 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 85.576 ms | 3.61 | 0.01 | 1% | ok | 1.0x (13%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 2.353 ms | 1.43 | 5.73 | 11%\* | ok | 1.0x (12%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.439 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1111.553 ms | 0.56 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 11.281 ms | 0.30 | 1.19 | 2%\* | ok | 1.0x (13%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 10.433 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 613.739 ms | 1.01 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 11.365 ms | 0.30 | 1.19 | 2%\* | ok | 1.0x (12%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 49.912 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 74.314 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 40.001 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 21.303 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 27.570 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 22.473 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 69.030 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 43.595 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 25.221 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 33.290 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 31.378 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 32.582 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 42.563 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.058 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ilu_0 | f64 | 128^2 grid | 2.925 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ilut | f64 | 128^2 grid | 28.350 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ic_0 | f64 | 128^2 grid | 2.193 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ildl | f64 | 128^2 grid | 2.107 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ssor | f64 | 128^2 grid | 0.036 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.814 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 1.856 ms | 1.41 | 15.80 | 30% | ok | 1.0x (13%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.916 ms | 1.37 | 15.31 | 29% | ok | 1.1x (14%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.230 ms | 1.17 | 13.15 | 25% | ok | 1.0x (13%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 18.734 ms | 2.05 | 15.51 | 29% | ok | 1.1x (13%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 40.579 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 41.405 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 71.316 ms | 0.00 | 0.00 | n/a | ok | 0.9x (12%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 9.837 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| mixed | dot | f32>f64 | n=8388608 | 12.295 ms | 1.36 | 5.46 | 10% | ok | 1.0x (13%) |
| mixed | gemm | f32>f64 | 512x512x512 | 4.828 ms | 55.60 | 0.87 | 10% | ok | 7.6x (95%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 1.867 ms | 8.99 | 9.55 | 18% | ok | 1.0x (13%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 4.066 ms | 4.13 | 16.50 | n/a | ok | 1.2x (15%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 3.249 ms | 5.16 | 10.33 | n/a | ok | 1.0x (12%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.729 ms | 9.70 | 9.70 | n/a | ok | 1.0x (12%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.727 ms | 9.71 | 9.71 | n/a | ok | 1.0x (13%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 1.240 ms | 216.53 | 2.54 | n/a | ok | 8.1x (101%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 5.023 ms | 53.44 | 0.42 | n/a | ok | 7.7x (96%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 4.517 ms | 59.43 | 0.35 | n/a | ok | 7.7x (96%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 4.519 ms | 59.40 | 0.35 | n/a | ok | 7.7x (96%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 4.525 ms | 59.32 | 0.35 | n/a | ok | 7.7x (96%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

