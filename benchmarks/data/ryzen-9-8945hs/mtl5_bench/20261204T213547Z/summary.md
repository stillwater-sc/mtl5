# mtl5_bench platform characterization

Class `medium`, variants native native-fast blas, threads 1,8, CPUs 0,2,4,6,8,10,12,14, clock policy power scheme copy of Balanced with processor state 100-100% and EPP 0, boost aggressive; AC, 2026-12-04T21:49:11Z.

## ryzen-9-8945hs -- native, 1 thread, class medium

| | |
|---|---|
| CPU | AMD Ryzen 9 8945HS w/ Radeon 780M Graphics (x86_64, 16 logical cores) |
| OS | Windows 10.0.26300 (26H2) |
| compiler | MSVC 19.52.37029 |
| build | `/DWIN32 /D_WINDOWS /EHsc /O2 /Ob2 /DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 77.2 GFLOP/s, f32 126.4 GFLOP/s |
| ... hardware, AVX-512F | f64 77.2, f32 126.4 GFLOP/s |
| ... this build, scalar | f64 1.9, f32 1.9 GFLOP/s |
| bandwidth | read 36.4, update 47.9, triad 37.3 GB/s (ceiling 47.9) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 22% | 106% | 0 |
| blas2 | 10 | 50% | 85% | 0 |
| blas3 | 10 | 11% | 21% | 0 |
| factor | 12 | 3% | 4% | 0 |
| eigen | 10 | 3% | 9% | 0 |
| elementwise | 5 | 7% | 11% | 0 |
| sparse | 6 | 23% | 61% | 0 |
| direct | 19 | 1% | 18% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 12 | 3% | 13% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 29% | 33% | 0 |
| mg | 1 | 30% | 30% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 11% | 20% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 12.370 ms | 1.36 | 10.85 | 23% | ok |
| blas1 | dot | f32 | n=8388608 | 11.806 ms | 1.42 | 5.68 | 12% | ok |
| blas1 | axpy | f64 | n=8388608 | 14.554 ms | 1.15 | 13.83 | 29% | ok |
| blas1 | axpy | f32 | n=8388608 | 12.856 ms | 1.31 | 7.83 | 16% | ok |
| blas1 | scale | f64 | n=8388608 | 2.648 ms | 3.17 | 50.68 | 106% | ok |
| blas1 | two_norm | f64 | n=8388608 | 12.298 ms | 1.36 | 5.46 | 11% | ok |
| blas1 | one_norm | f64 | n=8388608 | 6.449 ms | 1.30 | 10.41 | 22% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 6.454 ms | 1.30 | 10.40 | 22% | ok |
| blas1 | sum | f64 | n=8388608 | 6.442 ms | 1.30 | 10.42 | 22% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 102.173 ms | 1.81 | 1.31 | 3% | ok |
| blas2 | gemv | f64 | n=4096 | 3.304 ms | 10.16 | 40.65 | 85% | ok |
| blas2 | gemv | f32 | n=4096 | 2.821 ms | 11.90 | 23.80 | 50% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 7.591 ms | 4.42 | 17.69 | 37% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 2.482 ms | 13.52 | 27.05 | 56% | ok |
| blas2 | symv | f64 | n=4096 | 3.422 ms | 9.81 | 19.63 | 41% | ok |
| blas2 | trmv | f64 | n=4096 | 1.942 ms | 8.64 | 34.60 | 72% | ok |
| blas2 | trmv | f32 | n=4096 | 1.779 ms | 9.43 | 18.88 | 39% | ok |
| blas2 | trsv | f64 | n=4096 | 1.930 ms | 8.69 | 34.81 | 73% | ok |
| blas2 | trsv | f32 | n=4096 | 1.793 ms | 9.36 | 18.73 | 39% | ok |
| blas2 | ger | f64 | n=4096 | 16.361 ms | 2.05 | 16.41 | 34% | ok |
| blas3 | gemm | f64 | 512x512x512 | 19.426 ms | 13.82 | 0.32 | 18% | ok |
| blas3 | gemm | f32 | 512x512x512 | 9.944 ms | 27.00 | 0.32 | 21% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 14.708 ms | 9.13 | 0.43 | 12% | ok |
| blas3 | symm | f64 | 512x512x512 | 19.521 ms | 13.75 | 0.32 | 18% | ok |
| blas3 | syrk | f64 | 512x512x512 | 17.994 ms | 7.46 | 0.23 | 10% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 31.322 ms | 8.57 | 0.20 | 11% | ok |
| blas3 | trmm | f64 | 512x512x512 | 31.004 ms | 4.33 | 0.17 | 6% | ok |
| blas3 | trsm | f64 | 512x512x512 | 35.408 ms | 3.79 | 0.15 | 5% | ok |
| blas3 | trsm | f32 | 512x512x512 | 32.316 ms | 4.15 | 0.08 | 3% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 10.176 ms | 0.52 | 4.17 | 9% | ok |
| factor | lu | f64 | 512x512 | 40.446 ms | 2.21 | 0.10 | 3% | ok |
| factor | lu | f32 | 512x512 | 38.284 ms | 2.34 | 0.05 | 2% | ok |
| factor | cholesky | f64 | 512x512 | 14.349 ms | 3.12 | 0.29 | 4% | ok |
| factor | cholesky | f32 | 512x512 | 14.151 ms | 3.16 | 0.15 | 3% | ok |
| factor | ldlt | f64 | 512x512 | 14.579 ms | 3.07 | 0.29 | 4% | ok |
| factor | ldlt_bk | f64 | 512x512 | 13.135 ms | 3.41 | 0.32 | 4% | ok |
| factor | qr | f64 | 512x512 | 819.783 ms | 0.22 | 0.01 | 0% | ok |
| factor | lq | f64 | 512x512 | 82.470 ms | 2.17 | 0.05 | 3% | ok |
| factor | hessenberg | f64 | 512x512 | 937.434 ms | 0.48 | 0.00 | 1% | ok |
| factor | householder | f64 | 512x512 | 4.901 ms | 0.21 | 0.86 | 2%\* | ok |
| factor | inv | f64 | 512x512 | 111.463 ms | 2.41 | 0.04 | 3% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 42.275 ms | 2.12 | 0.10 | 3% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 48.806 ms | 0.46 | 0.02 | 1% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 164.697 ms | 0.92 | 0.01 | 1% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 613.776 ms | 0.25 | 0.00 | 0% | ok |
| eigen | eigenvalue | f64 | 256x256 | 75.267 ms | 2.23 | 0.01 | 3% | ok |
| eigen | schur | f64 | 256x256 | 144.501 ms | 2.90 | 0.01 | 4% | ok |
| eigen | svd | f64 | 256x256 | 150.582 ms | 2.45 | 0.01 | 3% | ok |
| eigen | expm | f64 | 256x256 | 37.260 ms | 6.75 | 0.03 | 9% | ok |
| eigen | sqrtm | f64 | 256x256 | 158.821 ms | 3.17 | 0.01 | 4% | ok |
| eigen | logm | f64 | 256x256 | 296.290 ms | 1.98 | 0.00 | 3% | ok |
| eigen | sylvester | f64 | 256x256 | 330.863 ms | 3.04 | 0.00 | 4% | ok |
| elementwise | exp | f64 | n=8388608 | 37.767 ms | 0.22 | 3.55 | 7% | ok |
| elementwise | log | f64 | n=8388608 | 51.216 ms | 0.16 | 2.62 | 5% | ok |
| elementwise | sin | f64 | n=8388608 | 47.285 ms | 0.18 | 2.84 | 6% | ok |
| elementwise | sqrt | f64 | n=8388608 | 25.528 ms | 0.33 | 5.26 | 11% | ok |
| elementwise | erf | f64 | n=8388608 | 37.789 ms | 0.22 | 3.55 | 7% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.934 ms | 2.80 | 29.16 | 61% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 1.851 ms | 1.41 | 14.71 | 31% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 8.114 ms | 5.16 | 10.85 | 23% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 19.187 ms | 0.17 | 0.60 | 1%\* | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 708.182 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 2.157 ms | 0.93 | 7.72 | 16%\* | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 23.580 ms | 0.47 | 0.03 | 1% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 38.405 ms | 0.29 | 0.02 | 0% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 18.825 ms | 0.59 | 0.04 | 1% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 65.107 ms | 0.34 | 0.01 | 0% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 69.199 ms | 0.32 | 0.01 | 0% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 29.961 ms | 0.75 | 0.02 | 1% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 44.635 ms | 0.04 | 0.00 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 4.711 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 6.940 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 75.412 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.243 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 18.304 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 3.610 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 17.595 ms | 0.64 | 0.04 | 1% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.365 ms | 2.07 | 8.28 | 17%\* | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 8.079 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 6.890 ms | 1.62 | 0.11 | 2% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.346 ms | 2.19 | 8.75 | 18%\* | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 4.064 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 58.783 ms | 0.38 | 0.01 | 0% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 1.323 ms | 0.57 | 2.29 | 5%\* | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 5.910 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 58.610 ms | 0.38 | 0.01 | 0% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 1.329 ms | 0.57 | 2.28 | 5%\* | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 6.976 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 342.768 ms | 0.90 | 0.00 | 1% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 2.203 ms | 1.53 | 6.12 | 13%\* | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 17.146 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 88.989 ms | 3.47 | 0.01 | 4% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 2.292 ms | 1.47 | 5.88 | 12%\* | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.593 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1139.307 ms | 0.54 | 0.00 | 1% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 11.311 ms | 0.30 | 1.19 | 2%\* | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 10.503 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 613.841 ms | 1.01 | 0.00 | 1% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 11.236 ms | 0.30 | 1.20 | 3%\* | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 49.788 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 73.722 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 40.320 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 21.350 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 27.788 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 22.557 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 69.633 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 43.873 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 25.235 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 33.270 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 31.712 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 33.055 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 42.827 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.059 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 2.931 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 27.389 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 2.239 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 2.131 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.039 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.811 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 1.857 ms | 1.41 | 15.79 | 33% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.106 ms | 1.24 | 13.93 | 29% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.231 ms | 1.17 | 13.14 | 27% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 20.159 ms | 1.91 | 14.42 | 30% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 41.286 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 41.366 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 66.679 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 9.830 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 12.330 ms | 1.36 | 5.44 | 11% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 36.860 ms | 7.28 | 0.11 | 9% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 1.869 ms | 8.98 | 9.54 | 20% | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 4.723 ms | 3.55 | 14.21 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 3.218 ms | 5.21 | 10.43 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.728 ms | 9.71 | 9.71 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.728 ms | 9.71 | 9.71 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 10.026 ms | 26.77 | 0.31 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 38.707 ms | 6.93 | 0.05 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 34.632 ms | 7.75 | 0.05 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 34.622 ms | 7.75 | 0.05 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 34.636 ms | 7.75 | 0.05 | n/a | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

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

## ryzen-9-8945hs -- native-fast, 1 thread, class medium

| | |
|---|---|
| CPU | AMD Ryzen 9 8945HS w/ Radeon 780M Graphics (x86_64, 16 logical cores) |
| OS | Windows 10.0.26300 (26H2) |
| compiler | MSVC 19.52.37029 |
| build | `/DWIN32 /D_WINDOWS /EHsc /O2 /Ob2 /DNDEBUG`, SIMD SSE2 |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 63.2 GFLOP/s, f32 126.2 GFLOP/s |
| ... hardware, AVX-512F | f64 63.2, f32 126.2 GFLOP/s |
| ... this build, SSE2 | f64 40.8, f32 81.5 GFLOP/s |
| bandwidth | read 45.7, update 52.1, triad 37.8 GB/s (ceiling 52.1) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 106% | 116% | 0 |
| blas2 | 10 | 64% | 74% | 0 |
| blas3 | 10 | 23% | 31% | 0 |
| factor | 12 | 3% | 6% | 0 |
| eigen | 10 | 4% | 12% | 0 |
| elementwise | 5 | 7% | 10% | 0 |
| sparse | 6 | 21% | 56% | 0 |
| direct | 19 | 1% | 17% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 12 | 2% | 12% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 29% | 32% | 0 |
| mg | 1 | 28% | 28% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 59% | 59% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 2.492 ms | 6.73 | 53.85 | 103% | ok |
| blas1 | dot | f32 | n=8388608 | 1.220 ms | 13.75 | 55.02 | 106% | ok |
| blas1 | axpy | f64 | n=8388608 | 3.512 ms | 4.78 | 57.32 | 110% | ok |
| blas1 | axpy | f32 | n=8388608 | 1.673 ms | 10.03 | 60.18 | 116% | ok |
| blas1 | scale | f64 | n=8388608 | 2.320 ms | 3.62 | 57.86 | 111% | ok |
| blas1 | two_norm | f64 | n=8388608 | 1.177 ms | 14.26 | 57.02 | 109% | ok |
| blas1 | one_norm | f64 | n=8388608 | 6.394 ms | 1.31 | 10.50 | 20% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 6.408 ms | 1.31 | 10.47 | 20% | ok |
| blas1 | sum | f64 | n=8388608 | 6.403 ms | 1.31 | 10.48 | 20% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 101.328 ms | 1.82 | 1.32 | 3% | ok |
| blas2 | gemv | f64 | n=4096 | 3.498 ms | 9.59 | 38.39 | 74% | ok |
| blas2 | gemv | f32 | n=4096 | 1.817 ms | 18.47 | 36.96 | 71% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 4.166 ms | 8.05 | 32.23 | 62% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 2.291 ms | 14.64 | 29.30 | 56% | ok |
| blas2 | symv | f64 | n=4096 | 3.359 ms | 9.99 | 20.00 | 38% | ok |
| blas2 | trmv | f64 | n=4096 | 2.019 ms | 8.31 | 33.27 | 64% | ok |
| blas2 | trmv | f32 | n=4096 | 0.991 ms | 16.94 | 33.91 | 65% | ok |
| blas2 | trsv | f64 | n=4096 | 2.017 ms | 8.32 | 33.30 | 64% | ok |
| blas2 | trsv | f32 | n=4096 | 1.171 ms | 14.33 | 28.69 | 55% | ok |
| blas2 | ger | f64 | n=4096 | 16.245 ms | 2.07 | 16.53 | 32% | ok |
| blas3 | gemm | f64 | 512x512x512 | 13.824 ms | 19.42 | 0.46 | 31% | ok |
| blas3 | gemm | f32 | 512x512x512 | 6.929 ms | 38.74 | 0.45 | 31% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 9.245 ms | 14.52 | 0.68 | 23% | ok |
| blas3 | symm | f64 | 512x512x512 | 15.024 ms | 17.87 | 0.42 | 28% | ok |
| blas3 | syrk | f64 | 512x512x512 | 9.209 ms | 14.58 | 0.46 | 23% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 17.874 ms | 15.02 | 0.35 | 24% | ok |
| blas3 | trmm | f64 | 512x512x512 | 12.284 ms | 10.93 | 0.43 | 17% | ok |
| blas3 | trsm | f64 | 512x512x512 | 12.047 ms | 11.14 | 0.44 | 18% | ok |
| blas3 | trsm | f32 | 512x512x512 | 8.361 ms | 16.05 | 0.31 | 13% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 10.560 ms | 0.50 | 4.02 | 8% | ok |
| factor | lu | f64 | 512x512 | 40.130 ms | 2.23 | 0.10 | 4% | ok |
| factor | lu | f32 | 512x512 | 38.523 ms | 2.32 | 0.05 | 2% | ok |
| factor | cholesky | f64 | 512x512 | 14.304 ms | 3.13 | 0.29 | 5% | ok |
| factor | cholesky | f32 | 512x512 | 13.710 ms | 3.26 | 0.15 | 3% | ok |
| factor | ldlt | f64 | 512x512 | 14.434 ms | 3.10 | 0.29 | 5% | ok |
| factor | ldlt_bk | f64 | 512x512 | 12.731 ms | 3.51 | 0.33 | 6% | ok |
| factor | qr | f64 | 512x512 | 822.618 ms | 0.22 | 0.01 | 0% | ok |
| factor | lq | f64 | 512x512 | 81.251 ms | 2.20 | 0.05 | 3% | ok |
| factor | hessenberg | f64 | 512x512 | 941.373 ms | 0.48 | 0.00 | 1% | ok |
| factor | householder | f64 | 512x512 | 4.940 ms | 0.21 | 0.85 | 2%\* | ok |
| factor | inv | f64 | 512x512 | 110.739 ms | 2.42 | 0.04 | 4% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 42.253 ms | 2.12 | 0.10 | 3% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 49.323 ms | 0.45 | 0.02 | 1% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 163.444 ms | 0.92 | 0.01 | 1% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 622.250 ms | 0.24 | 0.00 | 0% | ok |
| eigen | eigenvalue | f64 | 256x256 | 75.124 ms | 2.23 | 0.01 | 4% | ok |
| eigen | schur | f64 | 256x256 | 143.557 ms | 2.92 | 0.01 | 5% | ok |
| eigen | svd | f64 | 256x256 | 149.844 ms | 2.46 | 0.01 | 4% | ok |
| eigen | expm | f64 | 256x256 | 32.309 ms | 7.79 | 0.03 | 12% | ok |
| eigen | sqrtm | f64 | 256x256 | 162.753 ms | 3.09 | 0.01 | 5% | ok |
| eigen | logm | f64 | 256x256 | 288.062 ms | 2.04 | 0.00 | 3% | ok |
| eigen | sylvester | f64 | 256x256 | 330.265 ms | 3.05 | 0.00 | 5% | ok |
| elementwise | exp | f64 | n=8388608 | 32.624 ms | 0.26 | 4.11 | 8% | ok |
| elementwise | log | f64 | n=8388608 | 51.051 ms | 0.16 | 2.63 | 5% | ok |
| elementwise | sin | f64 | n=8388608 | 47.228 ms | 0.18 | 2.84 | 5% | ok |
| elementwise | sqrt | f64 | n=8388608 | 25.624 ms | 0.33 | 5.24 | 10% | ok |
| elementwise | erf | f64 | n=8388608 | 37.759 ms | 0.22 | 3.55 | 7% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.933 ms | 2.80 | 29.17 | 56% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 1.565 ms | 1.67 | 17.40 | 33% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 7.991 ms | 5.24 | 11.02 | 21% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 19.407 ms | 0.17 | 0.59 | 1%\* | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 743.169 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.903 ms | 1.05 | 8.75 | 17%\* | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 23.000 ms | 0.49 | 0.03 | 1% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 37.843 ms | 0.30 | 0.02 | 0% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 17.151 ms | 0.65 | 0.04 | 1% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 64.149 ms | 0.35 | 0.01 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 69.094 ms | 0.32 | 0.01 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 29.890 ms | 0.75 | 0.02 | 1% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 43.136 ms | 0.04 | 0.00 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 4.560 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 6.939 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 75.419 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.246 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 17.585 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 3.637 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 17.556 ms | 0.64 | 0.04 | 1% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.365 ms | 2.07 | 8.28 | 16%\* | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 8.129 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 6.898 ms | 1.62 | 0.11 | 3% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.346 ms | 2.18 | 8.73 | 17%\* | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 4.046 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 56.805 ms | 0.39 | 0.01 | 1% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 1.356 ms | 0.56 | 2.23 | 4%\* | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 5.916 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 59.601 ms | 0.38 | 0.01 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 1.344 ms | 0.56 | 2.25 | 4%\* | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 6.989 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 353.023 ms | 0.87 | 0.00 | 1% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 2.241 ms | 1.50 | 6.01 | 12%\* | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 17.122 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 84.250 ms | 3.66 | 0.01 | 6% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 2.270 ms | 1.48 | 5.94 | 11%\* | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.474 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1116.445 ms | 0.55 | 0.00 | 1% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 11.210 ms | 0.30 | 1.20 | 2%\* | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 10.427 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 620.631 ms | 0.99 | 0.00 | 2% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 11.474 ms | 0.29 | 1.17 | 2%\* | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 41.503 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 59.220 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 36.273 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 17.199 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 22.787 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 20.097 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 44.160 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 37.337 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 22.220 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 23.729 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 22.339 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 22.437 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 27.372 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.055 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 2.917 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 28.778 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 2.216 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 2.131 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.036 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.800 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 1.764 ms | 1.48 | 16.63 | 32% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.913 ms | 1.37 | 15.33 | 29% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.254 ms | 1.16 | 13.01 | 25% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 19.841 ms | 1.94 | 14.65 | 28% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 40.715 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 41.100 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 67.376 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 8.138 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 2.171 ms | 7.73 | 30.91 | 59% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 19.361 ms | 13.86 | 0.22 | 22% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.577 ms | 29.09 | 30.90 | 59% | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.482 ms | 11.32 | 45.27 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.595 ms | 28.22 | 56.43 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.431 ms | 38.94 | 38.94 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.386 ms | 43.49 | 43.49 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 18.965 ms | 14.15 | 0.17 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 22.001 ms | 12.20 | 0.10 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 22.507 ms | 11.93 | 0.07 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 4.587 ms | 58.52 | 0.34 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 4.555 ms | 58.93 | 0.35 | n/a | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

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

## ryzen-9-8945hs -- blas, 1 thread, class medium

| | |
|---|---|
| CPU | AMD Ryzen 9 8945HS w/ Radeon 780M Graphics (x86_64, 16 logical cores) |
| OS | Windows 10.0.26300 (26H2) |
| compiler | MSVC 19.52.37029 |
| build | `/DWIN32 /D_WINDOWS /EHsc /O2 /Ob2 /DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 77.7 GFLOP/s, f32 126.5 GFLOP/s |
| ... hardware, AVX-512F | f64 77.7, f32 126.5 GFLOP/s |
| ... this build, scalar | f64 1.9, f32 1.9 GFLOP/s |
| bandwidth | read 36.9, update 51.8, triad 38.3 GB/s (ceiling 51.8) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 20% | 99% | 0 |
| blas2 | 10 | 71% | 87% | 0 |
| blas3 | 10 | 65% | 89% | 0 |
| factor | 12 | 18% | 33% | 0 |
| eigen | 10 | 14% | 43% | 0 |
| elementwise | 5 | 6% | 10% | 0 |
| sparse | 6 | 21% | 57% | 0 |
| direct | 19 | 1% | 17% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 12 | 2% | 12% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 27% | 34% | 0 |
| mg | 1 | 28% | 28% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 11% | 20% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 12.272 ms | 1.37 | 10.94 | 21% | ok |
| blas1 | dot | f32 | n=8388608 | 12.237 ms | 1.37 | 5.48 | 11% | ok |
| blas1 | axpy | f64 | n=8388608 | 12.884 ms | 1.30 | 15.63 | 30% | ok |
| blas1 | axpy | f32 | n=8388608 | 12.797 ms | 1.31 | 7.87 | 15% | ok |
| blas1 | scale | f64 | n=8388608 | 2.631 ms | 3.19 | 51.01 | 99% | ok |
| blas1 | two_norm | f64 | n=8388608 | 11.703 ms | 1.43 | 5.73 | 11% | ok |
| blas1 | one_norm | f64 | n=8388608 | 6.414 ms | 1.31 | 10.46 | 20% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 6.458 ms | 1.30 | 10.39 | 20% | ok |
| blas1 | sum | f64 | n=8388608 | 6.408 ms | 1.31 | 10.47 | 20% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 101.648 ms | 1.82 | 1.32 | 3% | ok |
| blas2 | gemv | f64 | n=4096 | 3.650 ms | 9.19 | 36.79 | 71% | ok |
| blas2 | gemv | f32 | n=4096 | 1.488 ms | 22.55 | 45.13 | 87% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 3.558 ms | 9.43 | 37.74 | 73% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 1.559 ms | 21.53 | 43.08 | 83% | ok |
| blas2 | symv | f64 | n=4096 | 2.008 ms | 16.71 | 33.46 | 65% | ok |
| blas2 | trmv | f64 | n=4096 | 1.865 ms | 9.00 | 36.02 | 70% | ok |
| blas2 | trmv | f32 | n=4096 | 0.949 ms | 17.68 | 35.40 | 68% | ok |
| blas2 | trsv | f64 | n=4096 | 1.816 ms | 9.24 | 36.99 | 71% | ok |
| blas2 | trsv | f32 | n=4096 | 0.942 ms | 17.81 | 35.65 | 69% | ok |
| blas2 | ger | f64 | n=4096 | 6.618 ms | 5.07 | 40.57 | 78% | ok |
| blas3 | gemm | f64 | 512x512x512 | 4.572 ms | 58.72 | 1.38 | 76% | ok |
| blas3 | gemm | f32 | 512x512x512 | 2.375 ms | 113.02 | 1.32 | 89% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 3.435 ms | 39.07 | 1.83 | 50% | ok |
| blas3 | symm | f64 | 512x512x512 | 4.765 ms | 56.34 | 1.32 | 73% | ok |
| blas3 | syrk | f64 | 512x512x512 | 3.711 ms | 36.17 | 1.13 | 47% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 6.081 ms | 44.14 | 1.03 | 57% | ok |
| blas3 | trmm | f64 | 512x512x512 | 2.363 ms | 56.79 | 2.22 | 73% | ok |
| blas3 | trsm | f64 | 512x512x512 | 3.497 ms | 38.38 | 1.50 | 49% | ok |
| blas3 | trsm | f32 | 512x512x512 | 1.642 ms | 81.73 | 1.60 | 65% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 10.232 ms | 0.52 | 4.15 | 8% | ok |
| factor | lu | f64 | 512x512 | 4.070 ms | 21.98 | 1.03 | 28% | ok |
| factor | lu | f32 | 512x512 | 2.335 ms | 38.32 | 0.90 | 30% | ok |
| factor | cholesky | f64 | 512x512 | 1.723 ms | 25.97 | 2.43 | 33% | ok |
| factor | cholesky | f32 | 512x512 | 1.081 ms | 41.37 | 1.94 | 33% | ok |
| factor | ldlt | f64 | 512x512 | 14.766 ms | 3.03 | 0.28 | 4% | ok |
| factor | ldlt_bk | f64 | 512x512 | 12.443 ms | 3.60 | 0.34 | 5% | ok |
| factor | qr | f64 | 512x512 | 10.440 ms | 17.14 | 0.40 | 22% | ok |
| factor | lq | f64 | 512x512 | 82.125 ms | 2.18 | 0.05 | 3% | ok |
| factor | hessenberg | f64 | 512x512 | 947.745 ms | 0.47 | 0.00 | 1% | ok |
| factor | householder | f64 | 512x512 | 4.895 ms | 0.21 | 0.86 | 2%\* | ok |
| factor | inv | f64 | 512x512 | 73.887 ms | 3.63 | 0.06 | 5% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 6.390 ms | 14.00 | 0.66 | 18% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 2.149 ms | 10.41 | 0.49 | 13% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 168.832 ms | 0.89 | 0.01 | 1% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 637.279 ms | 0.24 | 0.00 | 0% | ok |
| eigen | eigenvalue | f64 | 256x256 | 21.381 ms | 7.85 | 0.05 | 10% | ok |
| eigen | schur | f64 | 256x256 | 27.341 ms | 15.34 | 0.04 | 20% | ok |
| eigen | svd | f64 | 256x256 | 10.961 ms | 33.67 | 0.10 | 43% | ok |
| eigen | expm | f64 | 256x256 | 19.306 ms | 13.03 | 0.05 | 17% | ok |
| eigen | sqrtm | f64 | 256x256 | 34.799 ms | 14.46 | 0.03 | 19% | ok |
| eigen | logm | f64 | 256x256 | 143.019 ms | 4.11 | 0.01 | 5% | ok |
| eigen | sylvester | f64 | 256x256 | 92.052 ms | 10.94 | 0.02 | 14% | ok |
| elementwise | exp | f64 | n=8388608 | 32.596 ms | 0.26 | 4.12 | 8% | ok |
| elementwise | log | f64 | n=8388608 | 52.118 ms | 0.16 | 2.58 | 5% | ok |
| elementwise | sin | f64 | n=8388608 | 47.064 ms | 0.18 | 2.85 | 6% | ok |
| elementwise | sqrt | f64 | n=8388608 | 25.669 ms | 0.33 | 5.23 | 10% | ok |
| elementwise | erf | f64 | n=8388608 | 41.688 ms | 0.20 | 3.22 | 6% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.915 ms | 2.86 | 29.74 | 57% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 1.548 ms | 1.69 | 17.59 | 34% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 8.092 ms | 5.18 | 10.88 | 21% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 19.051 ms | 0.17 | 0.60 | 1%\* | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 697.208 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.912 ms | 1.05 | 8.71 | 17%\* | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 23.526 ms | 0.48 | 0.03 | 1% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 35.618 ms | 0.31 | 0.02 | 0% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 17.112 ms | 0.65 | 0.04 | 1% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 64.685 ms | 0.35 | 0.01 | 0% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 68.955 ms | 0.32 | 0.01 | 0% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 29.848 ms | 0.75 | 0.02 | 1% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 43.409 ms | 0.04 | 0.00 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 4.539 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 7.001 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 77.114 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.239 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 17.809 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 3.646 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 17.526 ms | 0.64 | 0.04 | 1% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.370 ms | 2.05 | 8.18 | 16%\* | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 8.041 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 6.953 ms | 1.61 | 0.11 | 2% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.351 ms | 2.15 | 8.61 | 17%\* | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 4.030 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 57.418 ms | 0.39 | 0.01 | 1% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 1.238 ms | 0.61 | 2.44 | 5%\* | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 5.890 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 59.152 ms | 0.38 | 0.01 | 0% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 1.296 ms | 0.58 | 2.33 | 5%\* | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 6.992 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 343.272 ms | 0.90 | 0.00 | 1% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 2.216 ms | 1.52 | 6.08 | 12%\* | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 17.003 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 84.680 ms | 3.64 | 0.01 | 5% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 2.260 ms | 1.49 | 5.96 | 12%\* | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.439 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1146.451 ms | 0.54 | 0.00 | 1% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 11.283 ms | 0.30 | 1.19 | 2%\* | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 10.580 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 628.495 ms | 0.98 | 0.00 | 1% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 11.092 ms | 0.30 | 1.21 | 2%\* | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 49.457 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 75.124 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 39.767 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 21.229 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 27.657 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 22.446 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 69.248 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 43.923 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 25.069 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 32.906 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 31.065 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 32.502 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 42.351 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.054 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 2.920 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 27.302 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 2.235 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 2.165 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.035 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.680 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 1.676 ms | 1.56 | 17.50 | 34% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.102 ms | 1.25 | 13.95 | 27% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.241 ms | 1.17 | 13.08 | 25% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 19.899 ms | 1.93 | 14.61 | 28% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 40.742 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 41.121 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 65.841 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 9.743 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 11.740 ms | 1.43 | 5.72 | 11% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 37.413 ms | 7.17 | 0.11 | 9% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 1.718 ms | 9.77 | 10.38 | 20% | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 4.036 ms | 4.16 | 16.63 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 3.226 ms | 5.20 | 10.40 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.727 ms | 9.71 | 9.71 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.727 ms | 9.72 | 9.72 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 10.282 ms | 26.11 | 0.31 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 38.421 ms | 6.99 | 0.05 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 34.587 ms | 7.76 | 0.05 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 34.702 ms | 7.74 | 0.05 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 34.636 ms | 7.75 | 0.05 | n/a | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

Skipped in this build:

- CHOLMOD not found when this build was configured: `direct/ref_cholmod/f64`, `direct/ref_cholmod.analyze/f64`, `direct/ref_cholmod.factor/f64`, `direct/ref_cholmod.solve/f64`, `direct3d/ref_cholmod.analyze/f64`, `direct3d/ref_cholmod.factor/f64`, `direct3d/ref_cholmod.solve/f64`
- MKL PARDISO is loaded only on Linux and macOS: `direct/ref_pardiso_spd/f64`, `direct/ref_pardiso_spd.analyze/f64`, `direct/ref_pardiso_spd.factor/f64`, `direct/ref_pardiso_spd.solve/f64`, `direct/ref_pardiso_lu/f64`, `direct/ref_pardiso_lu.analyze/f64`, `direct/ref_pardiso_lu.factor/f64`, `direct/ref_pardiso_lu.solve/f64`, `direct3d/ref_pardiso_spd.analyze/f64`, `direct3d/ref_pardiso_spd.factor/f64`, `direct3d/ref_pardiso_spd.solve/f64`, `direct3d/ref_pardiso_lu.analyze/f64`, `direct3d/ref_pardiso_lu.factor/f64`, `direct3d/ref_pardiso_lu.solve/f64`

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

