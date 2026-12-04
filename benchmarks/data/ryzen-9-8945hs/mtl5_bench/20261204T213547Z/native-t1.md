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

