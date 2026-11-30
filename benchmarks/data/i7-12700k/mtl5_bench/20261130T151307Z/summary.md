# mtl5_bench platform characterization

Class `medium`, variants native native-fast blas, threads 1,8, CPUs 0,2,4,6,8,10,12,14, clock policy governor performance on the P-cores, turbo on; performance 800-4900 MHz on cpus 0,2,8,10,12,14; performance 800-5000 MHz on cpus 4,6, 2026-11-30T15:25:35Z.

## i7-12700k -- native, 1 thread, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `1f917b44ed3e` |
| FMA peak (ceiling) | f64 78.3 GFLOP/s, f32 156.6 GFLOP/s |
| ... hardware, AVX2+FMA | f64 78.3, f32 156.6 GFLOP/s |
| ... this build, scalar | f64 1.3, f32 1.3 GFLOP/s |
| bandwidth | read 33.1, update 38.5, triad 32.6 GB/s (ceiling 38.5) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 44% | 98% | 0 |
| blas2 | 10 | 79% | 95% | 0 |
| blas3 | 10 | 17% | 18% | 0 |
| factor | 12 | 8% | 19% | 0 |
| eigen | 10 | 6% | 12% | 0 |
| elementwise | 5 | 8% | 12% | 0 |
| sparse | 6 | 49% | 94% | 0 |
| direct | 19 | 1% | 31% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 12 | 5% | 24% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 62% | 77% | 0 |
| mg | 1 | 57% | 57% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 35% | 83% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 5.617 ms | 2.99 | 23.89 | 62% | ok |
| blas1 | dot | f32 | n=8388608 | 4.245 ms | 3.95 | 15.81 | 41% | ok |
| blas1 | axpy | f64 | n=8388608 | 6.313 ms | 2.66 | 31.89 | 83% | ok |
| blas1 | axpy | f32 | n=8388608 | 4.934 ms | 3.40 | 20.40 | 53% | ok |
| blas1 | scale | f64 | n=8388608 | 3.570 ms | 2.35 | 37.60 | 98% | ok |
| blas1 | two_norm | f64 | n=8388608 | 4.875 ms | 3.44 | 13.77 | 36% | ok |
| blas1 | one_norm | f64 | n=8388608 | 4.018 ms | 2.09 | 16.70 | 43% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 7.036 ms | 1.19 | 9.54 | 25% | ok |
| blas1 | sum | f64 | n=8388608 | 3.986 ms | 2.10 | 16.84 | 44% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 76.629 ms | 2.41 | 1.75 | 5% | ok |
| blas2 | gemv | f64 | n=4096 | 3.653 ms | 9.19 | 36.76 | 95% | ok |
| blas2 | gemv | f32 | n=4096 | 2.742 ms | 12.24 | 24.48 | 64% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 4.760 ms | 7.05 | 28.21 | 73% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 2.208 ms | 15.20 | 30.41 | 79% | ok |
| blas2 | symv | f64 | n=4096 | 3.206 ms | 10.46 | 20.95 | 54% | ok |
| blas2 | trmv | f64 | n=4096 | 2.021 ms | 8.30 | 33.23 | 86% | ok |
| blas2 | trmv | f32 | n=4096 | 1.421 ms | 11.81 | 23.64 | 61% | ok |
| blas2 | trsv | f64 | n=4096 | 1.985 ms | 8.45 | 33.85 | 88% | ok |
| blas2 | trsv | f32 | n=4096 | 1.388 ms | 12.09 | 24.20 | 63% | ok |
| blas2 | ger | f64 | n=4096 | 7.701 ms | 4.36 | 34.87 | 90% | ok |
| blas3 | gemm | f64 | 512x512x512 | 19.824 ms | 13.54 | 0.32 | 17% | ok |
| blas3 | gemm | f32 | 512x512x512 | 9.856 ms | 27.24 | 0.32 | 17% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 12.607 ms | 10.65 | 0.50 | 14% | ok |
| blas3 | symm | f64 | 512x512x512 | 19.635 ms | 13.67 | 0.32 | 17% | ok |
| blas3 | syrk | f64 | 512x512x512 | 13.751 ms | 9.76 | 0.31 | 12% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 24.150 ms | 11.12 | 0.26 | 14% | ok |
| blas3 | trmm | f64 | 512x512x512 | 9.453 ms | 14.20 | 0.55 | 18% | ok |
| blas3 | trsm | f64 | 512x512x512 | 9.587 ms | 14.00 | 0.55 | 18% | ok |
| blas3 | trsm | f32 | 512x512x512 | 5.256 ms | 25.53 | 0.50 | 16% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 13.149 ms | 0.40 | 3.23 | 8% | ok |
| factor | lu | f64 | 512x512 | 11.520 ms | 7.77 | 0.36 | 10% | ok |
| factor | lu | f32 | 512x512 | 4.726 ms | 18.93 | 0.44 | 12% | ok |
| factor | cholesky | f64 | 512x512 | 7.352 ms | 6.09 | 0.57 | 8% | ok |
| factor | cholesky | f32 | 512x512 | 6.595 ms | 6.78 | 0.32 | 4% | ok |
| factor | ldlt | f64 | 512x512 | 7.443 ms | 6.01 | 0.56 | 8% | ok |
| factor | ldlt_bk | f64 | 512x512 | 4.748 ms | 9.42 | 0.88 | 12% | ok |
| factor | qr | f64 | 512x512 | 227.918 ms | 0.79 | 0.02 | 1% | ok |
| factor | lq | f64 | 512x512 | 25.900 ms | 6.91 | 0.16 | 9% | ok |
| factor | hessenberg | f64 | 512x512 | 271.790 ms | 1.65 | 0.02 | 2% | ok |
| factor | householder | f64 | 512x512 | 1.640 ms | 0.64 | 2.56 | 7%\* | ok |
| factor | inv | f64 | 512x512 | 54.318 ms | 4.94 | 0.08 | 6% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 6.119 ms | 14.62 | 0.69 | 19% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 17.784 ms | 1.26 | 0.06 | 2% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 58.749 ms | 2.57 | 0.02 | 3% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 755.957 ms | 0.20 | 0.00 | 0% | ok |
| eigen | eigenvalue | f64 | 256x256 | 33.602 ms | 4.99 | 0.03 | 6% | ok |
| eigen | schur | f64 | 256x256 | 82.739 ms | 5.07 | 0.01 | 6% | ok |
| eigen | svd | f64 | 256x256 | 110.068 ms | 3.35 | 0.01 | 4% | ok |
| eigen | expm | f64 | 256x256 | 25.755 ms | 9.77 | 0.04 | 12% | ok |
| eigen | sqrtm | f64 | 256x256 | 91.317 ms | 5.51 | 0.01 | 7% | ok |
| eigen | logm | f64 | 256x256 | 147.526 ms | 3.98 | 0.01 | 5% | ok |
| eigen | sylvester | f64 | 256x256 | 188.232 ms | 5.35 | 0.01 | 7% | ok |
| elementwise | exp | f64 | n=8388608 | 39.384 ms | 0.21 | 3.41 | 9% | ok |
| elementwise | log | f64 | n=8388608 | 46.402 ms | 0.18 | 2.89 | 8% | ok |
| elementwise | sin | f64 | n=8388608 | 60.343 ms | 0.14 | 2.22 | 6% | ok |
| elementwise | sqrt | f64 | n=8388608 | 29.004 ms | 0.29 | 4.63 | 12% | ok |
| elementwise | erf | f64 | n=8388608 | 202.356 ms | 0.04 | 0.66 | 2% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.748 ms | 3.50 | 36.39 | 94% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.913 ms | 2.87 | 29.83 | 77% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 4.666 ms | 8.97 | 18.87 | 49% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.834 ms | 0.67 | 2.38 | 6%\* | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 455.400 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.317 ms | 1.52 | 12.64 | 33%\* | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 14.893 ms | 0.75 | 0.05 | 1% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.990 ms | 0.45 | 0.03 | 1% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 8.400 ms | 1.33 | 0.09 | 2% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 40.268 ms | 0.56 | 0.02 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 44.080 ms | 0.51 | 0.02 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 16.523 ms | 1.35 | 0.04 | 2% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 25.005 ms | 0.08 | 0.01 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.357 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.983 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 58.209 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.185 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 15.219 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.085 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.626 ms | 0.89 | 0.06 | 1% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.249 ms | 3.03 | 12.13 | 31%\* | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.065 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.059 ms | 2.76 | 0.18 | 4% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.250 ms | 3.02 | 12.10 | 31%\* | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.081 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 35.770 ms | 0.63 | 0.02 | 1% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.636 ms | 1.19 | 4.76 | 12%\* | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.440 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 38.323 ms | 0.58 | 0.02 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.634 ms | 1.19 | 4.77 | 12%\* | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 4.923 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 203.968 ms | 1.51 | 0.00 | 2% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.443 ms | 2.33 | 9.34 | 24%\* | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 9.639 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 60.206 ms | 5.13 | 0.01 | 7% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.467 ms | 2.30 | 9.19 | 24%\* | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.866 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 552.714 ms | 1.12 | 0.00 | 1% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.506 ms | 0.45 | 1.80 | 5%\* | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.245 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 453.458 ms | 1.36 | 0.00 | 2% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.545 ms | 0.45 | 1.79 | 5%\* | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 31.333 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 34.743 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 22.990 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 12.590 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 15.101 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 14.091 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 27.570 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 25.318 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 14.304 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 18.171 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 16.648 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 16.249 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 19.189 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.041 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 1.555 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 11.357 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 1.092 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 1.026 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.027 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.705 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.990 ms | 2.64 | 29.62 | 77% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.221 ms | 2.14 | 24.02 | 62% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.563 ms | 1.67 | 18.76 | 49% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.298 ms | 2.89 | 21.86 | 57% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 29.859 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 30.712 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 33.182 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 4.971 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 4.907 ms | 3.42 | 13.68 | 35% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 38.983 ms | 6.89 | 0.11 | 9% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.556 ms | 30.18 | 32.07 | 83%\* | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.305 ms | 7.28 | 29.12 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.997 ms | 16.83 | 33.67 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.722 ms | 9.74 | 9.74 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.722 ms | 9.74 | 9.74 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 17.428 ms | 15.40 | 0.18 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 20.808 ms | 12.90 | 0.10 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 10.226 ms | 26.25 | 0.15 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 10.231 ms | 26.24 | 0.15 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 26.881 ms | 9.99 | 0.06 | n/a | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

## i7-12700k -- native, 8 threads, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `1f917b44ed3e` |
| FMA peak (ceiling) | f64 600.8 GFLOP/s, f32 1201.5 GFLOP/s |
| ... hardware, AVX2+FMA | f64 600.8, f32 1201.5 GFLOP/s |
| ... this build, scalar | f64 10.0, f32 10.0 GFLOP/s |
| bandwidth | read 83.8, update 78.4, triad 77.1 GB/s (ceiling 83.8) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 90% | 123% | 0 | 29% |
| blas2 | 10 | 42% | 138% | 0 | 13% |
| blas3 | 10 | 2% | 17% | 0 | 14% |
| factor | 12 | 2% | 12% | 0 | 16% |
| eigen | 10 | 1% | 4% | 0 | 13% |
| elementwise | 5 | 4% | 6% | 0 | 13% |
| sparse | 6 | 36% | 290% | 0 | 13% |
| direct | 19 | 0% | 14% | 0 | 13% |
| ordering | 5 | n/a | n/a | 0 | 13% |
| direct3d | 12 | 2% | 10% | 0 | 13% |
| krylov | 13 | n/a | n/a | 0 | 13% |
| pc | 7 | n/a | n/a | 0 | 13% |
| smoother | 3 | 29% | 36% | 0 | 13% |
| mg | 1 | 26% | 26% | 0 | 12% |
| sparse_eig | 4 | n/a | n/a | 0 | 13% |
| mixed | 3 | 17% | 39% | 0 | 13% |
| integer | 9 | n/a | n/a | 0 | 92% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 1.392 ms | 12.06 | 96.45 | 115% | ok | 4.0x (50%) |
| blas1 | dot | f32 | n=8388608 | 0.652 ms | 25.72 | 102.89 | 123% | ok | 6.5x (81%) |
| blas1 | axpy | f64 | n=8388608 | 2.711 ms | 6.19 | 74.27 | 89% | ok | 2.3x (29%) |
| blas1 | axpy | f32 | n=8388608 | 1.340 ms | 12.52 | 75.14 | 90% | ok | 3.7x (46%) |
| blas1 | scale | f64 | n=8388608 | 1.771 ms | 4.74 | 75.77 | 90% | ok | 2.0x (25%) |
| blas1 | two_norm | f64 | n=8388608 | 0.740 ms | 22.66 | 90.63 | 108% | ok | 6.6x (82%) |
| blas1 | one_norm | f64 | n=8388608 | 3.971 ms | 2.11 | 16.90 | 20% | ok | 1.0x (13%) |
| blas1 | infinity_norm | f64 | n=8388608 | 6.934 ms | 1.21 | 9.68 | 12% | ok | 1.0x (13%) |
| blas1 | sum | f64 | n=8388608 | 3.917 ms | 2.14 | 17.13 | 20% | ok | 1.0x (13%) |
| blas1 | dot_k3 | f64 | n=8388608 | 75.522 ms | 2.44 | 1.78 | 2% | ok | 1.0x (13%) |
| blas2 | gemv | f64 | n=4096 | 1.428 ms | 23.51 | 94.07 | 112% | ok | 2.6x (32%) |
| blas2 | gemv | f32 | n=4096 | 0.582 ms | 57.63 | 115.31 | 138% | ok | 4.7x (59%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 1.568 ms | 21.39 | 85.61 | 102% | ok | 3.0x (38%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 0.855 ms | 39.25 | 78.54 | 94% | ok | 2.6x (32%) |
| blas2 | symv | f64 | n=4096 | 3.151 ms | 10.65 | 21.32 | 25% | ok | 1.0x (13%) |
| blas2 | trmv | f64 | n=4096 | 1.997 ms | 8.40 | 33.64 | 40% | ok | 1.0x (13%) |
| blas2 | trmv | f32 | n=4096 | 1.402 ms | 11.97 | 23.96 | 29% | ok | 1.0x (13%) |
| blas2 | trsv | f64 | n=4096 | 1.960 ms | 8.56 | 34.27 | 41% | ok | 1.0x (13%) |
| blas2 | trsv | f32 | n=4096 | 1.370 ms | 12.24 | 24.51 | 29% | ok | 1.0x (13%) |
| blas2 | ger | f64 | n=4096 | 7.672 ms | 4.37 | 35.00 | 42% | ok | 1.0x (13%) |
| blas3 | gemm | f64 | 512x512x512 | 2.583 ms | 103.91 | 2.44 | 17% | ok | 7.7x (96%) |
| blas3 | gemm | f32 | 512x512x512 | 1.344 ms | 199.70 | 2.34 | 17% | ok | 7.3x (92%) |
| blas3 | gemmt | f64 | 512x512x512 | 10.801 ms | 12.43 | 0.58 | 2% | ok | 1.2x (15%) |
| blas3 | symm | f64 | 512x512x512 | 18.929 ms | 14.18 | 0.33 | 2% | ok | 1.0x (13%) |
| blas3 | syrk | f64 | 512x512x512 | 11.865 ms | 11.31 | 0.35 | 2% | ok | 1.2x (14%) |
| blas3 | syr2k | f64 | 512x512x512 | 20.616 ms | 13.02 | 0.31 | 2% | ok | 1.2x (15%) |
| blas3 | trmm | f64 | 512x512x512 | 9.322 ms | 14.40 | 0.56 | 2% | ok | 1.0x (13%) |
| blas3 | trsm | f64 | 512x512x512 | 9.380 ms | 14.31 | 0.56 | 2% | ok | 1.0x (13%) |
| blas3 | trsm | f32 | 512x512x512 | 5.099 ms | 26.32 | 0.51 | 2% | ok | 1.0x (13%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 13.018 ms | 0.41 | 3.26 | 4% | ok | 1.0x (13%) |
| factor | lu | f64 | 512x512 | 7.129 ms | 12.55 | 0.59 | 2% | ok | 1.6x (20%) |
| factor | lu | f32 | 512x512 | 3.639 ms | 24.59 | 0.58 | 2% | ok | 1.3x (16%) |
| factor | cholesky | f64 | 512x512 | 7.118 ms | 6.29 | 0.59 | 1% | ok | 1.0x (13%) |
| factor | cholesky | f32 | 512x512 | 6.481 ms | 6.90 | 0.32 | 1% | ok | 1.0x (13%) |
| factor | ldlt | f64 | 512x512 | 7.324 ms | 6.11 | 0.57 | 1% | ok | 1.0x (13%) |
| factor | ldlt_bk | f64 | 512x512 | 4.714 ms | 9.49 | 0.89 | 2% | ok | 1.0x (13%) |
| factor | qr | f64 | 512x512 | 129.548 ms | 1.38 | 0.03 | 0% | ok | 1.8x (22%) |
| factor | lq | f64 | 512x512 | 16.698 ms | 10.72 | 0.25 | 2% | ok | 1.6x (19%) |
| factor | hessenberg | f64 | 512x512 | 157.122 ms | 2.85 | 0.03 | 0% | ok | 1.7x (22%) |
| factor | householder | f64 | 512x512 | 0.411 ms | 2.55 | 10.19 | 12%\* | ok | 4.0x (50%) |
| factor | inv | f64 | 512x512 | 48.293 ms | 5.56 | 0.09 | 1% | ok | 1.1x (14%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 5.468 ms | 16.37 | 0.77 | 3% | ok | 1.1x (14%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 18.051 ms | 1.24 | 0.06 | 0% | ok | 1.0x (12%) |
| eigen | eigen_symmetric | f64 | 256x256 | 58.166 ms | 2.60 | 0.02 | 0% | ok | 1.0x (13%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 742.436 ms | 0.20 | 0.00 | 0% | ok | 1.0x (13%) |
| eigen | eigenvalue | f64 | 256x256 | 32.564 ms | 5.15 | 0.03 | 1% | ok | 1.0x (13%) |
| eigen | schur | f64 | 256x256 | 81.717 ms | 5.13 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | svd | f64 | 256x256 | 106.709 ms | 3.46 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | expm | f64 | 256x256 | 10.727 ms | 23.46 | 0.10 | 4% | ok | 2.4x (30%) |
| eigen | sqrtm | f64 | 256x256 | 86.048 ms | 5.85 | 0.01 | 1% | ok | 1.1x (13%) |
| eigen | logm | f64 | 256x256 | 116.393 ms | 5.05 | 0.01 | 1% | ok | 1.3x (16%) |
| eigen | sylvester | f64 | 256x256 | 173.255 ms | 5.81 | 0.01 | 1% | ok | 1.1x (14%) |
| elementwise | exp | f64 | n=8388608 | 38.664 ms | 0.22 | 3.47 | 4% | ok | 1.0x (13%) |
| elementwise | log | f64 | n=8388608 | 45.416 ms | 0.18 | 2.96 | 4% | ok | 1.0x (13%) |
| elementwise | sin | f64 | n=8388608 | 59.023 ms | 0.14 | 2.27 | 3% | ok | 1.0x (13%) |
| elementwise | sqrt | f64 | n=8388608 | 28.491 ms | 0.29 | 4.71 | 6% | ok | 1.0x (13%) |
| elementwise | erf | f64 | n=8388608 | 199.847 ms | 0.04 | 0.67 | 1% | ok | 1.0x (13%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.112 ms | 23.32 | 242.58 | 290% ! | ok | 6.7x (83%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.895 ms | 2.92 | 30.43 | 36% | ok | 1.0x (13%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 1.310 ms | 31.98 | 67.23 | 80% | ok | 3.6x (45%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.799 ms | 0.68 | 2.40 | 3%\* | ok | 1.0x (13%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 442.793 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.527 ms | 1.31 | 10.90 | 13%\* | ok | 0.9x (11%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 14.306 ms | 0.78 | 0.05 | 0% | ok | 1.0x (13%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.605 ms | 0.45 | 0.03 | 0% | ok | 1.0x (13%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 8.401 ms | 1.33 | 0.09 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 40.191 ms | 0.56 | 0.02 | 0% | ok | 1.0x (13%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 44.676 ms | 0.50 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 21.646 ms | 1.03 | 0.03 | 0% | ok | 0.8x (10%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 24.443 ms | 0.08 | 0.01 | 0% | ok | 1.0x (13%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.281 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.867 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 56.998 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.182 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 14.940 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.116 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.577 ms | 0.89 | 0.06 | 0% | ok | 1.0x (13%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.256 ms | 2.96 | 11.84 | 14%\* | ok | 1.0x (12%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.022 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 3.991 ms | 2.80 | 0.18 | 0% | ok | 1.0x (13%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.262 ms | 2.89 | 11.56 | 14%\* | ok | 1.0x (12%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.013 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 35.961 ms | 0.62 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.617 ms | 1.23 | 4.90 | 6%\* | ok | 1.0x (13%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.339 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 38.876 ms | 0.58 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.606 ms | 1.25 | 4.99 | 6%\* | ok | 1.0x (13%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 4.796 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 198.049 ms | 1.56 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.649 ms | 2.04 | 8.17 | 10%\* | ok | 0.9x (11%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 9.343 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 59.547 ms | 5.18 | 0.01 | 1% | ok | 1.0x (13%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.639 ms | 2.06 | 8.22 | 10%\* | ok | 0.9x (11%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.776 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 544.769 ms | 1.13 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.747 ms | 0.43 | 1.74 | 2%\* | ok | 1.0x (12%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.100 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 455.156 ms | 1.36 | 0.00 | 0% | ok | 1.0x (12%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.717 ms | 0.44 | 1.75 | 2%\* | ok | 1.0x (12%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 30.574 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 33.931 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 22.430 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 12.331 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 14.765 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 13.830 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 27.293 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 24.642 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 13.991 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 17.770 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 16.283 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 15.853 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 18.646 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.040 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ilu_0 | f64 | 128^2 grid | 1.508 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ilut | f64 | 128^2 grid | 11.134 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ic_0 | f64 | 128^2 grid | 1.063 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ildl | f64 | 128^2 grid | 0.991 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ssor | f64 | 128^2 grid | 0.026 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.696 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.978 ms | 2.68 | 29.97 | 36% | ok | 1.0x (13%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.200 ms | 2.18 | 24.45 | 29% | ok | 1.0x (13%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.536 ms | 1.70 | 19.09 | 23% | ok | 1.0x (13%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.406 ms | 2.87 | 21.68 | 26% | ok | 1.0x (12%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 29.307 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 30.243 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 33.510 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 4.922 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| mixed | dot | f32>f64 | n=8388608 | 4.796 ms | 3.50 | 13.99 | 17% | ok | 1.0x (13%) |
| mixed | gemm | f32>f64 | 512x512x512 | 5.125 ms | 52.38 | 0.82 | 9% | ok | 7.6x (95%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.543 ms | 30.89 | 32.82 | 39%\* | ok | 1.0x (13%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.278 ms | 7.37 | 29.46 | n/a | ok | 1.0x (13%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.981 ms | 17.10 | 34.20 | n/a | ok | 1.0x (13%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.684 ms | 9.96 | 9.96 | n/a | ok | 1.0x (13%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.683 ms | 9.97 | 9.97 | n/a | ok | 1.0x (13%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 2.360 ms | 113.75 | 1.33 | n/a | ok | 7.4x (92%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 2.745 ms | 97.79 | 0.76 | n/a | ok | 7.6x (95%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 1.354 ms | 198.32 | 1.16 | n/a | ok | 7.6x (94%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 1.353 ms | 198.33 | 1.16 | n/a | ok | 7.6x (94%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 3.541 ms | 75.81 | 0.44 | n/a | ok | 7.6x (95%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

## i7-12700k -- native-fast, 1 thread, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG [MTL5_NATIVE_ARCH=ON]`, SIMD AVX2 |
| commit | `1f917b44ed3e` |
| FMA peak (ceiling) | f64 78.3 GFLOP/s, f32 156.6 GFLOP/s |
| ... hardware, AVX2+FMA | f64 78.3, f32 156.6 GFLOP/s |
| ... this build, AVX2 | f64 78.3, f32 156.6 GFLOP/s |
| bandwidth | read 37.8, update 41.6, triad 31.5 GB/s (ceiling 41.6) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 88% | 103% | 0 |
| blas2 | 10 | 93% | 96% | 0 |
| blas3 | 10 | 67% | 91% | 0 |
| factor | 12 | 8% | 25% | 0 |
| eigen | 10 | 7% | 28% | 0 |
| elementwise | 5 | 7% | 11% | 0 |
| sparse | 6 | 52% | 88% | 0 |
| direct | 19 | 1% | 29% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 12 | 4% | 22% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 58% | 71% | 0 |
| mg | 1 | 52% | 52% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 83% | 128% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 3.684 ms | 4.55 | 36.43 | 88% | ok |
| blas1 | dot | f32 | n=8388608 | 1.695 ms | 9.90 | 39.58 | 95% | ok |
| blas1 | axpy | f64 | n=8388608 | 4.764 ms | 3.52 | 42.26 | 102% | ok |
| blas1 | axpy | f32 | n=8388608 | 2.345 ms | 7.16 | 42.93 | 103% | ok |
| blas1 | scale | f64 | n=8388608 | 3.456 ms | 2.43 | 38.83 | 93% | ok |
| blas1 | two_norm | f64 | n=8388608 | 2.199 ms | 7.63 | 30.51 | 73% | ok |
| blas1 | one_norm | f64 | n=8388608 | 4.005 ms | 2.09 | 16.75 | 40% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 7.047 ms | 1.19 | 9.52 | 23% | ok |
| blas1 | sum | f64 | n=8388608 | 3.958 ms | 2.12 | 16.96 | 41% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 70.796 ms | 2.61 | 1.90 | 5% | ok |
| blas2 | gemv | f64 | n=4096 | 3.400 ms | 9.87 | 39.50 | 95% | ok |
| blas2 | gemv | f32 | n=4096 | 1.683 ms | 19.94 | 39.89 | 96% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 3.459 ms | 9.70 | 38.82 | 93% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 1.679 ms | 19.99 | 39.99 | 96% | ok |
| blas2 | symv | f64 | n=4096 | 2.920 ms | 11.49 | 23.00 | 55% | ok |
| blas2 | trmv | f64 | n=4096 | 1.777 ms | 9.44 | 37.81 | 91% | ok |
| blas2 | trmv | f32 | n=4096 | 0.861 ms | 19.49 | 39.01 | 94% | ok |
| blas2 | trsv | f64 | n=4096 | 1.809 ms | 9.28 | 37.14 | 89% | ok |
| blas2 | trsv | f32 | n=4096 | 0.873 ms | 19.21 | 38.46 | 92% | ok |
| blas2 | ger | f64 | n=4096 | 7.136 ms | 4.70 | 37.62 | 90% | ok |
| blas3 | gemm | f64 | 512x512x512 | 3.796 ms | 70.71 | 1.66 | 90% | ok |
| blas3 | gemm | f32 | 512x512x512 | 1.890 ms | 142.02 | 1.66 | 91% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 2.630 ms | 51.03 | 2.39 | 65% | ok |
| blas3 | symm | f64 | 512x512x512 | 4.058 ms | 66.15 | 1.55 | 84% | ok |
| blas3 | syrk | f64 | 512x512x512 | 2.567 ms | 52.29 | 1.63 | 67% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 4.985 ms | 53.84 | 1.26 | 69% | ok |
| blas3 | trmm | f64 | 512x512x512 | 2.609 ms | 51.45 | 2.01 | 66% | ok |
| blas3 | trsm | f64 | 512x512x512 | 2.775 ms | 48.37 | 1.89 | 62% | ok |
| blas3 | trsm | f32 | 512x512x512 | 1.287 ms | 104.27 | 2.04 | 67% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 13.151 ms | 0.40 | 3.23 | 8% | ok |
| factor | lu | f64 | 512x512 | 11.161 ms | 8.02 | 0.38 | 10% | ok |
| factor | lu | f32 | 512x512 | 3.579 ms | 25.00 | 0.59 | 16% | ok |
| factor | cholesky | f64 | 512x512 | 7.102 ms | 6.30 | 0.59 | 8% | ok |
| factor | cholesky | f32 | 512x512 | 6.557 ms | 6.82 | 0.32 | 4% | ok |
| factor | ldlt | f64 | 512x512 | 7.245 ms | 6.18 | 0.58 | 8% | ok |
| factor | ldlt_bk | f64 | 512x512 | 4.532 ms | 9.87 | 0.93 | 13% | ok |
| factor | qr | f64 | 512x512 | 227.690 ms | 0.79 | 0.02 | 1% | ok |
| factor | lq | f64 | 512x512 | 23.219 ms | 7.71 | 0.18 | 10% | ok |
| factor | hessenberg | f64 | 512x512 | 262.648 ms | 1.70 | 0.02 | 2% | ok |
| factor | householder | f64 | 512x512 | 1.590 ms | 0.66 | 2.64 | 6%\* | ok |
| factor | inv | f64 | 512x512 | 55.184 ms | 4.86 | 0.08 | 6% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 4.609 ms | 19.42 | 0.91 | 25% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 17.243 ms | 1.30 | 0.06 | 2% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 57.109 ms | 2.64 | 0.02 | 3% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 754.710 ms | 0.20 | 0.00 | 0% | ok |
| eigen | eigenvalue | f64 | 256x256 | 31.533 ms | 5.32 | 0.03 | 7% | ok |
| eigen | schur | f64 | 256x256 | 79.841 ms | 5.25 | 0.01 | 7% | ok |
| eigen | svd | f64 | 256x256 | 93.300 ms | 3.96 | 0.01 | 5% | ok |
| eigen | expm | f64 | 256x256 | 11.661 ms | 21.58 | 0.09 | 28% | ok |
| eigen | sqrtm | f64 | 256x256 | 85.269 ms | 5.90 | 0.01 | 8% | ok |
| eigen | logm | f64 | 256x256 | 117.827 ms | 4.98 | 0.01 | 6% | ok |
| eigen | sylvester | f64 | 256x256 | 176.740 ms | 5.70 | 0.01 | 7% | ok |
| elementwise | exp | f64 | n=8388608 | 39.481 ms | 0.21 | 3.40 | 8% | ok |
| elementwise | log | f64 | n=8388608 | 46.435 ms | 0.18 | 2.89 | 7% | ok |
| elementwise | sin | f64 | n=8388608 | 59.973 ms | 0.14 | 2.24 | 5% | ok |
| elementwise | sqrt | f64 | n=8388608 | 28.971 ms | 0.29 | 4.63 | 11% | ok |
| elementwise | erf | f64 | n=8388608 | 203.952 ms | 0.04 | 0.66 | 2% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.743 ms | 3.52 | 36.67 | 88% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.924 ms | 2.83 | 29.48 | 71% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 4.063 ms | 10.31 | 21.67 | 52% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.864 ms | 0.67 | 2.36 | 6%\* | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 447.360 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.314 ms | 1.53 | 12.67 | 30%\* | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 14.893 ms | 0.75 | 0.05 | 1% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 26.971 ms | 0.41 | 0.03 | 1% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 8.939 ms | 1.25 | 0.08 | 2% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 39.944 ms | 0.56 | 0.02 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 43.725 ms | 0.51 | 0.02 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 16.780 ms | 1.33 | 0.04 | 2% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 25.237 ms | 0.08 | 0.01 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.430 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 5.059 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 58.750 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.185 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 15.415 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.126 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.423 ms | 0.90 | 0.06 | 1% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.249 ms | 3.03 | 12.13 | 29%\* | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.113 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.557 ms | 2.45 | 0.16 | 3% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.272 ms | 2.78 | 11.11 | 27%\* | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.127 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 35.835 ms | 0.62 | 0.02 | 1% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.646 ms | 1.17 | 4.68 | 11%\* | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.468 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 37.976 ms | 0.59 | 0.02 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.649 ms | 1.17 | 4.66 | 11%\* | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 5.024 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 203.821 ms | 1.51 | 0.00 | 2% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.445 ms | 2.33 | 9.33 | 22%\* | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 9.690 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 67.503 ms | 4.57 | 0.01 | 6% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.683 ms | 2.00 | 8.01 | 19%\* | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.962 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 528.254 ms | 1.17 | 0.00 | 1% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.535 ms | 0.45 | 1.79 | 4%\* | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.328 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 692.398 ms | 0.89 | 0.00 | 1% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.549 ms | 0.45 | 1.79 | 4%\* | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 28.377 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 30.545 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 20.922 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 11.477 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 13.796 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 13.614 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 19.924 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 23.032 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 13.478 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 15.422 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 14.062 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 13.226 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 14.622 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.034 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 1.597 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 11.866 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 1.085 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 1.025 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.029 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.710 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.988 ms | 2.65 | 29.69 | 71% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.219 ms | 2.15 | 24.07 | 58% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.419 ms | 1.84 | 20.67 | 50% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.353 ms | 2.88 | 21.77 | 52% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 28.920 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 29.327 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 33.203 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 4.595 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 1.936 ms | 8.66 | 34.66 | 83% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 5.998 ms | 44.75 | 0.70 | 57% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.335 ms | 50.10 | 53.23 | 128%\* | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.911 ms | 8.78 | 35.12 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.766 ms | 21.92 | 43.83 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.292 ms | 57.51 | 57.51 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.280 ms | 59.98 | 59.98 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 3.955 ms | 67.87 | 0.80 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 5.618 ms | 47.78 | 0.37 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 5.575 ms | 48.15 | 0.28 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 2.097 ms | 128.02 | 0.75 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 1.875 ms | 143.18 | 0.84 | n/a | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

## i7-12700k -- native-fast, 8 threads, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG [MTL5_NATIVE_ARCH=ON]`, SIMD AVX2 |
| commit | `1f917b44ed3e` |
| FMA peak (ceiling) | f64 600.8 GFLOP/s, f32 1201.6 GFLOP/s |
| ... hardware, AVX2+FMA | f64 600.7, f32 1201.6 GFLOP/s |
| ... this build, AVX2 | f64 600.8, f32 1201.6 GFLOP/s |
| bandwidth | read 81.6, update 78.3, triad 76.3 GB/s (ceiling 81.6) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 93% | 150% | 0 | 23% |
| blas2 | 10 | 49% | 149% | 0 | 13% |
| blas3 | 10 | 18% | 67% | 0 | 27% |
| factor | 12 | 2% | 12% | 0 | 15% |
| eigen | 10 | 1% | 4% | 0 | 13% |
| elementwise | 5 | 4% | 6% | 0 | 13% |
| sparse | 6 | 37% | 301% | 0 | 13% |
| direct | 19 | 0% | 15% | 0 | 13% |
| ordering | 5 | n/a | n/a | 0 | 13% |
| direct3d | 12 | 2% | 10% | 0 | 13% |
| krylov | 13 | n/a | n/a | 0 | 13% |
| pc | 7 | n/a | n/a | 0 | 13% |
| smoother | 3 | 30% | 37% | 0 | 13% |
| mg | 1 | 27% | 27% | 0 | 13% |
| sparse_eig | 4 | n/a | n/a | 0 | 13% |
| mixed | 3 | 49% | 72% | 0 | 14% |
| integer | 9 | n/a | n/a | 0 | 76% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 1.397 ms | 12.01 | 96.10 | 118% | ok | 2.6x (33%) |
| blas1 | dot | f32 | n=8388608 | 0.546 ms | 30.70 | 122.81 | 150% ! | ok | 3.1x (39%) |
| blas1 | axpy | f64 | n=8388608 | 2.661 ms | 6.30 | 75.65 | 93% | ok | 1.8x (22%) |
| blas1 | axpy | f32 | n=8388608 | 1.253 ms | 13.39 | 80.33 | 98% | ok | 1.9x (23%) |
| blas1 | scale | f64 | n=8388608 | 1.762 ms | 4.76 | 76.16 | 93% | ok | 2.0x (25%) |
| blas1 | two_norm | f64 | n=8388608 | 0.560 ms | 29.93 | 119.73 | 147% | ok | 3.9x (49%) |
| blas1 | one_norm | f64 | n=8388608 | 3.971 ms | 2.11 | 16.90 | 21% | ok | 1.0x (13%) |
| blas1 | infinity_norm | f64 | n=8388608 | 6.940 ms | 1.21 | 9.67 | 12% | ok | 1.0x (13%) |
| blas1 | sum | f64 | n=8388608 | 3.924 ms | 2.14 | 17.10 | 21% | ok | 1.0x (13%) |
| blas1 | dot_k3 | f64 | n=8388608 | 70.046 ms | 2.63 | 1.92 | 2% | ok | 1.0x (13%) |
| blas2 | gemv | f64 | n=4096 | 1.390 ms | 24.14 | 96.62 | 118% | ok | 2.4x (31%) |
| blas2 | gemv | f32 | n=4096 | 0.554 ms | 60.58 | 121.22 | 149% | ok | 3.0x (38%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 1.429 ms | 23.47 | 93.94 | 115% | ok | 2.4x (30%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 0.673 ms | 49.84 | 99.72 | 122% | ok | 2.5x (31%) |
| blas2 | symv | f64 | n=4096 | 2.897 ms | 11.58 | 23.19 | 28% | ok | 1.0x (13%) |
| blas2 | trmv | f64 | n=4096 | 1.755 ms | 9.56 | 38.27 | 47% | ok | 1.0x (13%) |
| blas2 | trmv | f32 | n=4096 | 0.841 ms | 19.95 | 39.94 | 49% | ok | 1.0x (13%) |
| blas2 | trsv | f64 | n=4096 | 1.787 ms | 9.39 | 37.58 | 46% | ok | 1.0x (13%) |
| blas2 | trsv | f32 | n=4096 | 0.861 ms | 19.49 | 39.01 | 48% | ok | 1.0x (13%) |
| blas2 | ger | f64 | n=4096 | 7.120 ms | 4.71 | 37.71 | 46% | ok | 1.0x (13%) |
| blas3 | gemm | f64 | 512x512x512 | 0.670 ms | 400.65 | 9.39 | 67% | ok | 5.7x (71%) |
| blas3 | gemm | f32 | 512x512x512 | 0.350 ms | 766.72 | 8.98 | 64% | ok | 5.4x (67%) |
| blas3 | gemmt | f64 | 512x512x512 | 1.220 ms | 110.00 | 5.16 | 18% | ok | 2.2x (27%) |
| blas3 | symm | f64 | 512x512x512 | 0.919 ms | 292.22 | 6.85 | 49% | ok | 4.4x (55%) |
| blas3 | syrk | f64 | 512x512x512 | 1.271 ms | 105.58 | 3.30 | 18% | ok | 2.0x (25%) |
| blas3 | syr2k | f64 | 512x512x512 | 2.292 ms | 117.13 | 2.75 | 19% | ok | 2.2x (27%) |
| blas3 | trmm | f64 | 512x512x512 | 1.457 ms | 92.10 | 3.60 | 15% | ok | 1.8x (22%) |
| blas3 | trsm | f64 | 512x512x512 | 1.865 ms | 71.95 | 2.81 | 12% | ok | 1.5x (19%) |
| blas3 | trsm | f32 | 512x512x512 | 0.928 ms | 144.68 | 2.83 | 12% | ok | 1.4x (17%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 12.993 ms | 0.41 | 3.27 | 4% | ok | 1.0x (13%) |
| factor | lu | f64 | 512x512 | 6.100 ms | 14.67 | 0.69 | 2% | ok | 1.8x (23%) |
| factor | lu | f32 | 512x512 | 2.940 ms | 30.43 | 0.71 | 3% | ok | 1.2x (15%) |
| factor | cholesky | f64 | 512x512 | 6.951 ms | 6.44 | 0.60 | 1% | ok | 1.0x (13%) |
| factor | cholesky | f32 | 512x512 | 6.394 ms | 7.00 | 0.33 | 1% | ok | 1.0x (13%) |
| factor | ldlt | f64 | 512x512 | 7.072 ms | 6.33 | 0.59 | 1% | ok | 1.0x (13%) |
| factor | ldlt_bk | f64 | 512x512 | 4.428 ms | 10.10 | 0.95 | 2% | ok | 1.0x (13%) |
| factor | qr | f64 | 512x512 | 130.037 ms | 1.38 | 0.03 | 0% | ok | 1.8x (22%) |
| factor | lq | f64 | 512x512 | 14.402 ms | 12.43 | 0.29 | 2% | ok | 1.6x (20%) |
| factor | hessenberg | f64 | 512x512 | 151.234 ms | 2.96 | 0.03 | 0% | ok | 1.7x (22%) |
| factor | householder | f64 | 512x512 | 0.430 ms | 2.44 | 9.74 | 12%\* | ok | 3.7x (46%) |
| factor | inv | f64 | 512x512 | 48.974 ms | 5.48 | 0.09 | 1% | ok | 1.1x (14%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 4.338 ms | 20.63 | 0.97 | 3% | ok | 1.1x (13%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 16.305 ms | 1.37 | 0.06 | 0% | ok | 1.1x (13%) |
| eigen | eigen_symmetric | f64 | 256x256 | 56.436 ms | 2.68 | 0.02 | 0% | ok | 1.0x (13%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 740.511 ms | 0.20 | 0.00 | 0% | ok | 1.0x (13%) |
| eigen | eigenvalue | f64 | 256x256 | 30.382 ms | 5.52 | 0.03 | 1% | ok | 1.0x (13%) |
| eigen | schur | f64 | 256x256 | 77.108 ms | 5.44 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | svd | f64 | 256x256 | 90.738 ms | 4.07 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | expm | f64 | 256x256 | 9.319 ms | 27.00 | 0.11 | 4% | ok | 1.3x (16%) |
| eigen | sqrtm | f64 | 256x256 | 81.785 ms | 6.15 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | logm | f64 | 256x256 | 110.221 ms | 5.33 | 0.01 | 1% | ok | 1.1x (13%) |
| eigen | sylvester | f64 | 256x256 | 169.220 ms | 5.95 | 0.01 | 1% | ok | 1.0x (13%) |
| elementwise | exp | f64 | n=8388608 | 38.877 ms | 0.22 | 3.45 | 4% | ok | 1.0x (13%) |
| elementwise | log | f64 | n=8388608 | 45.718 ms | 0.18 | 2.94 | 4% | ok | 1.0x (13%) |
| elementwise | sin | f64 | n=8388608 | 58.996 ms | 0.14 | 2.28 | 3% | ok | 1.0x (13%) |
| elementwise | sqrt | f64 | n=8388608 | 28.663 ms | 0.29 | 4.68 | 6% | ok | 1.0x (13%) |
| elementwise | erf | f64 | n=8388608 | 203.057 ms | 0.04 | 0.66 | 1% | ok | 1.0x (13%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.111 ms | 23.64 | 245.96 | 301% ! | ok | 6.7x (84%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.904 ms | 2.89 | 30.12 | 37% | ok | 1.0x (13%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 1.314 ms | 31.88 | 67.03 | 82% | ok | 3.1x (39%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.767 ms | 0.68 | 2.41 | 3%\* | ok | 1.0x (13%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 435.815 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.525 ms | 1.32 | 10.92 | 13%\* | ok | 0.9x (11%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 14.737 ms | 0.76 | 0.05 | 0% | ok | 1.0x (13%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 26.663 ms | 0.42 | 0.03 | 0% | ok | 1.0x (13%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 9.069 ms | 1.23 | 0.08 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 39.446 ms | 0.57 | 0.02 | 0% | ok | 1.0x (13%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 43.850 ms | 0.51 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 16.447 ms | 1.36 | 0.04 | 0% | ok | 1.0x (13%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 24.647 ms | 0.08 | 0.01 | 0% | ok | 1.0x (13%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.369 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.909 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 57.532 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.183 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 15.157 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.096 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.092 ms | 0.93 | 0.06 | 0% | ok | 1.0x (13%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.253 ms | 2.98 | 11.93 | 15%\* | ok | 1.0x (12%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.031 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.537 ms | 2.47 | 0.16 | 0% | ok | 1.0x (13%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.278 ms | 2.72 | 10.86 | 13%\* | ok | 1.0x (12%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.077 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 35.403 ms | 0.63 | 0.02 | 0% | ok | 1.0x (13%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.619 ms | 1.22 | 4.88 | 6%\* | ok | 1.0x (13%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.392 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 37.894 ms | 0.59 | 0.02 | 0% | ok | 1.0x (13%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.624 ms | 1.21 | 4.85 | 6%\* | ok | 1.0x (13%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 4.857 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 193.874 ms | 1.59 | 0.00 | 0% | ok | 1.1x (13%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.619 ms | 2.08 | 8.32 | 10%\* | ok | 0.9x (11%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 9.450 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 66.185 ms | 4.66 | 0.01 | 1% | ok | 1.0x (13%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.846 ms | 1.82 | 7.30 | 9%\* | ok | 0.9x (11%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.822 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 515.448 ms | 1.20 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.766 ms | 0.43 | 1.74 | 2%\* | ok | 1.0x (12%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.163 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 685.307 ms | 0.90 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.731 ms | 0.44 | 1.74 | 2%\* | ok | 1.0x (12%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 28.080 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 29.917 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 20.808 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 11.422 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 13.692 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 14.058 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 19.889 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 22.527 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 13.405 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 15.092 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 13.675 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 12.941 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 14.412 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.033 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| pc | ilu_0 | f64 | 128^2 grid | 1.544 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ilut | f64 | 128^2 grid | 11.548 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ic_0 | f64 | 128^2 grid | 1.056 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ildl | f64 | 128^2 grid | 0.995 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ssor | f64 | 128^2 grid | 0.027 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.712 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.966 ms | 2.71 | 30.35 | 37% | ok | 1.0x (13%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.197 ms | 2.19 | 24.50 | 30% | ok | 1.0x (13%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.392 ms | 1.88 | 21.07 | 26% | ok | 1.0x (13%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.279 ms | 2.90 | 21.89 | 27% | ok | 1.0x (13%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 28.340 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 28.494 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 32.628 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 4.496 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| mixed | dot | f32>f64 | n=8388608 | 1.920 ms | 8.74 | 34.95 | 43% | ok | 1.0x (13%) |
| mixed | gemm | f32>f64 | 512x512x512 | 0.911 ms | 294.78 | 4.61 | 49% | ok | 6.6x (82%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.302 ms | 55.58 | 59.06 | 72%\* | ok | 1.1x (14%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.901 ms | 8.83 | 35.31 | n/a | ok | 1.0x (13%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.743 ms | 22.57 | 45.15 | n/a | ok | 1.0x (13%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.270 ms | 62.20 | 62.20 | n/a | ok | 1.1x (14%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.252 ms | 66.45 | 66.45 | n/a | ok | 1.1x (14%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 0.620 ms | 432.69 | 5.07 | n/a | ok | 6.4x (80%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 0.829 ms | 323.79 | 2.53 | n/a | ok | 6.8x (85%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 0.807 ms | 332.60 | 1.95 | n/a | ok | 6.9x (86%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 0.338 ms | 794.53 | 4.66 | n/a | ok | 6.2x (78%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 0.306 ms | 876.04 | 5.13 | n/a | ok | 6.1x (76%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

## i7-12700k -- blas, 1 thread, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `1f917b44ed3e` |
| FMA peak (ceiling) | f64 78.3 GFLOP/s, f32 156.6 GFLOP/s |
| ... hardware, AVX2+FMA | f64 78.3, f32 156.6 GFLOP/s |
| ... this build, scalar | f64 1.3, f32 1.3 GFLOP/s |
| bandwidth | read 33.0, update 38.4, triad 32.3 GB/s (ceiling 38.4) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 44% | 98% | 0 |
| blas2 | 10 | 100% | 109% | 0 |
| blas3 | 10 | 81% | 94% | 0 |
| factor | 12 | 24% | 40% | 0 |
| eigen | 10 | 24% | 71% | 0 |
| elementwise | 5 | 8% | 12% | 0 |
| sparse | 6 | 49% | 96% | 0 |
| direct | 31 | 4% | 32% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 21 | 24% | 69% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 63% | 77% | 0 |
| mg | 1 | 57% | 57% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 36% | 83% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 5.728 ms | 2.93 | 23.43 | 61% | ok |
| blas1 | dot | f32 | n=8388608 | 4.268 ms | 3.93 | 15.72 | 41% | ok |
| blas1 | axpy | f64 | n=8388608 | 6.339 ms | 2.65 | 31.76 | 83% | ok |
| blas1 | axpy | f32 | n=8388608 | 4.906 ms | 3.42 | 20.52 | 53% | ok |
| blas1 | scale | f64 | n=8388608 | 3.577 ms | 2.34 | 37.52 | 98% | ok |
| blas1 | two_norm | f64 | n=8388608 | 4.879 ms | 3.44 | 13.75 | 36% | ok |
| blas1 | one_norm | f64 | n=8388608 | 3.999 ms | 2.10 | 16.78 | 44% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 7.035 ms | 1.19 | 9.54 | 25% | ok |
| blas1 | sum | f64 | n=8388608 | 3.971 ms | 2.11 | 16.90 | 44% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 76.824 ms | 2.40 | 1.75 | 5% | ok |
| blas2 | gemv | f64 | n=4096 | 3.510 ms | 9.56 | 38.26 | 100% | ok |
| blas2 | gemv | f32 | n=4096 | 1.610 ms | 20.84 | 41.70 | 109% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 3.629 ms | 9.25 | 37.01 | 96% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 1.636 ms | 20.51 | 41.03 | 107% | ok |
| blas2 | symv | f64 | n=4096 | 1.935 ms | 17.34 | 34.72 | 90% | ok |
| blas2 | trmv | f64 | n=4096 | 1.870 ms | 8.97 | 35.92 | 94% | ok |
| blas2 | trmv | f32 | n=4096 | 0.945 ms | 17.75 | 35.54 | 93% | ok |
| blas2 | trsv | f64 | n=4096 | 1.798 ms | 9.33 | 37.35 | 97% | ok |
| blas2 | trsv | f32 | n=4096 | 0.870 ms | 19.27 | 38.59 | 101% | ok |
| blas2 | ger | f64 | n=4096 | 6.822 ms | 4.92 | 39.36 | 103% | ok |
| blas3 | gemm | f64 | 512x512x512 | 3.707 ms | 72.41 | 1.70 | 92% | ok |
| blas3 | gemm | f32 | 512x512x512 | 1.831 ms | 146.59 | 1.72 | 94% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 2.574 ms | 52.15 | 2.44 | 67% | ok |
| blas3 | symm | f64 | 512x512x512 | 3.716 ms | 72.23 | 1.69 | 92% | ok |
| blas3 | syrk | f64 | 512x512x512 | 2.544 ms | 52.76 | 1.65 | 67% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 4.707 ms | 57.03 | 1.34 | 73% | ok |
| blas3 | trmm | f64 | 512x512x512 | 2.115 ms | 63.46 | 2.48 | 81% | ok |
| blas3 | trsm | f64 | 512x512x512 | 2.135 ms | 62.87 | 2.46 | 80% | ok |
| blas3 | trsm | f32 | 512x512x512 | 0.962 ms | 139.56 | 2.73 | 89% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 13.237 ms | 0.40 | 3.21 | 8% | ok |
| factor | lu | f64 | 512x512 | 3.270 ms | 27.36 | 1.28 | 35% | ok |
| factor | lu | f32 | 512x512 | 1.882 ms | 47.54 | 1.11 | 30% | ok |
| factor | cholesky | f64 | 512x512 | 2.066 ms | 21.65 | 2.03 | 28% | ok |
| factor | cholesky | f32 | 512x512 | 1.192 ms | 37.54 | 1.76 | 24% | ok |
| factor | ldlt | f64 | 512x512 | 7.471 ms | 5.99 | 0.56 | 8% | ok |
| factor | ldlt_bk | f64 | 512x512 | 4.904 ms | 9.12 | 0.86 | 12% | ok |
| factor | qr | f64 | 512x512 | 5.718 ms | 31.29 | 0.73 | 40% | ok |
| factor | lq | f64 | 512x512 | 25.882 ms | 6.91 | 0.16 | 9% | ok |
| factor | hessenberg | f64 | 512x512 | 269.059 ms | 1.66 | 0.02 | 2% | ok |
| factor | householder | f64 | 512x512 | 1.627 ms | 0.65 | 2.58 | 7%\* | ok |
| factor | inv | f64 | 512x512 | 45.926 ms | 5.84 | 0.09 | 7% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 3.834 ms | 23.34 | 1.09 | 30% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 1.743 ms | 12.83 | 0.60 | 16% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 59.410 ms | 2.54 | 0.02 | 3% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 745.919 ms | 0.20 | 0.00 | 0% | ok |
| eigen | eigenvalue | f64 | 256x256 | 16.020 ms | 10.47 | 0.07 | 13% | ok |
| eigen | schur | f64 | 256x256 | 21.020 ms | 19.95 | 0.05 | 25% | ok |
| eigen | svd | f64 | 256x256 | 6.680 ms | 55.26 | 0.16 | 71% | ok |
| eigen | expm | f64 | 256x256 | 11.162 ms | 22.55 | 0.09 | 29% | ok |
| eigen | sqrtm | f64 | 256x256 | 22.688 ms | 22.18 | 0.05 | 28% | ok |
| eigen | logm | f64 | 256x256 | 54.382 ms | 10.80 | 0.02 | 14% | ok |
| eigen | sylvester | f64 | 256x256 | 54.075 ms | 18.62 | 0.03 | 24% | ok |
| elementwise | exp | f64 | n=8388608 | 39.477 ms | 0.21 | 3.40 | 9% | ok |
| elementwise | log | f64 | n=8388608 | 46.181 ms | 0.18 | 2.91 | 8% | ok |
| elementwise | sin | f64 | n=8388608 | 60.115 ms | 0.14 | 2.23 | 6% | ok |
| elementwise | sqrt | f64 | n=8388608 | 28.984 ms | 0.29 | 4.63 | 12% | ok |
| elementwise | erf | f64 | n=8388608 | 202.146 ms | 0.04 | 0.66 | 2% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.740 ms | 3.54 | 36.78 | 96% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.909 ms | 2.88 | 29.97 | 78% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 4.666 ms | 8.98 | 18.87 | 49% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.863 ms | 0.67 | 2.37 | 6%\* | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 455.678 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.323 ms | 1.52 | 12.59 | 33%\* | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 14.503 ms | 0.77 | 0.05 | 1% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.982 ms | 0.45 | 0.03 | 1% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 8.394 ms | 1.33 | 0.09 | 2% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 39.379 ms | 0.57 | 0.02 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 43.315 ms | 0.52 | 0.02 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 16.628 ms | 1.35 | 0.04 | 2% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 26.477 ms | 0.07 | 0.01 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.352 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 5.014 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 57.734 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.186 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 15.202 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.131 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.512 ms | 0.89 | 0.06 | 1% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.246 ms | 3.07 | 12.28 | 32%\* | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.065 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.066 ms | 2.75 | 0.18 | 4% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.250 ms | 3.02 | 12.08 | 31%\* | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.068 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 35.276 ms | 0.63 | 0.02 | 1% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.623 ms | 1.21 | 4.86 | 13%\* | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.431 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 37.754 ms | 0.59 | 0.02 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.625 ms | 1.21 | 4.84 | 13%\* | ok |
| direct | ref_cholmod | f64 | 96^2 grid, nnz 45696 | 5.542 ms | 2.02 | 0.13 | 3% | ok |
| direct | ref_cholmod.analyze | f64 | 96^2 grid, nnz 45696 | 1.866 ms | 0.00 | 0.00 | n/a | ok |
| direct | ref_cholmod.factor | f64 | 96^2 grid, nnz 45696 | 3.295 ms | 3.39 | 0.22 | 4% | ok |
| direct | ref_cholmod.solve | f64 | 96^2 grid, nnz 45696 | 0.327 ms | 2.31 | 9.24 | 24%\* | ok |
| direct | ref_pardiso_spd | f64 | 96^2 grid, nnz 45696 | 4.519 ms | 2.48 | 0.16 | 3% | ok |
| direct | ref_pardiso_spd.analyze | f64 | 96^2 grid, nnz 45696 | 2.101 ms | 0.00 | 0.00 | n/a | ok |
| direct | ref_pardiso_spd.factor | f64 | 96^2 grid, nnz 45696 | 1.908 ms | 5.86 | 0.38 | 7% | ok |
| direct | ref_pardiso_spd.solve | f64 | 96^2 grid, nnz 45696 | 0.458 ms | 1.65 | 6.60 | 17%\* | ok |
| direct | ref_pardiso_lu | f64 | 96^2 grid, nnz 45696 | 7.464 ms | 3.00 | 0.10 | 4% | ok |
| direct | ref_pardiso_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.588 ms | 0.00 | 0.00 | n/a | ok |
| direct | ref_pardiso_lu.factor | f64 | 96^2 grid, nnz 45696 | 3.230 ms | 6.93 | 0.23 | 9% | ok |
| direct | ref_pardiso_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.575 ms | 1.32 | 5.26 | 14%\* | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 4.950 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 205.465 ms | 1.50 | 0.00 | 2% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.449 ms | 2.33 | 9.30 | 24%\* | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 9.601 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 60.207 ms | 5.13 | 0.01 | 7% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.480 ms | 2.28 | 9.11 | 24%\* | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.850 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 549.574 ms | 1.12 | 0.00 | 1% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.517 ms | 0.45 | 1.79 | 5%\* | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.245 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 462.930 ms | 1.33 | 0.00 | 2% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.517 ms | 0.45 | 1.79 | 5%\* | ok |
| direct3d | ref_cholmod.analyze | f64 | 20^3 grid, nnz 53600 | 3.887 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | ref_cholmod.factor | f64 | 20^3 grid, nnz 53600 | 11.409 ms | 27.05 | 0.08 | 35% | ok |
| direct3d | ref_cholmod.solve | f64 | 20^3 grid, nnz 53600 | 0.506 ms | 6.65 | 26.62 | 69%\* | ok |
| direct3d | ref_pardiso_spd.analyze | f64 | 20^3 grid, nnz 53600 | 7.957 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | ref_pardiso_spd.factor | f64 | 20^3 grid, nnz 53600 | 9.683 ms | 31.87 | 0.09 | 41% | ok |
| direct3d | ref_pardiso_spd.solve | f64 | 20^3 grid, nnz 53600 | 0.869 ms | 3.88 | 15.51 | 40%\* | ok |
| direct3d | ref_pardiso_lu.analyze | f64 | 20^3 grid, nnz 53600 | 9.062 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | ref_pardiso_lu.factor | f64 | 20^3 grid, nnz 53600 | 19.126 ms | 32.27 | 0.04 | 41% | ok |
| direct3d | ref_pardiso_lu.solve | f64 | 20^3 grid, nnz 53600 | 1.049 ms | 3.21 | 12.84 | 33%\* | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 31.264 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 34.715 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 23.023 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 12.596 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 15.120 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 14.104 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 27.691 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 25.299 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 14.331 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 18.197 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 16.665 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 16.186 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 19.041 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.041 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 1.534 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 11.494 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 1.089 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 1.023 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.027 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.155 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.991 ms | 2.64 | 29.61 | 77% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.222 ms | 2.14 | 24.00 | 63% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.565 ms | 1.67 | 18.74 | 49% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.318 ms | 2.89 | 21.82 | 57% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 30.317 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 31.535 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 33.665 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 5.024 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 4.865 ms | 3.45 | 13.79 | 36% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 38.969 ms | 6.89 | 0.11 | 9% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.558 ms | 30.07 | 31.95 | 83%\* | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.312 ms | 7.26 | 29.03 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.997 ms | 16.83 | 33.65 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.721 ms | 9.75 | 9.75 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.723 ms | 9.74 | 9.74 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 17.473 ms | 15.36 | 0.18 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 20.817 ms | 12.90 | 0.10 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 10.229 ms | 26.24 | 0.15 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 10.229 ms | 26.24 | 0.15 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 26.825 ms | 10.01 | 0.06 | n/a | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

## i7-12700k -- blas, 8 threads, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `1f917b44ed3e` |
| FMA peak (ceiling) | f64 600.8 GFLOP/s, f32 1201.6 GFLOP/s |
| ... hardware, AVX2+FMA | f64 600.8, f32 1201.6 GFLOP/s |
| ... this build, scalar | f64 10.0, f32 10.0 GFLOP/s |
| bandwidth | read 82.8, update 78.1, triad 76.2 GB/s (ceiling 82.8) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 90% | 124% | 0 | 29% |
| blas2 | 10 | 119% | 194% | 0 | 32% |
| blas3 | 10 | 66% | 85% | 0 | 78% |
| factor | 12 | 5% | 12% | 0 | 17% |
| eigen | 10 | 3% | 10% | 0 | 13% |
| elementwise | 5 | 4% | 6% | 0 | 13% |
| sparse | 6 | 36% | 298% | 0 | 13% |
| direct | 31 | 1% | 14% | 0 | 13% |
| ordering | 5 | n/a | n/a | 0 | 13% |
| direct3d | 21 | 10% | 32% | 0 | 13% |
| krylov | 13 | n/a | n/a | 0 | 13% |
| pc | 7 | n/a | n/a | 0 | 13% |
| smoother | 3 | 29% | 36% | 0 | 13% |
| mg | 1 | 26% | 26% | 0 | 13% |
| sparse_eig | 4 | n/a | n/a | 0 | 13% |
| mixed | 3 | 17% | 40% | 0 | 13% |
| integer | 9 | n/a | n/a | 0 | 92% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 1.383 ms | 12.13 | 97.03 | 117% | ok | 4.1x (52%) |
| blas1 | dot | f32 | n=8388608 | 0.651 ms | 25.77 | 103.06 | 124% | ok | 6.6x (82%) |
| blas1 | axpy | f64 | n=8388608 | 2.735 ms | 6.13 | 73.61 | 89% | ok | 2.3x (29%) |
| blas1 | axpy | f32 | n=8388608 | 1.345 ms | 12.48 | 74.85 | 90% | ok | 3.6x (46%) |
| blas1 | scale | f64 | n=8388608 | 1.773 ms | 4.73 | 75.71 | 91% | ok | 2.0x (25%) |
| blas1 | two_norm | f64 | n=8388608 | 0.737 ms | 22.75 | 91.00 | 110% | ok | 6.6x (83%) |
| blas1 | one_norm | f64 | n=8388608 | 3.950 ms | 2.12 | 16.99 | 21% | ok | 1.0x (13%) |
| blas1 | infinity_norm | f64 | n=8388608 | 6.958 ms | 1.21 | 9.64 | 12% | ok | 1.0x (13%) |
| blas1 | sum | f64 | n=8388608 | 3.917 ms | 2.14 | 17.13 | 21% | ok | 1.0x (13%) |
| blas1 | dot_k3 | f64 | n=8388608 | 75.391 ms | 2.45 | 1.78 | 2% | ok | 1.0x (13%) |
| blas2 | gemv | f64 | n=4096 | 1.412 ms | 23.77 | 95.13 | 115% | ok | 2.5x (31%) |
| blas2 | gemv | f32 | n=4096 | 0.546 ms | 61.50 | 123.06 | 149% | ok | 3.0x (37%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 1.431 ms | 23.45 | 93.86 | 113% | ok | 2.5x (32%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 0.681 ms | 49.28 | 98.60 | 119% | ok | 2.4x (30%) |
| blas2 | symv | f64 | n=4096 | 0.624 ms | 53.80 | 107.71 | 130% | ok | 3.1x (39%) |
| blas2 | trmv | f64 | n=4096 | 0.597 ms | 28.12 | 112.58 | 136% | ok | 3.1x (39%) |
| blas2 | trmv | f32 | n=4096 | 0.209 ms | 80.45 | 161.06 | 194% ! | ok | 4.5x (57%) |
| blas2 | trsv | f64 | n=4096 | 1.763 ms | 9.51 | 38.10 | 46% | ok | 1.0x (13%) |
| blas2 | trsv | f32 | n=4096 | 0.855 ms | 19.62 | 39.29 | 47% | ok | 1.0x (13%) |
| blas2 | ger | f64 | n=4096 | 3.647 ms | 9.20 | 73.62 | 89% | ok | 1.9x (23%) |
| blas3 | gemm | f64 | 512x512x512 | 0.544 ms | 493.52 | 11.57 | 82% | ok | 6.8x (85%) |
| blas3 | gemm | f32 | 512x512x512 | 0.264 ms | 1017.97 | 11.93 | 85% | ok | 6.9x (87%) |
| blas3 | gemmt | f64 | 512x512x512 | 0.693 ms | 193.65 | 9.08 | 32% | ok | 3.7x (46%) |
| blas3 | symm | f64 | 512x512x512 | 0.546 ms | 491.69 | 11.52 | 82% | ok | 6.8x (85%) |
| blas3 | syrk | f64 | 512x512x512 | 0.750 ms | 178.86 | 5.59 | 30% | ok | 3.4x (42%) |
| blas3 | syr2k | f64 | 512x512x512 | 1.125 ms | 238.62 | 5.59 | 40% | ok | 4.2x (52%) |
| blas3 | trmm | f64 | 512x512x512 | 0.340 ms | 394.87 | 15.42 | 66% | ok | 6.2x (78%) |
| blas3 | trsm | f64 | 512x512x512 | 0.339 ms | 396.32 | 15.48 | 66% | ok | 6.3x (79%) |
| blas3 | trsm | f32 | 512x512x512 | 0.160 ms | 837.97 | 16.37 | 70% | ok | 6.0x (75%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 12.998 ms | 0.41 | 3.27 | 4% | ok | 1.0x (13%) |
| factor | lu | f64 | 512x512 | 2.113 ms | 42.34 | 1.98 | 7% | ok | 1.5x (19%) |
| factor | lu | f32 | 512x512 | 1.296 ms | 69.03 | 1.62 | 6% | ok | 1.5x (18%) |
| factor | cholesky | f64 | 512x512 | 1.537 ms | 29.11 | 2.73 | 5% | ok | 1.3x (17%) |
| factor | cholesky | f32 | 512x512 | 0.974 ms | 45.93 | 2.15 | 4% | ok | 1.2x (15%) |
| factor | ldlt | f64 | 512x512 | 7.230 ms | 6.19 | 0.58 | 1% | ok | 1.0x (13%) |
| factor | ldlt_bk | f64 | 512x512 | 4.892 ms | 9.15 | 0.86 | 2% | ok | 1.0x (13%) |
| factor | qr | f64 | 512x512 | 4.128 ms | 43.36 | 1.02 | 7% | ok | 1.4x (17%) |
| factor | lq | f64 | 512x512 | 16.729 ms | 10.70 | 0.25 | 2% | ok | 1.5x (19%) |
| factor | hessenberg | f64 | 512x512 | 157.639 ms | 2.84 | 0.03 | 0% | ok | 1.7x (21%) |
| factor | householder | f64 | 512x512 | 0.433 ms | 2.43 | 9.69 | 12%\* | ok | 3.8x (47%) |
| factor | inv | f64 | 512x512 | 46.017 ms | 5.83 | 0.09 | 1% | ok | 1.0x (12%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 2.740 ms | 32.66 | 1.53 | 5% | ok | 1.4x (17%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 1.678 ms | 13.33 | 0.62 | 2% | ok | 1.0x (13%) |
| eigen | eigen_symmetric | f64 | 256x256 | 57.587 ms | 2.62 | 0.02 | 0% | ok | 1.0x (13%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 736.830 ms | 0.20 | 0.00 | 0% | ok | 1.0x (13%) |
| eigen | eigenvalue | f64 | 256x256 | 17.396 ms | 9.64 | 0.06 | 2% | ok | 0.9x (12%) |
| eigen | schur | f64 | 256x256 | 22.238 ms | 18.86 | 0.05 | 3% | ok | 0.9x (12%) |
| eigen | svd | f64 | 256x256 | 6.184 ms | 59.69 | 0.17 | 10% | ok | 1.1x (14%) |
| eigen | expm | f64 | 256x256 | 8.680 ms | 28.99 | 0.12 | 5% | ok | 1.3x (16%) |
| eigen | sqrtm | f64 | 256x256 | 24.244 ms | 20.76 | 0.04 | 3% | ok | 0.9x (12%) |
| eigen | logm | f64 | 256x256 | 52.112 ms | 11.27 | 0.02 | 2% | ok | 1.0x (13%) |
| eigen | sylvester | f64 | 256x256 | 55.543 ms | 18.12 | 0.03 | 3% | ok | 1.0x (12%) |
| elementwise | exp | f64 | n=8388608 | 38.621 ms | 0.22 | 3.48 | 4% | ok | 1.0x (13%) |
| elementwise | log | f64 | n=8388608 | 45.293 ms | 0.19 | 2.96 | 4% | ok | 1.0x (13%) |
| elementwise | sin | f64 | n=8388608 | 59.072 ms | 0.14 | 2.27 | 3% | ok | 1.0x (13%) |
| elementwise | sqrt | f64 | n=8388608 | 28.505 ms | 0.29 | 4.71 | 6% | ok | 1.0x (13%) |
| elementwise | erf | f64 | n=8388608 | 201.195 ms | 0.04 | 0.67 | 1% | ok | 1.0x (13%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.110 ms | 23.71 | 246.64 | 298% ! | ok | 6.7x (84%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.902 ms | 2.90 | 30.19 | 36% | ok | 1.0x (13%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 1.316 ms | 31.83 | 66.92 | 81% | ok | 3.5x (44%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.750 ms | 0.69 | 2.42 | 3%\* | ok | 1.0x (13%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 440.603 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.525 ms | 1.32 | 10.92 | 13%\* | ok | 0.9x (11%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 14.372 ms | 0.78 | 0.05 | 0% | ok | 1.0x (13%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.634 ms | 0.45 | 0.03 | 0% | ok | 1.0x (13%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 8.425 ms | 1.33 | 0.09 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 38.888 ms | 0.58 | 0.02 | 0% | ok | 1.0x (13%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 44.566 ms | 0.50 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 20.579 ms | 1.09 | 0.04 | 0% | ok | 0.8x (10%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 25.597 ms | 0.07 | 0.01 | 0% | ok | 1.0x (13%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.258 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.873 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 56.644 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.181 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 14.980 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.052 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 11.889 ms | 0.94 | 0.06 | 0% | ok | 1.1x (13%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.259 ms | 2.92 | 11.69 | 14%\* | ok | 1.0x (12%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 3.970 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.018 ms | 2.78 | 0.18 | 0% | ok | 1.0x (13%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.256 ms | 2.95 | 11.81 | 14%\* | ok | 1.0x (12%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.045 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 35.530 ms | 0.63 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.616 ms | 1.23 | 4.91 | 6%\* | ok | 1.0x (13%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.362 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 39.021 ms | 0.57 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.609 ms | 1.24 | 4.97 | 6%\* | ok | 1.0x (13%) |
| direct | ref_cholmod | f64 | 96^2 grid, nnz 45696 | 5.829 ms | 1.92 | 0.13 | 0% | ok | 1.0x (12%) |
| direct | ref_cholmod.analyze | f64 | 96^2 grid, nnz 45696 | 1.829 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | ref_cholmod.factor | f64 | 96^2 grid, nnz 45696 | 3.521 ms | 3.18 | 0.21 | 1% | ok | 0.9x (12%) |
| direct | ref_cholmod.solve | f64 | 96^2 grid, nnz 45696 | 0.329 ms | 2.30 | 9.19 | 11%\* | ok | 1.0x (12%) |
| direct | ref_pardiso_spd | f64 | 96^2 grid, nnz 45696 | 3.197 ms | 3.50 | 0.23 | 1% | ok | 1.4x (18%) |
| direct | ref_pardiso_spd.analyze | f64 | 96^2 grid, nnz 45696 | 1.994 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| direct | ref_pardiso_spd.factor | f64 | 96^2 grid, nnz 45696 | 0.612 ms | 18.29 | 1.20 | 3% | ok | 3.1x (39%) |
| direct | ref_pardiso_spd.solve | f64 | 96^2 grid, nnz 45696 | 0.498 ms | 1.52 | 6.08 | 7%\* | ok | 0.9x (12%) |
| direct | ref_pardiso_lu | f64 | 96^2 grid, nnz 45696 | 5.579 ms | 4.01 | 0.13 | 1% | ok | 1.3x (17%) |
| direct | ref_pardiso_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.513 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | ref_pardiso_lu.factor | f64 | 96^2 grid, nnz 45696 | 1.215 ms | 18.41 | 0.60 | 3% | ok | 2.7x (33%) |
| direct | ref_pardiso_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.666 ms | 1.14 | 4.54 | 5%\* | ok | 0.9x (11%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 4.856 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 194.782 ms | 1.58 | 0.00 | 0% | ok | 1.1x (13%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.620 ms | 2.08 | 8.32 | 10%\* | ok | 0.9x (11%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 9.432 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 58.305 ms | 5.29 | 0.01 | 1% | ok | 1.0x (13%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.658 ms | 2.03 | 8.13 | 10%\* | ok | 0.9x (11%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.767 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 536.758 ms | 1.15 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.747 ms | 0.43 | 1.74 | 2%\* | ok | 1.0x (12%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.091 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 452.289 ms | 1.36 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.740 ms | 0.44 | 1.74 | 2%\* | ok | 1.0x (12%) |
| direct3d | ref_cholmod.analyze | f64 | 20^3 grid, nnz 53600 | 3.818 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | ref_cholmod.factor | f64 | 20^3 grid, nnz 53600 | 8.274 ms | 37.30 | 0.10 | 6% | ok | 1.4x (17%) |
| direct3d | ref_cholmod.solve | f64 | 20^3 grid, nnz 53600 | 0.509 ms | 6.62 | 26.49 | 32%\* | ok | 1.0x (12%) |
| direct3d | ref_pardiso_spd.analyze | f64 | 20^3 grid, nnz 53600 | 7.123 ms | 0.00 | 0.00 | n/a | ok | 1.1x (14%) |
| direct3d | ref_pardiso_spd.factor | f64 | 20^3 grid, nnz 53600 | 2.393 ms | 128.95 | 0.36 | 21% | ok | 4.0x (51%) |
| direct3d | ref_pardiso_spd.solve | f64 | 20^3 grid, nnz 53600 | 0.959 ms | 3.51 | 14.06 | 17%\* | ok | 0.9x (11%) |
| direct3d | ref_pardiso_lu.analyze | f64 | 20^3 grid, nnz 53600 | 8.131 ms | 0.00 | 0.00 | n/a | ok | 1.1x (14%) |
| direct3d | ref_pardiso_lu.factor | f64 | 20^3 grid, nnz 53600 | 5.536 ms | 111.48 | 0.15 | 19% | ok | 3.5x (43%) |
| direct3d | ref_pardiso_lu.solve | f64 | 20^3 grid, nnz 53600 | 1.160 ms | 2.91 | 11.62 | 14%\* | ok | 0.9x (11%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 30.533 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 33.801 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 22.406 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 12.318 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 14.712 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 13.790 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 27.078 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 24.631 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 13.953 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 17.782 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 16.305 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 15.748 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 18.626 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.039 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| pc | ilu_0 | f64 | 128^2 grid | 1.491 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ilut | f64 | 128^2 grid | 11.226 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ic_0 | f64 | 128^2 grid | 1.061 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ildl | f64 | 128^2 grid | 0.996 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ssor | f64 | 128^2 grid | 0.026 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.154 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.978 ms | 2.68 | 30.00 | 36% | ok | 1.0x (13%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.203 ms | 2.18 | 24.38 | 29% | ok | 1.0x (13%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.537 ms | 1.70 | 19.08 | 23% | ok | 1.0x (13%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.245 ms | 2.90 | 21.95 | 26% | ok | 1.0x (13%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 30.305 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 32.374 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 32.543 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 4.911 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| mixed | dot | f32>f64 | n=8388608 | 4.811 ms | 3.49 | 13.95 | 17% | ok | 1.0x (13%) |
| mixed | gemm | f32>f64 | 512x512x512 | 5.124 ms | 52.39 | 0.82 | 9% | ok | 7.6x (95%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.543 ms | 30.92 | 32.85 | 40%\* | ok | 1.0x (13%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.262 ms | 7.42 | 29.66 | n/a | ok | 1.0x (13%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.982 ms | 17.08 | 34.16 | n/a | ok | 1.0x (13%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.683 ms | 9.97 | 9.97 | n/a | ok | 1.0x (13%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.683 ms | 9.97 | 9.97 | n/a | ok | 1.0x (13%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 2.364 ms | 113.54 | 1.33 | n/a | ok | 7.4x (92%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 2.745 ms | 97.81 | 0.76 | n/a | ok | 7.6x (95%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 1.354 ms | 198.27 | 1.16 | n/a | ok | 7.6x (94%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 1.354 ms | 198.26 | 1.16 | n/a | ok | 7.6x (94%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 3.536 ms | 75.92 | 0.44 | n/a | ok | 7.6x (95%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

