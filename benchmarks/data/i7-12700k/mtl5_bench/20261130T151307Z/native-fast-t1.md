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

