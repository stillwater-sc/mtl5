## arduino-ventuno-q -- native, 1 thread, class medium

| | |
|---|---|
| CPU | 0xd4b (aarch64, 8 logical cores) |
| OS | Linux Ubuntu 24.04.5 LTS (6.8.0-1089-qcom) |
| compiler | GCC 13.3.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 16.4 GFLOP/s, f32 32.8 GFLOP/s |
| ... hardware, NEON | f64 16.4, f32 32.8 GFLOP/s |
| ... this build, scalar | f64 7.4, f32 8.2 GFLOP/s |
| bandwidth | read 17.7, update 19.9, triad 18.2 GB/s (ceiling 19.9) |
| last-level cache | 0 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 108% | 129% | 0 |
| blas2 | 10 | 73% | 87% | 0 |
| blas3 | 10 | 31% | 34% | 0 |
| factor | 12 | 13% | 33% | 0 |
| eigen | 10 | 15% | 23% | 0 |
| elementwise | 5 | 6% | 9% | 0 |
| sparse | 6 | 36% | 84% | 0 |
| direct | 19 | 2% | 9% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 12 | 3% | 10% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 59% | 67% | 0 |
| mg | 1 | 45% | 45% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 35% | 42% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 5.687 ms | 2.95 | 23.60 | 119% | ok |
| blas1 | dot | f32 | n=8388608 | 4.288 ms | 3.91 | 15.65 | 79% | ok |
| blas1 | axpy | f64 | n=8388608 | 7.868 ms | 2.13 | 25.59 | 129% | ok |
| blas1 | axpy | f32 | n=8388608 | 3.950 ms | 4.25 | 25.49 | 128% | ok |
| blas1 | scale | f64 | n=8388608 | 5.360 ms | 1.57 | 25.04 | 126% | ok |
| blas1 | two_norm | f64 | n=8388608 | 3.120 ms | 5.38 | 21.51 | 108% | ok |
| blas1 | one_norm | f64 | n=8388608 | 8.264 ms | 1.02 | 8.12 | 41% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 16.054 ms | 0.52 | 4.18 | 21% | ok |
| blas1 | sum | f64 | n=8388608 | 8.076 ms | 1.04 | 8.31 | 42% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 194.930 ms | 0.95 | 0.69 | 6% | ok |
| blas2 | gemv | f64 | n=4096 | 7.922 ms | 4.24 | 16.95 | 85% | ok |
| blas2 | gemv | f32 | n=4096 | 5.836 ms | 5.75 | 11.50 | 58% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 10.326 ms | 3.25 | 13.00 | 65% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 4.604 ms | 7.29 | 14.58 | 73% | ok |
| blas2 | symv | f64 | n=4096 | 11.711 ms | 2.87 | 5.74 | 29% | ok |
| blas2 | trmv | f64 | n=4096 | 4.546 ms | 3.69 | 14.78 | 74% | ok |
| blas2 | trmv | f32 | n=4096 | 3.219 ms | 5.21 | 10.43 | 53% | ok |
| blas2 | trsv | f64 | n=4096 | 4.529 ms | 3.70 | 14.83 | 75% | ok |
| blas2 | trsv | f32 | n=4096 | 3.105 ms | 5.40 | 10.82 | 54% | ok |
| blas2 | ger | f64 | n=4096 | 15.516 ms | 2.16 | 17.31 | 87% | ok |
| blas3 | gemm | f64 | 512x512x512 | 52.104 ms | 5.15 | 0.12 | 31% | ok |
| blas3 | gemm | f32 | 512x512x512 | 24.066 ms | 11.15 | 0.13 | 34% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 40.808 ms | 3.29 | 0.15 | 20% | ok |
| blas3 | symm | f64 | 512x512x512 | 52.403 ms | 5.12 | 0.12 | 31% | ok |
| blas3 | syrk | f64 | 512x512x512 | 41.097 ms | 3.27 | 0.10 | 20% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 81.979 ms | 3.27 | 0.08 | 20% | ok |
| blas3 | trmm | f64 | 512x512x512 | 26.069 ms | 5.15 | 0.20 | 31% | ok |
| blas3 | trsm | f64 | 512x512x512 | 26.835 ms | 5.00 | 0.20 | 30% | ok |
| blas3 | trsm | f32 | 512x512x512 | 12.143 ms | 11.05 | 0.22 | 34% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 30.207 ms | 0.18 | 1.41 | 7% | ok |
| factor | lu | f64 | 512x512 | 24.857 ms | 3.60 | 0.17 | 22% | ok |
| factor | lu | f32 | 512x512 | 12.760 ms | 7.01 | 0.16 | 21% | ok |
| factor | cholesky | f64 | 512x512 | 20.904 ms | 2.14 | 0.20 | 13% | ok |
| factor | cholesky | f32 | 512x512 | 19.655 ms | 2.28 | 0.11 | 7% | ok |
| factor | ldlt | f64 | 512x512 | 22.672 ms | 1.97 | 0.19 | 12% | ok |
| factor | ldlt_bk | f64 | 512x512 | 11.221 ms | 3.99 | 0.37 | 24% | ok |
| factor | qr | f64 | 512x512 | 252.409 ms | 0.71 | 0.02 | 4% | ok |
| factor | lq | f64 | 512x512 | 61.615 ms | 2.90 | 0.07 | 18% | ok |
| factor | hessenberg | f64 | 512x512 | 349.783 ms | 1.28 | 0.01 | 8% | ok |
| factor | householder | f64 | 512x512 | 1.566 ms | 0.67 | 2.68 | 13% | ok |
| factor | inv | f64 | 512x512 | 149.936 ms | 1.79 | 0.03 | 11% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 16.714 ms | 5.35 | 0.25 | 33% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 39.920 ms | 0.56 | 0.03 | 3% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 97.232 ms | 1.55 | 0.01 | 9% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 606.524 ms | 0.25 | 0.00 | 2% | ok |
| eigen | eigenvalue | f64 | 256x256 | 67.156 ms | 2.50 | 0.02 | 15% | ok |
| eigen | schur | f64 | 256x256 | 149.838 ms | 2.80 | 0.01 | 17% | ok |
| eigen | svd | f64 | 256x256 | 230.733 ms | 1.60 | 0.00 | 10% | ok |
| eigen | expm | f64 | 256x256 | 66.959 ms | 3.76 | 0.02 | 23% | ok |
| eigen | sqrtm | f64 | 256x256 | 174.671 ms | 2.88 | 0.01 | 18% | ok |
| eigen | logm | f64 | 256x256 | 370.094 ms | 1.59 | 0.00 | 10% | ok |
| eigen | sylvester | f64 | 256x256 | 371.660 ms | 2.71 | 0.00 | 17% | ok |
| elementwise | exp | f64 | n=8388608 | 88.055 ms | 0.10 | 1.52 | 8% | ok |
| elementwise | log | f64 | n=8388608 | 108.987 ms | 0.08 | 1.23 | 6% | ok |
| elementwise | sin | f64 | n=8388608 | 149.616 ms | 0.06 | 0.90 | 5% | ok |
| elementwise | sqrt | f64 | n=8388608 | 71.499 ms | 0.12 | 1.88 | 9% | ok |
| elementwise | erf | f64 | n=8388608 | 116.128 ms | 0.07 | 1.16 | 6% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 1.627 ms | 1.61 | 16.74 | 84% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 2.156 ms | 1.21 | 12.63 | 64% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 12.201 ms | 3.43 | 7.22 | 36% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 13.034 ms | 0.25 | 0.88 | 4% | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 1146.393 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 9.022 ms | 0.22 | 1.85 | 9% | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 37.223 ms | 0.30 | 0.02 | 2% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 64.506 ms | 0.17 | 0.01 | 1% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 26.409 ms | 0.42 | 0.03 | 3% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 102.909 ms | 0.22 | 0.01 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 121.782 ms | 0.18 | 0.01 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 43.297 ms | 0.52 | 0.02 | 3% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 72.630 ms | 0.03 | 0.00 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 8.483 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 13.683 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 124.899 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.598 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 42.663 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 5.545 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 30.096 ms | 0.37 | 0.02 | 2% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 1.862 ms | 0.41 | 1.62 | 8% | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 12.095 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 11.802 ms | 0.95 | 0.06 | 6% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 1.782 ms | 0.42 | 1.70 | 9% | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 5.451 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 87.737 ms | 0.26 | 0.01 | 2% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 5.829 ms | 0.13 | 0.52 | 3% | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 8.775 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 103.078 ms | 0.22 | 0.01 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 5.895 ms | 0.13 | 0.51 | 3% | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 11.909 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 674.191 ms | 0.46 | 0.00 | 3% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 7.681 ms | 0.44 | 1.75 | 9% | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 27.625 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 182.661 ms | 1.69 | 0.00 | 10% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 7.760 ms | 0.43 | 1.74 | 9% | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 11.936 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1732.582 ms | 0.36 | 0.00 | 2% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 30.290 ms | 0.11 | 0.44 | 2% | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 17.055 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 1192.332 ms | 0.52 | 0.00 | 3% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 30.595 ms | 0.11 | 0.44 | 2% | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 71.248 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 117.966 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 54.204 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 29.128 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 34.646 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 34.352 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 63.551 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 63.850 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 34.700 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 39.168 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 36.231 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 34.952 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 41.153 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.112 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 5.068 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 30.823 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 3.126 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 3.030 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.078 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.805 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 2.198 ms | 1.19 | 13.34 | 67% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.506 ms | 1.04 | 11.70 | 59% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.976 ms | 0.88 | 9.85 | 50% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 32.326 ms | 1.19 | 8.99 | 45% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 232.776 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 235.199 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 150.767 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 13.322 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 8.080 ms | 2.08 | 8.31 | 42% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 48.752 ms | 5.51 | 0.09 | 34% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 2.940 ms | 5.71 | 6.06 | 35% | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.859 ms | 5.87 | 23.47 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 1.399 ms | 12.00 | 23.99 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 3.655 ms | 4.59 | 4.59 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.171 ms | 14.33 | 14.33 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 24.632 ms | 10.90 | 0.13 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 26.361 ms | 10.18 | 0.08 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 20.330 ms | 13.20 | 0.08 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 20.330 ms | 13.20 | 0.08 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 38.485 ms | 6.98 | 0.04 | n/a | ok |

