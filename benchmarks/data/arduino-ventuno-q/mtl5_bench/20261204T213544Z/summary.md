# mtl5_bench platform characterization

Class `medium`, variants native native-fast blas, threads 1,4, CPUs 0,1,2,3, clock policy not applied (NO_CLOCK_POLICY=1), 2026-12-04T21:57:16Z.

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

## arduino-ventuno-q -- native, 4 threads, class medium

| | |
|---|---|
| CPU | 0xd4b (aarch64, 8 logical cores) |
| OS | Linux Ubuntu 24.04.5 LTS (6.8.0-1089-qcom) |
| compiler | GCC 13.3.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 66.2 GFLOP/s, f32 132.3 GFLOP/s |
| ... hardware, NEON | f64 66.2, f32 132.3 GFLOP/s |
| ... this build, scalar | f64 33.2, f32 33.1 GFLOP/s |
| bandwidth | read 23.0, update 24.4, triad 22.5 GB/s (ceiling 24.4) |
| last-level cache | 0 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 98% | 110% | 0 | 27% |
| blas2 | 10 | 63% | 87% | 0 | 26% |
| blas3 | 10 | 8% | 17% | 0 | 27% |
| factor | 12 | 5% | 37% | 0 | 28% |
| eigen | 10 | 4% | 9% | 0 | 28% |
| elementwise | 5 | 5% | 8% | 0 | 27% |
| sparse | 6 | 57% | 93% | 0 | 29% |
| direct | 19 | 1% | 6% | 0 | 27% |
| ordering | 5 | n/a | n/a | 0 | 28% |
| direct3d | 12 | 2% | 7% | 0 | 27% |
| krylov | 13 | n/a | n/a | 0 | 27% |
| pc | 7 | n/a | n/a | 0 | 27% |
| smoother | 3 | 51% | 58% | 0 | 26% |
| mg | 1 | 34% | 34% | 0 | 23% |
| sparse_eig | 4 | n/a | n/a | 0 | 28% |
| mixed | 3 | 33% | 38% | 0 | 28% |
| integer | 9 | n/a | n/a | 0 | 52% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 5.581 ms | 3.01 | 24.05 | 98% | ok | 1.0x (25%) |
| blas1 | dot | f32 | n=8388608 | 2.837 ms | 5.91 | 23.66 | 97% | ok | 1.5x (38%) |
| blas1 | axpy | f64 | n=8388608 | 8.113 ms | 2.07 | 24.82 | 102% | ok | 1.0x (24%) |
| blas1 | axpy | f32 | n=8388608 | 4.026 ms | 4.17 | 25.00 | 102% | ok | 1.0x (25%) |
| blas1 | scale | f64 | n=8388608 | 5.011 ms | 1.67 | 26.79 | 110% | ok | 1.1x (27%) |
| blas1 | two_norm | f64 | n=8388608 | 2.620 ms | 6.40 | 25.62 | 105% | ok | 1.2x (30%) |
| blas1 | one_norm | f64 | n=8388608 | 7.902 ms | 1.06 | 8.49 | 35% | ok | 1.0x (26%) |
| blas1 | infinity_norm | f64 | n=8388608 | 14.575 ms | 0.58 | 4.60 | 19% | ok | 1.1x (28%) |
| blas1 | sum | f64 | n=8388608 | 7.538 ms | 1.11 | 8.90 | 36% | ok | 1.1x (27%) |
| blas1 | dot_k3 | f64 | n=8388608 | 178.654 ms | 1.03 | 0.75 | 3% | ok | 1.1x (27%) |
| blas2 | gemv | f64 | n=4096 | 6.788 ms | 4.94 | 19.78 | 81% | ok | 1.2x (29%) |
| blas2 | gemv | f32 | n=4096 | 3.159 ms | 10.62 | 21.25 | 87% | ok | 1.8x (46%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 7.953 ms | 4.22 | 16.88 | 69% | ok | 1.3x (32%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 5.668 ms | 5.92 | 11.85 | 49% | ok | 0.8x (20%) |
| blas2 | symv | f64 | n=4096 | 11.689 ms | 2.87 | 5.75 | 24% | ok | 1.0x (25%) |
| blas2 | trmv | f64 | n=4096 | 4.375 ms | 3.83 | 15.35 | 63% | ok | 1.0x (26%) |
| blas2 | trmv | f32 | n=4096 | 3.057 ms | 5.49 | 10.99 | 45% | ok | 1.1x (26%) |
| blas2 | trsv | f64 | n=4096 | 4.467 ms | 3.76 | 15.04 | 62% | ok | 1.0x (25%) |
| blas2 | trsv | f32 | n=4096 | 2.972 ms | 5.64 | 11.30 | 46% | ok | 1.0x (26%) |
| blas2 | ger | f64 | n=4096 | 14.518 ms | 2.31 | 18.49 | 76% | ok | 1.1x (27%) |
| blas3 | gemm | f64 | 512x512x512 | 26.906 ms | 9.98 | 0.23 | 15% | ok | 1.9x (48%) |
| blas3 | gemm | f32 | 512x512x512 | 11.709 ms | 22.93 | 0.27 | 17% | ok | 2.1x (51%) |
| blas3 | gemmt | f64 | 512x512x512 | 39.035 ms | 3.44 | 0.16 | 5% | ok | 1.0x (26%) |
| blas3 | symm | f64 | 512x512x512 | 47.981 ms | 5.59 | 0.13 | 8% | ok | 1.1x (27%) |
| blas3 | syrk | f64 | 512x512x512 | 38.656 ms | 3.47 | 0.11 | 5% | ok | 1.1x (27%) |
| blas3 | syr2k | f64 | 512x512x512 | 80.557 ms | 3.33 | 0.08 | 5% | ok | 1.0x (25%) |
| blas3 | trmm | f64 | 512x512x512 | 24.296 ms | 5.52 | 0.22 | 8% | ok | 1.1x (27%) |
| blas3 | trsm | f64 | 512x512x512 | 24.482 ms | 5.48 | 0.21 | 8% | ok | 1.1x (27%) |
| blas3 | trsm | f32 | 512x512x512 | 11.195 ms | 11.99 | 0.23 | 9% | ok | 1.1x (27%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 28.434 ms | 0.19 | 1.49 | 6% | ok | 1.1x (27%) |
| factor | lu | f64 | 512x512 | 19.985 ms | 4.48 | 0.21 | 7% | ok | 1.2x (31%) |
| factor | lu | f32 | 512x512 | 12.415 ms | 7.21 | 0.17 | 5% | ok | 1.0x (26%) |
| factor | cholesky | f64 | 512x512 | 19.100 ms | 2.34 | 0.22 | 4% | ok | 1.1x (27%) |
| factor | cholesky | f32 | 512x512 | 17.633 ms | 2.54 | 0.12 | 2% | ok | 1.1x (28%) |
| factor | ldlt | f64 | 512x512 | 20.574 ms | 2.17 | 0.20 | 3% | ok | 1.1x (28%) |
| factor | ldlt_bk | f64 | 512x512 | 10.359 ms | 4.32 | 0.40 | 7% | ok | 1.1x (27%) |
| factor | qr | f64 | 512x512 | 148.984 ms | 1.20 | 0.03 | 2% | ok | 1.7x (42%) |
| factor | lq | f64 | 512x512 | 38.459 ms | 4.65 | 0.11 | 7% | ok | 1.6x (40%) |
| factor | hessenberg | f64 | 512x512 | 201.724 ms | 2.22 | 0.02 | 3% | ok | 1.7x (43%) |
| factor | householder | f64 | 512x512 | 0.465 ms | 2.26 | 9.03 | 37% | ok | 3.4x (84%) |
| factor | inv | f64 | 512x512 | 131.743 ms | 2.04 | 0.03 | 3% | ok | 1.1x (28%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 15.601 ms | 5.74 | 0.27 | 9% | ok | 1.1x (27%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 35.949 ms | 0.62 | 0.03 | 1% | ok | 1.1x (28%) |
| eigen | eigen_symmetric | f64 | 256x256 | 87.546 ms | 1.72 | 0.01 | 3% | ok | 1.1x (28%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 532.613 ms | 0.28 | 0.00 | 0% | ok | 1.1x (28%) |
| eigen | eigenvalue | f64 | 256x256 | 60.402 ms | 2.78 | 0.02 | 4% | ok | 1.1x (28%) |
| eigen | schur | f64 | 256x256 | 134.632 ms | 3.12 | 0.01 | 5% | ok | 1.1x (28%) |
| eigen | svd | f64 | 256x256 | 206.292 ms | 1.79 | 0.01 | 3% | ok | 1.1x (28%) |
| eigen | expm | f64 | 256x256 | 43.154 ms | 5.83 | 0.02 | 9% | ok | 1.6x (39%) |
| eigen | sqrtm | f64 | 256x256 | 152.301 ms | 3.30 | 0.01 | 5% | ok | 1.1x (29%) |
| eigen | logm | f64 | 256x256 | 305.612 ms | 1.92 | 0.00 | 3% | ok | 1.2x (30%) |
| eigen | sylvester | f64 | 256x256 | 322.853 ms | 3.12 | 0.00 | 5% | ok | 1.2x (29%) |
| elementwise | exp | f64 | n=8388608 | 81.219 ms | 0.10 | 1.65 | 7% | ok | 1.1x (27%) |
| elementwise | log | f64 | n=8388608 | 100.207 ms | 0.08 | 1.34 | 5% | ok | 1.1x (27%) |
| elementwise | sin | f64 | n=8388608 | 135.706 ms | 0.06 | 0.99 | 4% | ok | 1.1x (28%) |
| elementwise | sqrt | f64 | n=8388608 | 65.522 ms | 0.13 | 2.05 | 8% | ok | 1.1x (27%) |
| elementwise | erf | f64 | n=8388608 | 107.122 ms | 0.08 | 1.25 | 5% | ok | 1.1x (27%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 1.197 ms | 2.19 | 22.74 | 93% | ok | 1.4x (34%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 1.947 ms | 1.34 | 13.99 | 57% | ok | 1.1x (28%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 6.181 ms | 6.78 | 14.25 | 58% | ok | 2.0x (49%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 11.743 ms | 0.28 | 0.98 | 4% | ok | 1.1x (28%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 997.779 ms | 0.00 | 0.00 | n/a | ok | 1.1x (29%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 9.330 ms | 0.22 | 1.78 | 7% | ok | 1.0x (24%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 34.311 ms | 0.33 | 0.02 | 0% | ok | 1.1x (27%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 58.556 ms | 0.19 | 0.01 | 0% | ok | 1.1x (28%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 24.884 ms | 0.45 | 0.03 | 1% | ok | 1.1x (27%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 95.189 ms | 0.24 | 0.01 | 0% | ok | 1.1x (27%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 111.353 ms | 0.20 | 0.01 | 0% | ok | 1.1x (27%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 39.846 ms | 0.56 | 0.02 | 1% | ok | 1.1x (27%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 65.403 ms | 0.03 | 0.00 | 0% | ok | 1.1x (28%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 7.838 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 12.355 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 112.288 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.533 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 39.099 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 5.122 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 26.792 ms | 0.42 | 0.03 | 1% | ok | 1.1x (28%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 2.358 ms | 0.32 | 1.28 | 5% | ok | 0.8x (20%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 11.529 ms | 0.00 | 0.00 | n/a | ok | 1.0x (26%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 10.905 ms | 1.03 | 0.07 | 2% | ok | 1.1x (27%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 2.126 ms | 0.36 | 1.42 | 6% | ok | 0.8x (21%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 5.095 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 81.080 ms | 0.28 | 0.01 | 0% | ok | 1.1x (27%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 5.749 ms | 0.13 | 0.53 | 2% | ok | 1.0x (25%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 8.083 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 94.308 ms | 0.24 | 0.01 | 0% | ok | 1.1x (27%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 5.771 ms | 0.13 | 0.52 | 2% | ok | 1.0x (26%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 10.732 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 623.252 ms | 0.50 | 0.00 | 1% | ok | 1.1x (27%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 7.974 ms | 0.42 | 1.69 | 7% | ok | 1.0x (24%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 25.447 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 166.808 ms | 1.85 | 0.01 | 3% | ok | 1.1x (27%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 8.142 ms | 0.41 | 1.66 | 7% | ok | 1.0x (24%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 10.755 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1614.221 ms | 0.38 | 0.00 | 1% | ok | 1.1x (27%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 29.540 ms | 0.11 | 0.46 | 2% | ok | 1.0x (26%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 15.187 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 1125.366 ms | 0.55 | 0.00 | 1% | ok | 1.1x (26%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 28.771 ms | 0.12 | 0.47 | 2% | ok | 1.1x (27%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 64.468 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 109.112 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 49.224 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 26.978 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 32.127 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 31.316 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 56.418 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 58.446 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 31.620 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 36.144 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 33.228 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 32.386 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 38.131 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.106 ms | 0.00 | 0.00 | n/a | ok | 1.1x (26%) |
| pc | ilu_0 | f64 | 128^2 grid | 4.728 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| pc | ilut | f64 | 128^2 grid | 27.615 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| pc | ic_0 | f64 | 128^2 grid | 2.934 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| pc | ildl | f64 | 128^2 grid | 2.837 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| pc | ssor | f64 | 128^2 grid | 0.075 ms | 0.00 | 0.00 | n/a | ok | 1.0x (26%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.635 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 2.078 ms | 1.26 | 14.11 | 58% | ok | 1.1x (26%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.371 ms | 1.10 | 12.37 | 51% | ok | 1.1x (26%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.769 ms | 0.95 | 10.59 | 43% | ok | 1.1x (27%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 34.872 ms | 1.10 | 8.34 | 34% | ok | 0.9x (23%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 213.978 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 214.970 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 135.378 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 12.010 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| mixed | dot | f32>f64 | n=8388608 | 7.320 ms | 2.29 | 9.17 | 38% | ok | 1.1x (28%) |
| mixed | gemm | f32>f64 | 512x512x512 | 12.337 ms | 21.76 | 0.34 | 33% | ok | 4.0x (99%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 2.654 ms | 6.32 | 6.72 | 28% | ok | 1.1x (28%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.824 ms | 5.94 | 23.76 | n/a | ok | 1.0x (25%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 1.383 ms | 12.13 | 24.26 | n/a | ok | 1.0x (25%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 3.285 ms | 5.11 | 5.11 | n/a | ok | 1.1x (28%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.059 ms | 15.84 | 15.84 | n/a | ok | 1.1x (28%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 11.849 ms | 22.66 | 0.27 | n/a | ok | 2.1x (52%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 6.683 ms | 40.16 | 0.31 | n/a | ok | 3.9x (99%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 5.144 ms | 52.18 | 0.31 | n/a | ok | 4.0x (99%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 5.143 ms | 52.20 | 0.31 | n/a | ok | 4.0x (99%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 9.754 ms | 27.52 | 0.16 | n/a | ok | 3.9x (99%) |

## arduino-ventuno-q -- native-fast, 1 thread, class medium

| | |
|---|---|
| CPU | 0xd4b (aarch64, 8 logical cores) |
| OS | Linux Ubuntu 24.04.5 LTS (6.8.0-1089-qcom) |
| compiler | GCC 13.3.0 |
| build | ` -O3 -DNDEBUG [MTL5_NATIVE_ARCH=ON: -march=armv8.2-a+dotprod+fp16+rcpc -mtune=cortex-a78c]`, SIMD NEON_WITHOUT_AES |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 16.4 GFLOP/s, f32 32.8 GFLOP/s |
| ... hardware, NEON | f64 16.4, f32 32.7 GFLOP/s |
| ... this build, NEON_WITHOUT_AES | f64 16.4, f32 32.8 GFLOP/s |
| bandwidth | read 16.8, update 19.4, triad 18.2 GB/s (ceiling 19.4) |
| last-level cache | 0 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 120% | 132% | 0 |
| blas2 | 10 | 83% | 94% | 0 |
| blas3 | 10 | 49% | 59% | 0 |
| factor | 12 | 14% | 32% | 0 |
| eigen | 10 | 15% | 32% | 0 |
| elementwise | 5 | 6% | 10% | 0 |
| sparse | 6 | 38% | 85% | 0 |
| direct | 19 | 2% | 9% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 12 | 3% | 10% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 60% | 70% | 0 |
| mg | 1 | 46% | 46% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 85% | 135% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 5.763 ms | 2.91 | 23.29 | 120% | ok |
| blas1 | dot | f32 | n=8388608 | 2.887 ms | 5.81 | 23.25 | 120% | ok |
| blas1 | axpy | f64 | n=8388608 | 7.901 ms | 2.12 | 25.48 | 132% | ok |
| blas1 | axpy | f32 | n=8388608 | 3.980 ms | 4.22 | 25.29 | 131% | ok |
| blas1 | scale | f64 | n=8388608 | 5.251 ms | 1.60 | 25.56 | 132% | ok |
| blas1 | two_norm | f64 | n=8388608 | 3.077 ms | 5.45 | 21.81 | 113% | ok |
| blas1 | one_norm | f64 | n=8388608 | 8.842 ms | 0.95 | 7.59 | 39% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 17.408 ms | 0.48 | 3.86 | 20% | ok |
| blas1 | sum | f64 | n=8388608 | 8.232 ms | 1.02 | 8.15 | 42% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 190.019 ms | 0.97 | 0.71 | 6% | ok |
| blas2 | gemv | f64 | n=4096 | 8.341 ms | 4.02 | 16.10 | 83% | ok |
| blas2 | gemv | f32 | n=4096 | 4.117 ms | 8.15 | 16.31 | 84% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 7.713 ms | 4.35 | 17.41 | 90% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 4.045 ms | 8.30 | 16.60 | 86% | ok |
| blas2 | symv | f64 | n=4096 | 11.593 ms | 2.89 | 5.79 | 30% | ok |
| blas2 | trmv | f64 | n=4096 | 4.673 ms | 3.59 | 14.37 | 74% | ok |
| blas2 | trmv | f32 | n=4096 | 2.738 ms | 6.13 | 12.27 | 63% | ok |
| blas2 | trsv | f64 | n=4096 | 5.040 ms | 3.33 | 13.33 | 69% | ok |
| blas2 | trsv | f32 | n=4096 | 2.803 ms | 5.99 | 11.98 | 62% | ok |
| blas2 | ger | f64 | n=4096 | 14.694 ms | 2.28 | 18.27 | 94% | ok |
| blas3 | gemm | f64 | 512x512x512 | 28.764 ms | 9.33 | 0.22 | 57% | ok |
| blas3 | gemm | f32 | 512x512x512 | 13.799 ms | 19.45 | 0.23 | 59% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 17.963 ms | 7.47 | 0.35 | 46% | ok |
| blas3 | symm | f64 | 512x512x512 | 28.881 ms | 9.29 | 0.22 | 57% | ok |
| blas3 | syrk | f64 | 512x512x512 | 16.574 ms | 8.10 | 0.25 | 49% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 32.808 ms | 8.18 | 0.19 | 50% | ok |
| blas3 | trmm | f64 | 512x512x512 | 18.154 ms | 7.39 | 0.29 | 45% | ok |
| blas3 | trsm | f64 | 512x512x512 | 18.079 ms | 7.42 | 0.29 | 45% | ok |
| blas3 | trsm | f32 | 512x512x512 | 8.578 ms | 15.65 | 0.31 | 48% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 31.174 ms | 0.17 | 1.36 | 7% | ok |
| factor | lu | f64 | 512x512 | 24.429 ms | 3.66 | 0.17 | 22% | ok |
| factor | lu | f32 | 512x512 | 13.330 ms | 6.71 | 0.16 | 20% | ok |
| factor | cholesky | f64 | 512x512 | 22.547 ms | 1.98 | 0.19 | 12% | ok |
| factor | cholesky | f32 | 512x512 | 21.042 ms | 2.13 | 0.10 | 6% | ok |
| factor | ldlt | f64 | 512x512 | 21.378 ms | 2.09 | 0.20 | 13% | ok |
| factor | ldlt_bk | f64 | 512x512 | 11.296 ms | 3.96 | 0.37 | 24% | ok |
| factor | qr | f64 | 512x512 | 244.678 ms | 0.73 | 0.02 | 4% | ok |
| factor | lq | f64 | 512x512 | 61.204 ms | 2.92 | 0.07 | 18% | ok |
| factor | hessenberg | f64 | 512x512 | 343.394 ms | 1.30 | 0.01 | 8% | ok |
| factor | householder | f64 | 512x512 | 1.505 ms | 0.70 | 2.79 | 14% | ok |
| factor | inv | f64 | 512x512 | 146.707 ms | 1.83 | 0.03 | 11% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 16.844 ms | 5.31 | 0.25 | 32% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 39.928 ms | 0.56 | 0.03 | 3% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 99.049 ms | 1.52 | 0.01 | 9% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 591.430 ms | 0.26 | 0.00 | 2% | ok |
| eigen | eigenvalue | f64 | 256x256 | 67.636 ms | 2.48 | 0.02 | 15% | ok |
| eigen | schur | f64 | 256x256 | 152.729 ms | 2.75 | 0.01 | 17% | ok |
| eigen | svd | f64 | 256x256 | 230.258 ms | 1.60 | 0.00 | 10% | ok |
| eigen | expm | f64 | 256x256 | 47.921 ms | 5.25 | 0.02 | 32% | ok |
| eigen | sqrtm | f64 | 256x256 | 171.308 ms | 2.94 | 0.01 | 18% | ok |
| eigen | logm | f64 | 256x256 | 334.435 ms | 1.76 | 0.00 | 11% | ok |
| eigen | sylvester | f64 | 256x256 | 365.147 ms | 2.76 | 0.00 | 17% | ok |
| elementwise | exp | f64 | n=8388608 | 86.745 ms | 0.10 | 1.55 | 8% | ok |
| elementwise | log | f64 | n=8388608 | 106.979 ms | 0.08 | 1.25 | 6% | ok |
| elementwise | sin | f64 | n=8388608 | 145.534 ms | 0.06 | 0.92 | 5% | ok |
| elementwise | sqrt | f64 | n=8388608 | 70.348 ms | 0.12 | 1.91 | 10% | ok |
| elementwise | erf | f64 | n=8388608 | 115.704 ms | 0.07 | 1.16 | 6% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 1.658 ms | 1.58 | 16.43 | 85% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 2.116 ms | 1.24 | 12.87 | 66% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 12.022 ms | 3.48 | 7.32 | 38% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 13.218 ms | 0.25 | 0.87 | 4% | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 1068.216 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 8.856 ms | 0.23 | 1.88 | 10% | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 37.658 ms | 0.30 | 0.02 | 2% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 66.376 ms | 0.17 | 0.01 | 1% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 26.494 ms | 0.42 | 0.03 | 3% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 102.619 ms | 0.22 | 0.01 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 121.281 ms | 0.18 | 0.01 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 42.878 ms | 0.52 | 0.02 | 3% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 86.320 ms | 0.02 | 0.00 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 8.842 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 13.841 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 125.997 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.578 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 42.841 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 5.599 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 29.676 ms | 0.38 | 0.02 | 2% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 1.841 ms | 0.41 | 1.64 | 8% | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 12.090 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 11.965 ms | 0.93 | 0.06 | 6% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 1.728 ms | 0.44 | 1.75 | 9% | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 5.541 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 88.076 ms | 0.25 | 0.01 | 2% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 5.749 ms | 0.13 | 0.53 | 3% | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 8.961 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 102.781 ms | 0.22 | 0.01 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 5.766 ms | 0.13 | 0.52 | 3% | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 12.206 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 669.760 ms | 0.46 | 0.00 | 3% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 7.531 ms | 0.45 | 1.79 | 9% | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 28.126 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 189.658 ms | 1.63 | 0.00 | 10% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 7.437 ms | 0.45 | 1.81 | 9% | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 11.956 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1778.060 ms | 0.35 | 0.00 | 2% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 28.309 ms | 0.12 | 0.48 | 2% | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 17.098 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 1204.055 ms | 0.51 | 0.00 | 3% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 28.310 ms | 0.12 | 0.48 | 2% | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 71.135 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 116.763 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 53.956 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 29.348 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 34.610 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 34.382 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 62.355 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 63.798 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 34.595 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 38.940 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 35.936 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 34.806 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 40.761 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.111 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 5.012 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 30.597 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 3.103 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 2.983 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.082 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.796 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 2.177 ms | 1.20 | 13.47 | 70% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.509 ms | 1.04 | 11.69 | 60% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.972 ms | 0.88 | 9.87 | 51% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 32.389 ms | 1.19 | 8.97 | 46% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 230.683 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 238.565 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 146.557 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 13.166 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 4.063 ms | 4.13 | 16.52 | 85% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 41.507 ms | 6.47 | 0.10 | 39% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.759 ms | 22.10 | 23.48 | 135% | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 3.107 ms | 5.40 | 21.60 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 1.402 ms | 11.97 | 23.94 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.701 ms | 23.92 | 23.92 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.529 ms | 10.97 | 10.97 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 17.356 ms | 15.47 | 0.18 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 16.722 ms | 16.05 | 0.13 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 16.626 ms | 16.15 | 0.09 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 3.718 ms | 72.20 | 0.42 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 13.186 ms | 20.36 | 0.12 | n/a | ok |

## arduino-ventuno-q -- native-fast, 4 threads, class medium

| | |
|---|---|
| CPU | 0xd4b (aarch64, 8 logical cores) |
| OS | Linux Ubuntu 24.04.5 LTS (6.8.0-1089-qcom) |
| compiler | GCC 13.3.0 |
| build | ` -O3 -DNDEBUG [MTL5_NATIVE_ARCH=ON: -march=armv8.2-a+dotprod+fp16+rcpc -mtune=cortex-a78c]`, SIMD NEON_WITHOUT_AES |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 66.2 GFLOP/s, f32 132.4 GFLOP/s |
| ... hardware, NEON | f64 66.2, f32 132.3 GFLOP/s |
| ... this build, NEON_WITHOUT_AES | f64 66.1, f32 132.4 GFLOP/s |
| bandwidth | read 22.7, update 24.4, triad 22.2 GB/s (ceiling 24.4) |
| last-level cache | 0 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 98% | 113% | 0 | 27% |
| blas2 | 10 | 57% | 88% | 0 | 26% |
| blas3 | 10 | 34% | 56% | 0 | 76% |
| factor | 12 | 5% | 40% | 0 | 28% |
| eigen | 10 | 4% | 11% | 0 | 28% |
| elementwise | 5 | 6% | 8% | 0 | 27% |
| sparse | 6 | 56% | 93% | 0 | 28% |
| direct | 19 | 1% | 6% | 0 | 27% |
| ordering | 5 | n/a | n/a | 0 | 27% |
| direct3d | 12 | 2% | 7% | 0 | 27% |
| krylov | 13 | n/a | n/a | 0 | 27% |
| pc | 7 | n/a | n/a | 0 | 27% |
| smoother | 3 | 51% | 57% | 0 | 27% |
| mg | 1 | 34% | 34% | 0 | 23% |
| sparse_eig | 4 | n/a | n/a | 0 | 28% |
| mixed | 3 | 74% | 100% | 0 | 27% |
| integer | 9 | n/a | n/a | 0 | 97% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 5.587 ms | 3.00 | 24.02 | 99% | ok | 1.0x (26%) |
| blas1 | dot | f32 | n=8388608 | 2.817 ms | 5.96 | 23.83 | 98% | ok | 1.0x (26%) |
| blas1 | axpy | f64 | n=8388608 | 8.077 ms | 2.08 | 24.92 | 102% | ok | 1.0x (24%) |
| blas1 | axpy | f32 | n=8388608 | 4.196 ms | 4.00 | 23.99 | 98% | ok | 0.9x (24%) |
| blas1 | scale | f64 | n=8388608 | 4.894 ms | 1.71 | 27.42 | 113% | ok | 1.1x (27%) |
| blas1 | two_norm | f64 | n=8388608 | 2.644 ms | 6.35 | 25.38 | 104% | ok | 1.2x (29%) |
| blas1 | one_norm | f64 | n=8388608 | 8.152 ms | 1.03 | 8.23 | 34% | ok | 1.1x (27%) |
| blas1 | infinity_norm | f64 | n=8388608 | 15.684 ms | 0.53 | 4.28 | 18% | ok | 1.1x (28%) |
| blas1 | sum | f64 | n=8388608 | 7.712 ms | 1.09 | 8.70 | 36% | ok | 1.1x (27%) |
| blas1 | dot_k3 | f64 | n=8388608 | 178.923 ms | 1.03 | 0.75 | 3% | ok | 1.1x (27%) |
| blas2 | gemv | f64 | n=4096 | 6.692 ms | 5.01 | 20.07 | 82% | ok | 1.2x (31%) |
| blas2 | gemv | f32 | n=4096 | 3.120 ms | 10.75 | 21.52 | 88% | ok | 1.3x (33%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 7.760 ms | 4.32 | 17.30 | 71% | ok | 1.0x (25%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 4.803 ms | 6.99 | 13.98 | 57% | ok | 0.8x (21%) |
| blas2 | symv | f64 | n=4096 | 11.651 ms | 2.88 | 5.77 | 24% | ok | 1.0x (25%) |
| blas2 | trmv | f64 | n=4096 | 4.807 ms | 3.49 | 13.97 | 57% | ok | 1.0x (24%) |
| blas2 | trmv | f32 | n=4096 | 2.659 ms | 6.31 | 12.63 | 52% | ok | 1.0x (26%) |
| blas2 | trsv | f64 | n=4096 | 4.920 ms | 3.41 | 13.65 | 56% | ok | 1.0x (26%) |
| blas2 | trsv | f32 | n=4096 | 2.705 ms | 6.20 | 12.42 | 51% | ok | 1.0x (26%) |
| blas2 | ger | f64 | n=4096 | 14.552 ms | 2.31 | 18.45 | 76% | ok | 1.0x (25%) |
| blas3 | gemm | f64 | 512x512x512 | 7.386 ms | 36.34 | 0.85 | 55% | ok | 3.9x (97%) |
| blas3 | gemm | f32 | 512x512x512 | 3.611 ms | 74.33 | 0.87 | 56% | ok | 3.8x (96%) |
| blas3 | gemmt | f64 | 512x512x512 | 5.889 ms | 22.79 | 1.07 | 34% | ok | 3.1x (76%) |
| blas3 | symm | f64 | 512x512x512 | 13.776 ms | 19.49 | 0.46 | 29% | ok | 2.1x (52%) |
| blas3 | syrk | f64 | 512x512x512 | 5.311 ms | 25.27 | 0.79 | 38% | ok | 3.1x (78%) |
| blas3 | syr2k | f64 | 512x512x512 | 10.503 ms | 25.56 | 0.60 | 39% | ok | 3.1x (78%) |
| blas3 | trmm | f64 | 512x512x512 | 7.687 ms | 17.46 | 0.68 | 26% | ok | 2.4x (59%) |
| blas3 | trsm | f64 | 512x512x512 | 8.217 ms | 16.33 | 0.64 | 25% | ok | 2.2x (55%) |
| blas3 | trsm | f32 | 512x512x512 | 3.637 ms | 36.90 | 0.72 | 28% | ok | 2.4x (59%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 27.293 ms | 0.19 | 1.56 | 6% | ok | 1.1x (29%) |
| factor | lu | f64 | 512x512 | 20.006 ms | 4.47 | 0.21 | 7% | ok | 1.2x (31%) |
| factor | lu | f32 | 512x512 | 12.650 ms | 7.07 | 0.17 | 5% | ok | 1.1x (26%) |
| factor | cholesky | f64 | 512x512 | 20.443 ms | 2.19 | 0.21 | 3% | ok | 1.1x (28%) |
| factor | cholesky | f32 | 512x512 | 18.902 ms | 2.37 | 0.11 | 2% | ok | 1.1x (28%) |
| factor | ldlt | f64 | 512x512 | 19.584 ms | 2.28 | 0.21 | 3% | ok | 1.1x (27%) |
| factor | ldlt_bk | f64 | 512x512 | 10.465 ms | 4.28 | 0.40 | 6% | ok | 1.1x (27%) |
| factor | qr | f64 | 512x512 | 146.000 ms | 1.23 | 0.03 | 2% | ok | 1.7x (42%) |
| factor | lq | f64 | 512x512 | 43.654 ms | 4.10 | 0.10 | 6% | ok | 1.4x (35%) |
| factor | hessenberg | f64 | 512x512 | 199.914 ms | 2.24 | 0.02 | 3% | ok | 1.7x (43%) |
| factor | householder | f64 | 512x512 | 0.435 ms | 2.41 | 9.64 | 40% | ok | 3.5x (87%) |
| factor | inv | f64 | 512x512 | 132.930 ms | 2.02 | 0.03 | 3% | ok | 1.1x (28%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 16.120 ms | 5.55 | 0.26 | 8% | ok | 1.0x (26%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 35.727 ms | 0.63 | 0.03 | 1% | ok | 1.1x (28%) |
| eigen | eigen_symmetric | f64 | 256x256 | 87.095 ms | 1.73 | 0.01 | 3% | ok | 1.1x (28%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 531.982 ms | 0.28 | 0.00 | 0% | ok | 1.1x (28%) |
| eigen | eigenvalue | f64 | 256x256 | 60.844 ms | 2.76 | 0.02 | 4% | ok | 1.1x (28%) |
| eigen | schur | f64 | 256x256 | 136.746 ms | 3.07 | 0.01 | 5% | ok | 1.1x (28%) |
| eigen | svd | f64 | 256x256 | 206.931 ms | 1.78 | 0.01 | 3% | ok | 1.1x (28%) |
| eigen | expm | f64 | 256x256 | 33.422 ms | 7.53 | 0.03 | 11% | ok | 1.4x (36%) |
| eigen | sqrtm | f64 | 256x256 | 150.080 ms | 3.35 | 0.01 | 5% | ok | 1.1x (29%) |
| eigen | logm | f64 | 256x256 | 281.828 ms | 2.08 | 0.00 | 3% | ok | 1.2x (30%) |
| eigen | sylvester | f64 | 256x256 | 320.184 ms | 3.14 | 0.00 | 5% | ok | 1.1x (29%) |
| elementwise | exp | f64 | n=8388608 | 80.463 ms | 0.10 | 1.67 | 7% | ok | 1.1x (27%) |
| elementwise | log | f64 | n=8388608 | 99.389 ms | 0.08 | 1.35 | 6% | ok | 1.1x (27%) |
| elementwise | sin | f64 | n=8388608 | 133.916 ms | 0.06 | 1.00 | 4% | ok | 1.1x (27%) |
| elementwise | sqrt | f64 | n=8388608 | 65.499 ms | 0.13 | 2.05 | 8% | ok | 1.1x (27%) |
| elementwise | erf | f64 | n=8388608 | 106.362 ms | 0.08 | 1.26 | 5% | ok | 1.1x (27%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 1.205 ms | 2.17 | 22.59 | 93% | ok | 1.4x (34%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 1.993 ms | 1.31 | 13.66 | 56% | ok | 1.1x (27%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 6.280 ms | 6.67 | 14.02 | 58% | ok | 1.9x (48%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 11.956 ms | 0.27 | 0.96 | 4% | ok | 1.1x (28%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 981.671 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 9.141 ms | 0.22 | 1.82 | 7% | ok | 1.0x (24%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 34.314 ms | 0.33 | 0.02 | 0% | ok | 1.1x (27%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 60.109 ms | 0.19 | 0.01 | 0% | ok | 1.1x (28%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 24.947 ms | 0.45 | 0.03 | 1% | ok | 1.1x (27%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 94.427 ms | 0.24 | 0.01 | 0% | ok | 1.1x (27%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 113.773 ms | 0.20 | 0.01 | 0% | ok | 1.1x (27%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 39.072 ms | 0.57 | 0.02 | 1% | ok | 1.1x (27%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 77.018 ms | 0.02 | 0.00 | 0% | ok | 1.1x (28%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 7.981 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 12.884 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 113.703 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.532 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 42.206 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 5.205 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 26.654 ms | 0.42 | 0.03 | 1% | ok | 1.1x (28%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 2.312 ms | 0.33 | 1.31 | 5% | ok | 0.8x (20%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 11.391 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 11.028 ms | 1.01 | 0.07 | 2% | ok | 1.1x (27%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 2.209 ms | 0.34 | 1.37 | 6% | ok | 0.8x (20%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 5.071 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 81.807 ms | 0.27 | 0.01 | 0% | ok | 1.1x (27%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 5.727 ms | 0.13 | 0.53 | 2% | ok | 1.0x (25%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 8.092 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 95.431 ms | 0.23 | 0.01 | 0% | ok | 1.1x (27%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 5.740 ms | 0.13 | 0.53 | 2% | ok | 1.0x (25%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 11.396 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 622.014 ms | 0.50 | 0.00 | 1% | ok | 1.1x (27%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 7.886 ms | 0.43 | 1.71 | 7% | ok | 1.0x (24%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 25.642 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 170.027 ms | 1.81 | 0.01 | 3% | ok | 1.1x (28%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 7.849 ms | 0.43 | 1.72 | 7% | ok | 0.9x (24%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 11.042 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1621.560 ms | 0.38 | 0.00 | 1% | ok | 1.1x (27%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 28.104 ms | 0.12 | 0.48 | 2% | ok | 1.0x (25%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 15.580 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 1124.498 ms | 0.55 | 0.00 | 1% | ok | 1.1x (27%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 29.814 ms | 0.11 | 0.45 | 2% | ok | 0.9x (24%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 65.027 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 109.803 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 49.126 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 26.572 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 31.679 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 31.204 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 56.236 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 57.805 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 31.620 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 35.892 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 32.913 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 32.185 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 38.184 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.103 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| pc | ilu_0 | f64 | 128^2 grid | 4.690 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| pc | ilut | f64 | 128^2 grid | 27.528 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| pc | ic_0 | f64 | 128^2 grid | 2.874 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| pc | ildl | f64 | 128^2 grid | 2.780 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| pc | ssor | f64 | 128^2 grid | 0.076 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.638 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 2.124 ms | 1.23 | 13.81 | 57% | ok | 1.0x (26%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.354 ms | 1.11 | 12.46 | 51% | ok | 1.1x (27%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.740 ms | 0.96 | 10.70 | 44% | ok | 1.1x (27%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 34.865 ms | 1.10 | 8.34 | 34% | ok | 0.9x (23%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 210.886 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 214.821 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 131.814 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 11.906 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| mixed | dot | f32>f64 | n=8388608 | 3.720 ms | 4.51 | 18.04 | 74% | ok | 1.1x (27%) |
| mixed | gemm | f32>f64 | 512x512x512 | 10.599 ms | 25.33 | 0.40 | 38% | ok | 3.9x (98%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.732 ms | 22.91 | 24.35 | 100% | ok | 1.0x (26%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.798 ms | 6.00 | 23.98 | n/a | ok | 1.1x (28%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 1.396 ms | 12.02 | 24.04 | n/a | ok | 1.0x (25%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.691 ms | 24.29 | 24.29 | n/a | ok | 1.0x (25%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.394 ms | 12.03 | 12.03 | n/a | ok | 1.1x (27%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 4.438 ms | 60.48 | 0.71 | n/a | ok | 3.9x (98%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 4.255 ms | 63.09 | 0.49 | n/a | ok | 3.9x (98%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 4.194 ms | 64.00 | 0.37 | n/a | ok | 4.0x (99%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 0.958 ms | 280.29 | 1.64 | n/a | ok | 3.9x (97%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 3.327 ms | 80.68 | 0.47 | n/a | ok | 4.0x (99%) |

## arduino-ventuno-q -- blas, 1 thread, class medium

| | |
|---|---|
| CPU | 0xd4b (aarch64, 8 logical cores) |
| OS | Linux Ubuntu 24.04.5 LTS (6.8.0-1089-qcom) |
| compiler | GCC 13.3.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 16.4 GFLOP/s, f32 32.8 GFLOP/s |
| ... hardware, NEON | f64 16.4, f32 32.8 GFLOP/s |
| ... this build, scalar | f64 8.2, f32 8.2 GFLOP/s |
| bandwidth | read 16.0, update 20.5, triad 20.3 GB/s (ceiling 20.5) |
| last-level cache | 0 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 101% | 124% | 0 |
| blas2 | 10 | 69% | 115% | 0 |
| blas3 | 10 | 85% | 94% | 0 |
| factor | 12 | 53% | 74% | 0 |
| eigen | 10 | 35% | 77% | 0 |
| elementwise | 5 | 6% | 10% | 0 |
| sparse | 6 | 36% | 81% | 0 |
| direct | 23 | 2% | 13% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 15 | 8% | 42% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 57% | 61% | 0 |
| mg | 1 | 44% | 44% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 35% | 40% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 5.698 ms | 2.94 | 23.55 | 115% | ok |
| blas1 | dot | f32 | n=8388608 | 4.314 ms | 3.89 | 15.56 | 76% | ok |
| blas1 | axpy | f64 | n=8388608 | 7.893 ms | 2.13 | 25.51 | 124% | ok |
| blas1 | axpy | f32 | n=8388608 | 3.987 ms | 4.21 | 25.25 | 123% | ok |
| blas1 | scale | f64 | n=8388608 | 5.378 ms | 1.56 | 24.96 | 122% | ok |
| blas1 | two_norm | f64 | n=8388608 | 3.234 ms | 5.19 | 20.75 | 101% | ok |
| blas1 | one_norm | f64 | n=8388608 | 8.397 ms | 1.00 | 7.99 | 39% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 16.674 ms | 0.50 | 4.02 | 20% | ok |
| blas1 | sum | f64 | n=8388608 | 8.437 ms | 0.99 | 7.95 | 39% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 189.742 ms | 0.97 | 0.71 | 6% | ok |
| blas2 | gemv | f64 | n=4096 | 9.070 ms | 3.70 | 14.81 | 72% | ok |
| blas2 | gemv | f32 | n=4096 | 3.712 ms | 9.04 | 18.09 | 88% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 9.440 ms | 3.55 | 14.23 | 69% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 3.727 ms | 9.00 | 18.01 | 88% | ok |
| blas2 | symv | f64 | n=4096 | 11.745 ms | 2.86 | 5.72 | 28% | ok |
| blas2 | trmv | f64 | n=4096 | 6.241 ms | 2.69 | 10.76 | 52% | ok |
| blas2 | trmv | f32 | n=4096 | 3.269 ms | 5.13 | 10.27 | 50% | ok |
| blas2 | trsv | f64 | n=4096 | 6.411 ms | 2.62 | 10.48 | 51% | ok |
| blas2 | trsv | f32 | n=4096 | 3.243 ms | 5.17 | 10.36 | 50% | ok |
| blas2 | ger | f64 | n=4096 | 11.378 ms | 2.95 | 23.60 | 115% | ok |
| blas3 | gemm | f64 | 512x512x512 | 17.786 ms | 15.09 | 0.35 | 92% | ok |
| blas3 | gemm | f32 | 512x512x512 | 8.663 ms | 30.99 | 0.36 | 94% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 11.417 ms | 11.76 | 0.55 | 72% | ok |
| blas3 | symm | f64 | 512x512x512 | 18.109 ms | 14.82 | 0.35 | 90% | ok |
| blas3 | syrk | f64 | 512x512x512 | 9.874 ms | 13.59 | 0.42 | 83% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 19.331 ms | 13.89 | 0.33 | 85% | ok |
| blas3 | trmm | f64 | 512x512x512 | 9.161 ms | 14.65 | 0.57 | 89% | ok |
| blas3 | trsm | f64 | 512x512x512 | 9.699 ms | 13.84 | 0.54 | 84% | ok |
| blas3 | trsm | f32 | 512x512x512 | 5.023 ms | 26.72 | 0.52 | 81% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 31.041 ms | 0.17 | 1.37 | 7% | ok |
| factor | lu | f64 | 512x512 | 8.906 ms | 10.05 | 0.47 | 61% | ok |
| factor | lu | f32 | 512x512 | 5.105 ms | 17.53 | 0.41 | 53% | ok |
| factor | cholesky | f64 | 512x512 | 3.663 ms | 12.21 | 1.14 | 74% | ok |
| factor | cholesky | f32 | 512x512 | 2.331 ms | 19.19 | 0.90 | 59% | ok |
| factor | ldlt | f64 | 512x512 | 21.263 ms | 2.10 | 0.20 | 13% | ok |
| factor | ldlt_bk | f64 | 512x512 | 11.329 ms | 3.95 | 0.37 | 24% | ok |
| factor | qr | f64 | 512x512 | 19.696 ms | 9.09 | 0.21 | 55% | ok |
| factor | lq | f64 | 512x512 | 60.931 ms | 2.94 | 0.07 | 18% | ok |
| factor | hessenberg | f64 | 512x512 | 352.111 ms | 1.27 | 0.01 | 8% | ok |
| factor | householder | f64 | 512x512 | 1.529 ms | 0.69 | 2.74 | 13% | ok |
| factor | inv | f64 | 512x512 | 138.100 ms | 1.94 | 0.03 | 12% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 9.784 ms | 9.15 | 0.43 | 56% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 7.411 ms | 3.02 | 0.14 | 18% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 97.578 ms | 1.55 | 0.01 | 9% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 593.199 ms | 0.25 | 0.00 | 2% | ok |
| eigen | eigenvalue | f64 | 256x256 | 45.021 ms | 3.73 | 0.02 | 23% | ok |
| eigen | schur | f64 | 256x256 | 63.292 ms | 6.63 | 0.02 | 40% | ok |
| eigen | svd | f64 | 256x256 | 29.417 ms | 12.55 | 0.04 | 77% | ok |
| eigen | expm | f64 | 256x256 | 37.560 ms | 6.70 | 0.03 | 41% | ok |
| eigen | sqrtm | f64 | 256x256 | 72.679 ms | 6.93 | 0.01 | 42% | ok |
| eigen | logm | f64 | 256x256 | 222.799 ms | 2.64 | 0.00 | 16% | ok |
| eigen | sylvester | f64 | 256x256 | 175.240 ms | 5.74 | 0.01 | 35% | ok |
| elementwise | exp | f64 | n=8388608 | 85.693 ms | 0.10 | 1.57 | 8% | ok |
| elementwise | log | f64 | n=8388608 | 107.259 ms | 0.08 | 1.25 | 6% | ok |
| elementwise | sin | f64 | n=8388608 | 146.383 ms | 0.06 | 0.92 | 4% | ok |
| elementwise | sqrt | f64 | n=8388608 | 68.738 ms | 0.12 | 1.95 | 10% | ok |
| elementwise | erf | f64 | n=8388608 | 114.882 ms | 0.07 | 1.17 | 6% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 1.649 ms | 1.59 | 16.51 | 81% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 2.122 ms | 1.23 | 12.83 | 63% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 12.062 ms | 3.47 | 7.30 | 36% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 12.746 ms | 0.26 | 0.90 | 4% | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 1072.131 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 9.113 ms | 0.22 | 1.83 | 9% | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 37.411 ms | 0.30 | 0.02 | 2% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 64.348 ms | 0.17 | 0.01 | 1% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 26.385 ms | 0.42 | 0.03 | 3% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 101.473 ms | 0.22 | 0.01 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 119.878 ms | 0.19 | 0.01 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 42.627 ms | 0.52 | 0.02 | 3% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 74.085 ms | 0.03 | 0.00 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 8.830 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 13.948 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 126.188 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.591 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 41.983 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 5.555 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 30.005 ms | 0.37 | 0.02 | 2% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 1.863 ms | 0.41 | 1.62 | 8% | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 12.115 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 11.720 ms | 0.95 | 0.06 | 6% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 1.780 ms | 0.42 | 1.70 | 8% | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 5.701 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 85.883 ms | 0.26 | 0.01 | 2% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 5.983 ms | 0.13 | 0.51 | 2% | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 9.035 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 100.850 ms | 0.22 | 0.01 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 5.965 ms | 0.13 | 0.51 | 2% | ok |
| direct | ref_cholmod | f64 | 96^2 grid, nnz 45696 | 17.011 ms | 0.66 | 0.04 | 4% | ok |
| direct | ref_cholmod.analyze | f64 | 96^2 grid, nnz 45696 | 3.931 ms | 0.00 | 0.00 | n/a | ok |
| direct | ref_cholmod.factor | f64 | 96^2 grid, nnz 45696 | 11.374 ms | 0.98 | 0.06 | 6% | ok |
| direct | ref_cholmod.solve | f64 | 96^2 grid, nnz 45696 | 1.173 ms | 0.64 | 2.58 | 13% | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 11.848 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 680.105 ms | 0.45 | 0.00 | 3% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 7.796 ms | 0.43 | 1.73 | 8% | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 28.020 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 184.616 ms | 1.67 | 0.00 | 10% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 7.559 ms | 0.45 | 1.78 | 9% | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 12.038 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1704.874 ms | 0.36 | 0.00 | 2% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 31.743 ms | 0.11 | 0.42 | 2% | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 17.144 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 1229.119 ms | 0.50 | 0.00 | 3% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 31.285 ms | 0.11 | 0.43 | 2% | ok |
| direct3d | ref_cholmod.analyze | f64 | 20^3 grid, nnz 53600 | 7.510 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | ref_cholmod.factor | f64 | 20^3 grid, nnz 53600 | 45.208 ms | 6.83 | 0.02 | 42% | ok |
| direct3d | ref_cholmod.solve | f64 | 20^3 grid, nnz 53600 | 2.417 ms | 1.39 | 5.58 | 27% | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 71.114 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 118.078 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 53.970 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 29.288 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 34.946 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 34.641 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 63.405 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 64.035 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 35.017 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 39.354 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 36.075 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 34.915 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 41.208 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.112 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 5.119 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 30.740 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 3.137 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 3.042 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.077 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 3.100 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 2.331 ms | 1.12 | 12.58 | 61% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.508 ms | 1.04 | 11.69 | 57% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.970 ms | 0.88 | 9.87 | 48% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 32.212 ms | 1.19 | 9.02 | 44% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 233.183 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 237.107 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 141.898 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 13.380 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 8.140 ms | 2.06 | 8.24 | 40% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 48.779 ms | 5.50 | 0.09 | 34% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 2.942 ms | 5.70 | 6.06 | 35% | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.867 ms | 5.85 | 23.41 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 1.428 ms | 11.75 | 23.49 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 3.652 ms | 4.59 | 4.59 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.150 ms | 14.58 | 14.58 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 24.126 ms | 11.13 | 0.13 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 26.363 ms | 10.18 | 0.08 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 20.330 ms | 13.20 | 0.08 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 20.330 ms | 13.20 | 0.08 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 38.580 ms | 6.96 | 0.04 | n/a | ok |

Skipped in this build:

- libmkl_rt not found: `direct/ref_pardiso_spd/f64`, `direct/ref_pardiso_spd.analyze/f64`, `direct/ref_pardiso_spd.factor/f64`, `direct/ref_pardiso_spd.solve/f64`, `direct/ref_pardiso_lu/f64`, `direct/ref_pardiso_lu.analyze/f64`, `direct/ref_pardiso_lu.factor/f64`, `direct/ref_pardiso_lu.solve/f64`, `direct3d/ref_pardiso_spd.analyze/f64`, `direct3d/ref_pardiso_spd.factor/f64`, `direct3d/ref_pardiso_spd.solve/f64`, `direct3d/ref_pardiso_lu.analyze/f64`, `direct3d/ref_pardiso_lu.factor/f64`, `direct3d/ref_pardiso_lu.solve/f64`

## arduino-ventuno-q -- blas, 4 threads, class medium

| | |
|---|---|
| CPU | 0xd4b (aarch64, 8 logical cores) |
| OS | Linux Ubuntu 24.04.5 LTS (6.8.0-1089-qcom) |
| compiler | GCC 13.3.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 66.4 GFLOP/s, f32 132.1 GFLOP/s |
| ... hardware, NEON | f64 66.4, f32 132.1 GFLOP/s |
| ... this build, scalar | f64 33.1, f32 33.2 GFLOP/s |
| bandwidth | read 22.5, update 24.0, triad 22.1 GB/s (ceiling 24.0) |
| last-level cache | 0 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 100% | 114% | 0 | 28% |
| blas2 | 10 | 66% | 121% | 0 | 35% |
| blas3 | 10 | 74% | 82% | 0 | 88% |
| factor | 12 | 25% | 48% | 0 | 47% |
| eigen | 10 | 11% | 28% | 0 | 33% |
| elementwise | 5 | 6% | 8% | 0 | 27% |
| sparse | 6 | 58% | 93% | 0 | 27% |
| direct | 23 | 1% | 11% | 0 | 27% |
| ordering | 5 | n/a | n/a | 0 | 28% |
| direct3d | 15 | 3% | 24% | 0 | 27% |
| krylov | 13 | n/a | n/a | 0 | 27% |
| pc | 7 | n/a | n/a | 0 | 27% |
| smoother | 3 | 53% | 56% | 0 | 27% |
| mg | 1 | 35% | 35% | 0 | 23% |
| sparse_eig | 4 | n/a | n/a | 0 | 28% |
| mixed | 3 | 33% | 38% | 0 | 28% |
| integer | 9 | n/a | n/a | 0 | 51% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 5.590 ms | 3.00 | 24.01 | 100% | ok | 1.0x (25%) |
| blas1 | dot | f32 | n=8388608 | 2.822 ms | 5.94 | 23.78 | 99% | ok | 1.5x (38%) |
| blas1 | axpy | f64 | n=8388608 | 8.091 ms | 2.07 | 24.88 | 103% | ok | 1.0x (24%) |
| blas1 | axpy | f32 | n=8388608 | 4.070 ms | 4.12 | 24.73 | 103% | ok | 1.0x (24%) |
| blas1 | scale | f64 | n=8388608 | 4.902 ms | 1.71 | 27.38 | 114% | ok | 1.1x (27%) |
| blas1 | two_norm | f64 | n=8388608 | 2.632 ms | 6.38 | 25.50 | 106% | ok | 1.2x (31%) |
| blas1 | one_norm | f64 | n=8388608 | 7.418 ms | 1.13 | 9.05 | 38% | ok | 1.1x (28%) |
| blas1 | infinity_norm | f64 | n=8388608 | 14.605 ms | 0.57 | 4.60 | 19% | ok | 1.1x (29%) |
| blas1 | sum | f64 | n=8388608 | 7.319 ms | 1.15 | 9.17 | 38% | ok | 1.2x (29%) |
| blas1 | dot_k3 | f64 | n=8388608 | 179.600 ms | 1.03 | 0.75 | 3% | ok | 1.1x (26%) |
| blas2 | gemv | f64 | n=4096 | 5.094 ms | 6.59 | 26.36 | 110% | ok | 1.8x (45%) |
| blas2 | gemv | f32 | n=4096 | 2.625 ms | 12.78 | 25.58 | 106% | ok | 1.4x (35%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 8.455 ms | 3.97 | 15.88 | 66% | ok | 1.1x (28%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 4.575 ms | 7.33 | 14.68 | 61% | ok | 0.8x (20%) |
| blas2 | symv | f64 | n=4096 | 6.412 ms | 5.23 | 10.48 | 44% | ok | 1.8x (46%) |
| blas2 | trmv | f64 | n=4096 | 3.665 ms | 4.58 | 18.33 | 76% | ok | 1.7x (43%) |
| blas2 | trmv | f32 | n=4096 | 2.165 ms | 7.75 | 15.52 | 65% | ok | 1.5x (38%) |
| blas2 | trsv | f64 | n=4096 | 6.108 ms | 2.75 | 11.00 | 46% | ok | 1.0x (26%) |
| blas2 | trsv | f32 | n=4096 | 3.229 ms | 5.20 | 10.40 | 43% | ok | 1.0x (25%) |
| blas2 | ger | f64 | n=4096 | 9.243 ms | 3.63 | 29.05 | 121% | ok | 1.2x (31%) |
| blas3 | gemm | f64 | 512x512x512 | 5.052 ms | 53.14 | 1.25 | 80% | ok | 3.5x (88%) |
| blas3 | gemm | f32 | 512x512x512 | 2.469 ms | 108.74 | 1.27 | 82% | ok | 3.5x (88%) |
| blas3 | gemmt | f64 | 512x512x512 | 3.403 ms | 39.44 | 1.85 | 59% | ok | 3.4x (84%) |
| blas3 | symm | f64 | 512x512x512 | 5.076 ms | 52.88 | 1.24 | 80% | ok | 3.6x (89%) |
| blas3 | syrk | f64 | 512x512x512 | 3.293 ms | 40.76 | 1.27 | 61% | ok | 3.0x (75%) |
| blas3 | syr2k | f64 | 512x512x512 | 5.794 ms | 46.33 | 1.09 | 70% | ok | 3.3x (83%) |
| blas3 | trmm | f64 | 512x512x512 | 2.552 ms | 52.59 | 2.05 | 79% | ok | 3.6x (90%) |
| blas3 | trsm | f64 | 512x512x512 | 2.727 ms | 49.22 | 1.92 | 74% | ok | 3.6x (89%) |
| blas3 | trsm | f32 | 512x512x512 | 1.460 ms | 91.93 | 1.80 | 70% | ok | 3.4x (86%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 28.654 ms | 0.19 | 1.48 | 6% | ok | 1.1x (27%) |
| factor | lu | f64 | 512x512 | 3.908 ms | 22.90 | 1.07 | 35% | ok | 2.3x (57%) |
| factor | lu | f32 | 512x512 | 2.719 ms | 32.90 | 0.77 | 25% | ok | 1.9x (47%) |
| factor | cholesky | f64 | 512x512 | 1.394 ms | 32.10 | 3.01 | 48% | ok | 2.6x (66%) |
| factor | cholesky | f32 | 512x512 | 0.915 ms | 48.91 | 2.29 | 37% | ok | 2.5x (64%) |
| factor | ldlt | f64 | 512x512 | 19.128 ms | 2.34 | 0.22 | 4% | ok | 1.1x (28%) |
| factor | ldlt_bk | f64 | 512x512 | 10.435 ms | 4.29 | 0.40 | 6% | ok | 1.1x (27%) |
| factor | qr | f64 | 512x512 | 9.618 ms | 18.61 | 0.44 | 28% | ok | 2.0x (51%) |
| factor | lq | f64 | 512x512 | 37.523 ms | 4.77 | 0.11 | 7% | ok | 1.6x (41%) |
| factor | hessenberg | f64 | 512x512 | 200.421 ms | 2.23 | 0.02 | 3% | ok | 1.8x (44%) |
| factor | householder | f64 | 512x512 | 0.447 ms | 2.35 | 9.39 | 39% | ok | 3.4x (86%) |
| factor | inv | f64 | 512x512 | 117.235 ms | 2.29 | 0.04 | 3% | ok | 1.2x (29%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 6.924 ms | 12.92 | 0.61 | 19% | ok | 1.4x (35%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 5.418 ms | 4.13 | 0.19 | 6% | ok | 1.4x (34%) |
| eigen | eigen_symmetric | f64 | 256x256 | 87.566 ms | 1.72 | 0.01 | 3% | ok | 1.1x (28%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 530.437 ms | 0.28 | 0.00 | 0% | ok | 1.1x (28%) |
| eigen | eigenvalue | f64 | 256x256 | 37.538 ms | 4.47 | 0.03 | 7% | ok | 1.2x (30%) |
| eigen | schur | f64 | 256x256 | 48.256 ms | 8.69 | 0.02 | 13% | ok | 1.3x (33%) |
| eigen | svd | f64 | 256x256 | 19.711 ms | 18.73 | 0.05 | 28% | ok | 1.5x (37%) |
| eigen | expm | f64 | 256x256 | 23.482 ms | 10.72 | 0.04 | 16% | ok | 1.6x (40%) |
| eigen | sqrtm | f64 | 256x256 | 55.061 ms | 9.14 | 0.02 | 14% | ok | 1.3x (33%) |
| eigen | logm | f64 | 256x256 | 168.183 ms | 3.49 | 0.01 | 5% | ok | 1.3x (33%) |
| eigen | sylvester | f64 | 256x256 | 135.996 ms | 7.40 | 0.01 | 11% | ok | 1.3x (32%) |
| elementwise | exp | f64 | n=8388608 | 81.046 ms | 0.10 | 1.66 | 7% | ok | 1.1x (26%) |
| elementwise | log | f64 | n=8388608 | 101.164 ms | 0.08 | 1.33 | 6% | ok | 1.1x (27%) |
| elementwise | sin | f64 | n=8388608 | 134.980 ms | 0.06 | 0.99 | 4% | ok | 1.1x (27%) |
| elementwise | sqrt | f64 | n=8388608 | 66.010 ms | 0.13 | 2.03 | 8% | ok | 1.0x (26%) |
| elementwise | erf | f64 | n=8388608 | 108.126 ms | 0.08 | 1.24 | 5% | ok | 1.1x (27%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 1.222 ms | 2.14 | 22.29 | 93% | ok | 1.3x (34%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 1.956 ms | 1.34 | 13.92 | 58% | ok | 1.1x (27%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 6.214 ms | 6.74 | 14.17 | 59% | ok | 1.9x (49%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 11.966 ms | 0.27 | 0.96 | 4% | ok | 1.1x (27%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 976.202 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 9.430 ms | 0.21 | 1.77 | 7% | ok | 1.0x (24%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 34.261 ms | 0.33 | 0.02 | 0% | ok | 1.1x (27%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 58.347 ms | 0.19 | 0.01 | 0% | ok | 1.1x (28%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 24.701 ms | 0.45 | 0.03 | 1% | ok | 1.1x (27%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 93.268 ms | 0.24 | 0.01 | 0% | ok | 1.1x (27%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 110.817 ms | 0.20 | 0.01 | 0% | ok | 1.1x (27%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 38.869 ms | 0.58 | 0.02 | 1% | ok | 1.1x (27%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 66.647 ms | 0.03 | 0.00 | 0% | ok | 1.1x (28%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 7.795 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 12.534 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 113.930 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.542 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 38.643 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 5.175 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 26.591 ms | 0.42 | 0.03 | 1% | ok | 1.1x (28%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 2.311 ms | 0.33 | 1.31 | 5% | ok | 0.8x (20%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 11.347 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 10.821 ms | 1.03 | 0.07 | 2% | ok | 1.1x (27%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 2.025 ms | 0.37 | 1.49 | 6% | ok | 0.9x (22%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 5.071 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 79.534 ms | 0.28 | 0.01 | 0% | ok | 1.1x (27%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 5.882 ms | 0.13 | 0.51 | 2% | ok | 1.0x (25%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 8.045 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 93.451 ms | 0.24 | 0.01 | 0% | ok | 1.1x (27%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 5.914 ms | 0.13 | 0.51 | 2% | ok | 1.0x (25%) |
| direct | ref_cholmod | f64 | 96^2 grid, nnz 45696 | 14.684 ms | 0.76 | 0.05 | 1% | ok | 1.2x (29%) |
| direct | ref_cholmod.analyze | f64 | 96^2 grid, nnz 45696 | 3.527 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| direct | ref_cholmod.factor | f64 | 96^2 grid, nnz 45696 | 9.855 ms | 1.14 | 0.07 | 2% | ok | 1.2x (29%) |
| direct | ref_cholmod.solve | f64 | 96^2 grid, nnz 45696 | 1.116 ms | 0.68 | 2.71 | 11% | ok | 1.1x (26%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 10.762 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 624.380 ms | 0.49 | 0.00 | 1% | ok | 1.1x (27%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 8.074 ms | 0.42 | 1.67 | 7% | ok | 1.0x (24%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 25.228 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 165.535 ms | 1.86 | 0.01 | 3% | ok | 1.1x (28%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 7.980 ms | 0.42 | 1.69 | 7% | ok | 0.9x (24%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 10.842 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1560.738 ms | 0.40 | 0.00 | 1% | ok | 1.1x (27%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 29.983 ms | 0.11 | 0.45 | 2% | ok | 1.1x (26%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 15.262 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 1126.776 ms | 0.55 | 0.00 | 1% | ok | 1.1x (27%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 29.921 ms | 0.11 | 0.45 | 2% | ok | 1.0x (26%) |
| direct3d | ref_cholmod.analyze | f64 | 20^3 grid, nnz 53600 | 6.744 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| direct3d | ref_cholmod.factor | f64 | 20^3 grid, nnz 53600 | 28.533 ms | 10.82 | 0.03 | 16% | ok | 1.6x (40%) |
| direct3d | ref_cholmod.solve | f64 | 20^3 grid, nnz 53600 | 2.288 ms | 1.47 | 5.89 | 24% | ok | 1.1x (26%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 65.065 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 109.156 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 49.165 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 26.741 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 32.000 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 31.390 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 56.271 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 57.878 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 31.974 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 36.157 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 33.073 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 32.147 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 38.272 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.103 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| pc | ilu_0 | f64 | 128^2 grid | 4.724 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| pc | ilut | f64 | 128^2 grid | 27.403 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| pc | ic_0 | f64 | 128^2 grid | 2.931 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| pc | ildl | f64 | 128^2 grid | 2.821 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| pc | ssor | f64 | 128^2 grid | 0.076 ms | 0.00 | 0.00 | n/a | ok | 1.0x (25%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 2.823 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 2.165 ms | 1.21 | 13.55 | 56% | ok | 1.1x (27%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.296 ms | 1.14 | 12.77 | 53% | ok | 1.1x (27%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.710 ms | 0.97 | 10.82 | 45% | ok | 1.1x (27%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 34.804 ms | 1.10 | 8.35 | 35% | ok | 0.9x (23%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 210.042 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 213.777 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 132.233 ms | 0.00 | 0.00 | n/a | ok | 1.1x (27%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 12.037 ms | 0.00 | 0.00 | n/a | ok | 1.1x (28%) |
| mixed | dot | f32>f64 | n=8388608 | 7.274 ms | 2.31 | 9.23 | 38% | ok | 1.1x (28%) |
| mixed | gemm | f32>f64 | 512x512x512 | 12.400 ms | 21.65 | 0.34 | 33% | ok | 3.9x (98%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 2.644 ms | 6.35 | 6.74 | 28% | ok | 1.1x (28%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.808 ms | 5.97 | 23.90 | n/a | ok | 1.0x (26%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 1.377 ms | 12.19 | 24.38 | n/a | ok | 1.0x (26%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 3.286 ms | 5.11 | 5.11 | n/a | ok | 1.1x (28%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.043 ms | 16.08 | 16.08 | n/a | ok | 1.1x (28%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 11.798 ms | 22.75 | 0.27 | n/a | ok | 2.0x (51%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 6.679 ms | 40.19 | 0.31 | n/a | ok | 3.9x (99%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 5.143 ms | 52.20 | 0.31 | n/a | ok | 4.0x (99%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 5.142 ms | 52.20 | 0.31 | n/a | ok | 4.0x (99%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 9.745 ms | 27.55 | 0.16 | n/a | ok | 4.0x (99%) |

Skipped in this build:

- libmkl_rt not found: `direct/ref_pardiso_spd/f64`, `direct/ref_pardiso_spd.analyze/f64`, `direct/ref_pardiso_spd.factor/f64`, `direct/ref_pardiso_spd.solve/f64`, `direct/ref_pardiso_lu/f64`, `direct/ref_pardiso_lu.analyze/f64`, `direct/ref_pardiso_lu.factor/f64`, `direct/ref_pardiso_lu.solve/f64`, `direct3d/ref_pardiso_spd.analyze/f64`, `direct3d/ref_pardiso_spd.factor/f64`, `direct3d/ref_pardiso_spd.solve/f64`, `direct3d/ref_pardiso_lu.analyze/f64`, `direct3d/ref_pardiso_lu.factor/f64`, `direct3d/ref_pardiso_lu.solve/f64`

