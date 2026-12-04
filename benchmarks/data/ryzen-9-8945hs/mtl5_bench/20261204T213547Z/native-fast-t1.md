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

