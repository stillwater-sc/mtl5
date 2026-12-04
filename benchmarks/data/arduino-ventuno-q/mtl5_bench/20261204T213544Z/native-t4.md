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

