## i7-12700k -- native, 8 threads, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 600.5 GFLOP/s, f32 1200.3 GFLOP/s |
| ... hardware, AVX2+FMA | f64 600.5, f32 1200.3 GFLOP/s |
| ... this build, scalar | f64 9.9, f32 9.9 GFLOP/s |
| bandwidth | read 83.4, update 77.6, triad 76.2 GB/s (ceiling 83.4) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 88% | 123% | 0 | 29% |
| blas2 | 10 | 41% | 136% | 0 | 13% |
| blas3 | 10 | 2% | 15% | 0 | 13% |
| factor | 12 | 2% | 12% | 0 | 14% |
| eigen | 10 | 1% | 4% | 0 | 13% |
| elementwise | 5 | 4% | 6% | 0 | 13% |
| sparse | 6 | 35% | 293% | 0 | 13% |
| direct | 19 | 0% | 14% | 0 | 12% |
| ordering | 5 | n/a | n/a | 0 | 12% |
| direct3d | 12 | 2% | 9% | 0 | 12% |
| krylov | 13 | n/a | n/a | 0 | 13% |
| pc | 7 | n/a | n/a | 0 | 13% |
| smoother | 3 | 29% | 34% | 0 | 12% |
| mg | 1 | 25% | 25% | 0 | 12% |
| sparse_eig | 4 | n/a | n/a | 0 | 13% |
| mixed | 3 | 17% | 38% | 0 | 13% |
| integer | 9 | n/a | n/a | 0 | 92% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 1.395 ms | 12.03 | 96.21 | 115% | ok | 4.0x (51%) |
| blas1 | dot | f32 | n=8388608 | 0.653 ms | 25.67 | 102.69 | 123% | ok | 6.5x (82%) |
| blas1 | axpy | f64 | n=8388608 | 2.732 ms | 6.14 | 73.69 | 88% | ok | 2.3x (29%) |
| blas1 | axpy | f32 | n=8388608 | 1.373 ms | 12.22 | 73.34 | 88% | ok | 3.6x (45%) |
| blas1 | scale | f64 | n=8388608 | 1.780 ms | 4.71 | 75.40 | 90% | ok | 2.0x (25%) |
| blas1 | two_norm | f64 | n=8388608 | 0.746 ms | 22.48 | 89.93 | 108% | ok | 6.7x (83%) |
| blas1 | one_norm | f64 | n=8388608 | 4.100 ms | 2.05 | 16.37 | 20% | ok | 1.0x (12%) |
| blas1 | infinity_norm | f64 | n=8388608 | 6.967 ms | 1.20 | 9.63 | 12% | ok | 1.0x (13%) |
| blas1 | sum | f64 | n=8388608 | 3.973 ms | 2.11 | 16.89 | 20% | ok | 1.0x (13%) |
| blas1 | dot_k3 | f64 | n=8388608 | 76.750 ms | 2.40 | 1.75 | 2% | ok | 1.0x (13%) |
| blas2 | gemv | f64 | n=4096 | 1.462 ms | 22.95 | 91.84 | 110% | ok | 2.5x (31%) |
| blas2 | gemv | f32 | n=4096 | 0.590 ms | 56.83 | 113.72 | 136% | ok | 4.7x (58%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 1.581 ms | 21.22 | 84.92 | 102% | ok | 3.0x (38%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 0.864 ms | 38.84 | 77.72 | 93% | ok | 2.6x (32%) |
| blas2 | symv | f64 | n=4096 | 3.520 ms | 9.53 | 19.08 | 23% | ok | 0.9x (11%) |
| blas2 | trmv | f64 | n=4096 | 2.009 ms | 8.35 | 33.44 | 40% | ok | 1.0x (13%) |
| blas2 | trmv | f32 | n=4096 | 1.446 ms | 11.60 | 23.22 | 28% | ok | 1.0x (12%) |
| blas2 | trsv | f64 | n=4096 | 1.955 ms | 8.58 | 34.35 | 41% | ok | 1.0x (13%) |
| blas2 | trsv | f32 | n=4096 | 1.412 ms | 11.88 | 23.79 | 29% | ok | 1.0x (12%) |
| blas2 | ger | f64 | n=4096 | 7.766 ms | 4.32 | 34.57 | 41% | ok | 1.0x (12%) |
| blas3 | gemm | f64 | 512x512x512 | 2.906 ms | 92.36 | 2.16 | 15% | ok | 6.9x (86%) |
| blas3 | gemm | f32 | 512x512x512 | 1.549 ms | 173.28 | 2.03 | 14% | ok | 6.9x (86%) |
| blas3 | gemmt | f64 | 512x512x512 | 12.009 ms | 11.18 | 0.52 | 2% | ok | 1.0x (13%) |
| blas3 | symm | f64 | 512x512x512 | 21.828 ms | 12.30 | 0.29 | 2% | ok | 0.9x (11%) |
| blas3 | syrk | f64 | 512x512x512 | 13.005 ms | 10.32 | 0.32 | 2% | ok | 1.1x (13%) |
| blas3 | syr2k | f64 | 512x512x512 | 20.576 ms | 13.05 | 0.31 | 2% | ok | 1.2x (15%) |
| blas3 | trmm | f64 | 512x512x512 | 10.872 ms | 12.35 | 0.48 | 2% | ok | 0.9x (11%) |
| blas3 | trsm | f64 | 512x512x512 | 10.974 ms | 12.23 | 0.48 | 2% | ok | 0.9x (11%) |
| blas3 | trsm | f32 | 512x512x512 | 5.797 ms | 23.15 | 0.45 | 2% | ok | 0.9x (11%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 13.227 ms | 0.40 | 3.21 | 4% | ok | 1.0x (12%) |
| factor | lu | f64 | 512x512 | 7.141 ms | 12.53 | 0.59 | 2% | ok | 1.6x (20%) |
| factor | lu | f32 | 512x512 | 3.760 ms | 23.80 | 0.56 | 2% | ok | 1.1x (14%) |
| factor | cholesky | f64 | 512x512 | 7.142 ms | 6.26 | 0.59 | 1% | ok | 1.0x (13%) |
| factor | cholesky | f32 | 512x512 | 6.471 ms | 6.91 | 0.32 | 1% | ok | 1.0x (13%) |
| factor | ldlt | f64 | 512x512 | 7.238 ms | 6.18 | 0.58 | 1% | ok | 1.0x (13%) |
| factor | ldlt_bk | f64 | 512x512 | 4.716 ms | 9.49 | 0.89 | 2% | ok | 1.0x (13%) |
| factor | qr | f64 | 512x512 | 125.488 ms | 1.43 | 0.03 | 0% | ok | 1.8x (23%) |
| factor | lq | f64 | 512x512 | 16.542 ms | 10.82 | 0.25 | 2% | ok | 1.6x (20%) |
| factor | hessenberg | f64 | 512x512 | 157.442 ms | 2.84 | 0.03 | 0% | ok | 1.7x (21%) |
| factor | householder | f64 | 512x512 | 0.424 ms | 2.47 | 9.88 | 12%\* | ok | 3.8x (47%) |
| factor | inv | f64 | 512x512 | 48.499 ms | 5.53 | 0.09 | 1% | ok | 1.1x (14%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 5.518 ms | 16.22 | 0.76 | 3% | ok | 1.1x (14%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 17.739 ms | 1.26 | 0.06 | 0% | ok | 1.0x (13%) |
| eigen | eigen_symmetric | f64 | 256x256 | 59.433 ms | 2.54 | 0.02 | 0% | ok | 1.0x (12%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 765.083 ms | 0.20 | 0.00 | 0% | ok | 1.0x (12%) |
| eigen | eigenvalue | f64 | 256x256 | 32.953 ms | 5.09 | 0.03 | 1% | ok | 1.0x (12%) |
| eigen | schur | f64 | 256x256 | 84.810 ms | 4.95 | 0.01 | 1% | ok | 1.0x (12%) |
| eigen | svd | f64 | 256x256 | 108.083 ms | 3.41 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | expm | f64 | 256x256 | 11.015 ms | 22.85 | 0.10 | 4% | ok | 2.4x (30%) |
| eigen | sqrtm | f64 | 256x256 | 88.685 ms | 5.68 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | logm | f64 | 256x256 | 120.159 ms | 4.89 | 0.01 | 1% | ok | 1.3x (16%) |
| eigen | sylvester | f64 | 256x256 | 182.558 ms | 5.51 | 0.01 | 1% | ok | 1.0x (13%) |
| elementwise | exp | f64 | n=8388608 | 39.303 ms | 0.21 | 3.41 | 4% | ok | 1.0x (13%) |
| elementwise | log | f64 | n=8388608 | 45.733 ms | 0.18 | 2.93 | 4% | ok | 1.0x (13%) |
| elementwise | sin | f64 | n=8388608 | 59.991 ms | 0.14 | 2.24 | 3% | ok | 1.0x (13%) |
| elementwise | sqrt | f64 | n=8388608 | 29.009 ms | 0.29 | 4.63 | 6% | ok | 1.0x (13%) |
| elementwise | erf | f64 | n=8388608 | 207.095 ms | 0.04 | 0.65 | 1% | ok | 1.0x (12%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.112 ms | 23.46 | 244.03 | 293% ! | ok | 6.7x (84%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.941 ms | 2.78 | 28.93 | 35% | ok | 1.0x (12%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 1.369 ms | 30.60 | 64.33 | 77% | ok | 3.5x (43%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 5.092 ms | 0.64 | 2.26 | 3%\* | ok | 1.0x (13%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 459.555 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.553 ms | 1.29 | 10.72 | 13%\* | ok | 0.9x (11%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 15.160 ms | 0.74 | 0.05 | 0% | ok | 1.0x (12%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 26.284 ms | 0.43 | 0.03 | 0% | ok | 1.0x (12%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 8.580 ms | 1.30 | 0.09 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 41.155 ms | 0.54 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 45.640 ms | 0.49 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 21.748 ms | 1.03 | 0.03 | 0% | ok | 0.8x (10%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 25.389 ms | 0.07 | 0.01 | 0% | ok | 1.0x (12%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.463 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.957 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 58.462 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.187 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 15.259 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.134 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.535 ms | 0.89 | 0.06 | 0% | ok | 1.0x (12%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.261 ms | 2.90 | 11.59 | 14%\* | ok | 0.9x (12%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.069 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.083 ms | 2.74 | 0.18 | 0% | ok | 1.0x (13%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.260 ms | 2.90 | 11.62 | 14%\* | ok | 1.0x (12%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.115 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 37.000 ms | 0.60 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.667 ms | 1.13 | 4.54 | 5%\* | ok | 1.0x (12%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.427 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 39.770 ms | 0.56 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.637 ms | 1.19 | 4.75 | 6%\* | ok | 1.0x (12%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 4.966 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 209.400 ms | 1.47 | 0.00 | 0% | ok | 1.0x (12%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.759 ms | 1.92 | 7.66 | 9%\* | ok | 0.8x (11%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 10.185 ms | 0.00 | 0.00 | n/a | ok | 0.9x (12%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 68.060 ms | 4.53 | 0.01 | 1% | ok | 0.9x (11%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.841 ms | 1.83 | 7.32 | 9%\* | ok | 0.8x (10%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.921 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 545.282 ms | 1.13 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.795 ms | 0.43 | 1.73 | 2%\* | ok | 1.0x (12%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.118 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 458.960 ms | 1.34 | 0.00 | 0% | ok | 1.0x (12%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.784 ms | 0.43 | 1.73 | 2%\* | ok | 1.0x (12%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 30.758 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 34.030 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 22.555 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 12.512 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 14.938 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 13.836 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 27.101 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 24.834 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 14.035 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 17.888 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 16.339 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 15.970 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 18.661 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.039 ms | 0.00 | 0.00 | n/a | ok | 1.1x (14%) |
| pc | ilu_0 | f64 | 128^2 grid | 1.542 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ilut | f64 | 128^2 grid | 11.419 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ic_0 | f64 | 128^2 grid | 1.082 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ildl | f64 | 128^2 grid | 1.009 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ssor | f64 | 128^2 grid | 0.026 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.733 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 1.031 ms | 2.54 | 28.45 | 34% | ok | 1.0x (12%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.221 ms | 2.14 | 24.03 | 29% | ok | 1.0x (13%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.568 ms | 1.67 | 18.70 | 22% | ok | 1.0x (12%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.673 ms | 2.81 | 21.26 | 25% | ok | 1.0x (12%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 29.403 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 30.574 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 33.423 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 4.984 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| mixed | dot | f32>f64 | n=8388608 | 4.871 ms | 3.44 | 13.78 | 17% | ok | 1.0x (13%) |
| mixed | gemm | f32>f64 | 512x512x512 | 5.248 ms | 51.15 | 0.80 | 9% | ok | 7.4x (93%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.557 ms | 30.14 | 32.02 | 38%\* | ok | 1.0x (13%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.318 ms | 7.24 | 28.95 | n/a | ok | 1.0x (13%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.988 ms | 16.98 | 33.96 | n/a | ok | 1.0x (13%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.720 ms | 9.75 | 9.75 | n/a | ok | 1.0x (13%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.720 ms | 9.75 | 9.75 | n/a | ok | 1.0x (13%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 2.383 ms | 112.66 | 1.32 | n/a | ok | 7.3x (92%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 2.773 ms | 96.81 | 0.76 | n/a | ok | 7.5x (94%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 1.360 ms | 197.39 | 1.16 | n/a | ok | 7.5x (94%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 1.357 ms | 197.76 | 1.16 | n/a | ok | 7.5x (94%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 3.559 ms | 75.42 | 0.44 | n/a | ok | 7.5x (94%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

