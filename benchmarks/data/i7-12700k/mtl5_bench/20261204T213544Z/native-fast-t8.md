## i7-12700k -- native-fast, 8 threads, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG [MTL5_NATIVE_ARCH=ON]`, SIMD AVX2 |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 600.1 GFLOP/s, f32 1200.0 GFLOP/s |
| ... hardware, AVX2+FMA | f64 600.1, f32 1199.9 GFLOP/s |
| ... this build, AVX2 | f64 599.9, f32 1200.0 GFLOP/s |
| bandwidth | read 81.6, update 78.6, triad 76.6 GB/s (ceiling 81.6) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 93% | 148% | 0 | 24% |
| blas2 | 10 | 48% | 146% | 0 | 13% |
| blas3 | 10 | 17% | 60% | 0 | 25% |
| factor | 12 | 2% | 11% | 0 | 14% |
| eigen | 10 | 1% | 4% | 0 | 12% |
| elementwise | 5 | 3% | 5% | 0 | 12% |
| sparse | 6 | 35% | 296% | 0 | 13% |
| direct | 19 | 0% | 13% | 0 | 13% |
| ordering | 5 | n/a | n/a | 0 | 13% |
| direct3d | 12 | 1% | 4% | 0 | 8% |
| krylov | 13 | n/a | n/a | 0 | 13% |
| pc | 7 | n/a | n/a | 0 | 13% |
| smoother | 3 | 29% | 35% | 0 | 12% |
| mg | 1 | 27% | 27% | 0 | 13% |
| sparse_eig | 4 | n/a | n/a | 0 | 13% |
| mixed | 3 | 49% | 72% | 0 | 14% |
| integer | 9 | n/a | n/a | 0 | 78% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 1.422 ms | 11.80 | 94.39 | 116% | ok | 2.7x (34%) |
| blas1 | dot | f32 | n=8388608 | 0.555 ms | 30.22 | 120.89 | 148% | ok | 3.3x (41%) |
| blas1 | axpy | f64 | n=8388608 | 2.682 ms | 6.26 | 75.07 | 92% | ok | 1.8x (23%) |
| blas1 | axpy | f32 | n=8388608 | 1.259 ms | 13.33 | 79.96 | 98% | ok | 1.9x (24%) |
| blas1 | scale | f64 | n=8388608 | 1.770 ms | 4.74 | 75.81 | 93% | ok | 2.0x (25%) |
| blas1 | two_norm | f64 | n=8388608 | 0.573 ms | 29.30 | 117.18 | 144% | ok | 4.0x (51%) |
| blas1 | one_norm | f64 | n=8388608 | 4.024 ms | 2.08 | 16.68 | 20% | ok | 1.0x (13%) |
| blas1 | infinity_norm | f64 | n=8388608 | 6.973 ms | 1.20 | 9.62 | 12% | ok | 1.0x (13%) |
| blas1 | sum | f64 | n=8388608 | 3.972 ms | 2.11 | 16.90 | 21% | ok | 1.0x (13%) |
| blas1 | dot_k3 | f64 | n=8388608 | 74.166 ms | 2.49 | 1.81 | 2% | ok | 1.0x (12%) |
| blas2 | gemv | f64 | n=4096 | 1.424 ms | 23.56 | 94.30 | 116% | ok | 2.5x (31%) |
| blas2 | gemv | f32 | n=4096 | 0.564 ms | 59.46 | 118.98 | 146% | ok | 3.1x (38%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 1.471 ms | 22.81 | 91.27 | 112% | ok | 2.5x (31%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 0.726 ms | 46.19 | 92.42 | 113% | ok | 2.5x (31%) |
| blas2 | symv | f64 | n=4096 | 2.983 ms | 11.25 | 22.52 | 28% | ok | 1.0x (13%) |
| blas2 | trmv | f64 | n=4096 | 1.833 ms | 9.15 | 36.64 | 45% | ok | 1.0x (13%) |
| blas2 | trmv | f32 | n=4096 | 0.859 ms | 19.52 | 39.08 | 48% | ok | 1.1x (13%) |
| blas2 | trsv | f64 | n=4096 | 1.803 ms | 9.31 | 37.26 | 46% | ok | 1.1x (13%) |
| blas2 | trsv | f32 | n=4096 | 0.870 ms | 19.29 | 38.61 | 47% | ok | 1.1x (13%) |
| blas2 | ger | f64 | n=4096 | 7.164 ms | 4.68 | 37.48 | 46% | ok | 1.0x (13%) |
| blas3 | gemm | f64 | 512x512x512 | 0.744 ms | 360.84 | 8.46 | 60% | ok | 5.2x (65%) |
| blas3 | gemm | f32 | 512x512x512 | 0.376 ms | 713.41 | 8.36 | 59% | ok | 5.1x (64%) |
| blas3 | gemmt | f64 | 512x512x512 | 1.257 ms | 106.79 | 5.01 | 18% | ok | 2.1x (27%) |
| blas3 | symm | f64 | 512x512x512 | 0.941 ms | 285.40 | 6.69 | 48% | ok | 4.3x (54%) |
| blas3 | syrk | f64 | 512x512x512 | 1.289 ms | 104.13 | 3.25 | 17% | ok | 2.0x (25%) |
| blas3 | syr2k | f64 | 512x512x512 | 2.796 ms | 96.01 | 2.25 | 16% | ok | 1.8x (22%) |
| blas3 | trmm | f64 | 512x512x512 | 1.527 ms | 87.91 | 3.43 | 15% | ok | 1.7x (22%) |
| blas3 | trsm | f64 | 512x512x512 | 2.219 ms | 60.49 | 2.36 | 10% | ok | 1.3x (16%) |
| blas3 | trsm | f32 | 512x512x512 | 1.054 ms | 127.30 | 2.49 | 11% | ok | 1.2x (15%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 13.930 ms | 0.38 | 3.05 | 4% | ok | 1.0x (12%) |
| factor | lu | f64 | 512x512 | 6.285 ms | 14.24 | 0.67 | 2% | ok | 1.9x (23%) |
| factor | lu | f32 | 512x512 | 3.122 ms | 28.66 | 0.67 | 2% | ok | 1.1x (14%) |
| factor | cholesky | f64 | 512x512 | 7.155 ms | 6.25 | 0.59 | 1% | ok | 1.1x (13%) |
| factor | cholesky | f32 | 512x512 | 6.572 ms | 6.81 | 0.32 | 1% | ok | 1.0x (13%) |
| factor | ldlt | f64 | 512x512 | 7.257 ms | 6.16 | 0.58 | 1% | ok | 1.0x (13%) |
| factor | ldlt_bk | f64 | 512x512 | 4.383 ms | 10.21 | 0.96 | 2% | ok | 1.0x (13%) |
| factor | qr | f64 | 512x512 | 134.580 ms | 1.33 | 0.03 | 0% | ok | 1.8x (22%) |
| factor | lq | f64 | 512x512 | 14.500 ms | 12.34 | 0.29 | 2% | ok | 1.6x (20%) |
| factor | hessenberg | f64 | 512x512 | 159.078 ms | 2.81 | 0.03 | 0% | ok | 1.7x (21%) |
| factor | householder | f64 | 512x512 | 0.458 ms | 2.29 | 9.15 | 11%\* | ok | 3.5x (44%) |
| factor | inv | f64 | 512x512 | 50.428 ms | 5.32 | 0.08 | 1% | ok | 1.1x (14%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 4.408 ms | 20.30 | 0.95 | 3% | ok | 1.1x (13%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 17.361 ms | 1.29 | 0.06 | 0% | ok | 1.0x (12%) |
| eigen | eigen_symmetric | f64 | 256x256 | 57.876 ms | 2.61 | 0.02 | 0% | ok | 1.0x (12%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 762.298 ms | 0.20 | 0.00 | 0% | ok | 1.0x (12%) |
| eigen | eigenvalue | f64 | 256x256 | 31.016 ms | 5.41 | 0.03 | 1% | ok | 1.0x (12%) |
| eigen | schur | f64 | 256x256 | 80.629 ms | 5.20 | 0.01 | 1% | ok | 1.0x (12%) |
| eigen | svd | f64 | 256x256 | 91.237 ms | 4.05 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | expm | f64 | 256x256 | 9.709 ms | 25.92 | 0.11 | 4% | ok | 1.2x (15%) |
| eigen | sqrtm | f64 | 256x256 | 85.822 ms | 5.86 | 0.01 | 1% | ok | 1.0x (12%) |
| eigen | logm | f64 | 256x256 | 114.473 ms | 5.13 | 0.01 | 1% | ok | 1.0x (13%) |
| eigen | sylvester | f64 | 256x256 | 176.969 ms | 5.69 | 0.01 | 1% | ok | 1.0x (12%) |
| elementwise | exp | f64 | n=8388608 | 42.052 ms | 0.20 | 3.19 | 4% | ok | 1.0x (12%) |
| elementwise | log | f64 | n=8388608 | 48.230 ms | 0.17 | 2.78 | 3% | ok | 1.0x (12%) |
| elementwise | sin | f64 | n=8388608 | 62.978 ms | 0.13 | 2.13 | 3% | ok | 1.0x (12%) |
| elementwise | sqrt | f64 | n=8388608 | 30.646 ms | 0.27 | 4.38 | 5% | ok | 1.0x (13%) |
| elementwise | erf | f64 | n=8388608 | 210.335 ms | 0.04 | 0.64 | 1% | ok | 1.0x (12%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.113 ms | 23.21 | 241.52 | 296% ! | ok | 7.2x (90%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.961 ms | 2.72 | 28.34 | 35% | ok | 1.0x (13%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 1.326 ms | 31.57 | 66.38 | 81% | ok | 3.1x (39%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.891 ms | 0.67 | 2.35 | 3%\* | ok | 1.0x (13%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 459.388 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.591 ms | 1.26 | 10.46 | 13%\* | ok | 1.0x (13%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 15.713 ms | 0.71 | 0.05 | 0% | ok | 1.6x (20%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 27.175 ms | 0.41 | 0.03 | 0% | ok | 1.5x (19%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 9.192 ms | 1.22 | 0.08 | 0% | ok | 1.8x (23%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 40.773 ms | 0.55 | 0.02 | 0% | ok | 1.7x (21%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 45.364 ms | 0.49 | 0.02 | 0% | ok | 1.5x (19%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 17.048 ms | 1.31 | 0.04 | 0% | ok | 1.0x (13%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 26.340 ms | 0.07 | 0.01 | 0% | ok | 1.0x (12%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.435 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.956 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 58.045 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.193 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 15.526 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.188 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.616 ms | 0.89 | 0.06 | 0% | ok | 1.0x (12%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.279 ms | 2.71 | 10.85 | 13%\* | ok | 0.9x (11%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.298 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.563 ms | 2.45 | 0.16 | 0% | ok | 1.0x (13%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.279 ms | 2.71 | 10.86 | 13%\* | ok | 1.0x (12%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.103 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 37.127 ms | 0.60 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.621 ms | 1.22 | 4.87 | 6%\* | ok | 1.0x (13%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.449 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 39.201 ms | 0.57 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 2.214 ms | 0.34 | 1.37 | 2%\* | ok | 0.3x (4%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 7.170 ms | 0.00 | 0.00 | n/a | ok | 0.7x (9%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 340.666 ms | 0.91 | 0.00 | 0% | ok | 0.6x (7%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 3.977 ms | 0.85 | 3.39 | 4%\* | ok | 0.4x (5%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 15.698 ms | 0.00 | 0.00 | n/a | ok | 0.6x (8%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 117.605 ms | 2.62 | 0.01 | 0% | ok | 0.6x (7%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 3.991 ms | 0.84 | 3.38 | 4%\* | ok | 0.4x (5%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.673 ms | 0.00 | 0.00 | n/a | ok | 0.7x (8%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1058.726 ms | 0.58 | 0.00 | 0% | ok | 0.5x (6%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 13.992 ms | 0.24 | 0.96 | 1%\* | ok | 0.5x (7%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 11.018 ms | 0.00 | 0.00 | n/a | ok | 0.7x (8%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 946.973 ms | 0.65 | 0.00 | 0% | ok | 0.7x (9%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 9.557 ms | 0.35 | 1.41 | 2%\* | ok | 0.8x (10%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 29.925 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 30.744 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 20.867 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 11.492 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 13.768 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 13.596 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 20.076 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 22.647 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 13.458 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 15.420 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 14.015 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 13.150 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 14.490 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.033 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| pc | ilu_0 | f64 | 128^2 grid | 1.579 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ilut | f64 | 128^2 grid | 12.167 ms | 0.00 | 0.00 | n/a | ok | 1.0x (12%) |
| pc | ic_0 | f64 | 128^2 grid | 1.086 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ildl | f64 | 128^2 grid | 1.015 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ssor | f64 | 128^2 grid | 0.028 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 0.712 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 1.021 ms | 2.56 | 28.72 | 35% | ok | 1.0x (12%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.232 ms | 2.12 | 23.81 | 29% | ok | 1.0x (12%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.455 ms | 1.80 | 20.16 | 25% | ok | 1.0x (12%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.390 ms | 2.87 | 21.71 | 27% | ok | 1.0x (13%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 28.022 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 29.311 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 32.512 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 4.522 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| mixed | dot | f32>f64 | n=8388608 | 1.897 ms | 8.84 | 35.37 | 43% | ok | 1.1x (13%) |
| mixed | gemm | f32>f64 | 512x512x512 | 0.911 ms | 294.69 | 4.60 | 49% | ok | 6.6x (83%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.301 ms | 55.68 | 59.16 | 72%\* | ok | 1.1x (14%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.902 ms | 8.82 | 35.28 | n/a | ok | 1.0x (13%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.753 ms | 22.28 | 44.57 | n/a | ok | 1.0x (13%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.263 ms | 63.89 | 63.89 | n/a | ok | 1.1x (14%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.253 ms | 66.25 | 66.25 | n/a | ok | 1.1x (14%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 0.639 ms | 419.77 | 4.92 | n/a | ok | 6.2x (78%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 0.827 ms | 324.60 | 2.54 | n/a | ok | 6.8x (85%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 0.809 ms | 331.92 | 1.94 | n/a | ok | 7.0x (88%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 0.335 ms | 801.28 | 4.70 | n/a | ok | 6.4x (80%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 0.308 ms | 872.96 | 5.11 | n/a | ok | 6.2x (78%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

