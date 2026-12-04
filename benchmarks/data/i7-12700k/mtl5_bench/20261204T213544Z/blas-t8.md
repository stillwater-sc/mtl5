## i7-12700k -- blas, 8 threads, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 600.2 GFLOP/s, f32 1201.1 GFLOP/s |
| ... hardware, AVX2+FMA | f64 600.2, f32 1201.1 GFLOP/s |
| ... this build, scalar | f64 9.9, f32 10.0 GFLOP/s |
| bandwidth | read 81.8, update 77.1, triad 74.8 GB/s (ceiling 81.8) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| blas1 | 10 | 90% | 126% | 0 | 29% |
| blas2 | 10 | 114% | 197% | 0 | 32% |
| blas3 | 10 | 66% | 83% | 0 | 78% |
| factor | 12 | 9% | 26% | 0 | 22% |
| eigen | 10 | 3% | 10% | 0 | 13% |
| elementwise | 5 | 4% | 6% | 0 | 13% |
| sparse | 6 | 37% | 296% | 0 | 14% |
| direct | 31 | 1% | 15% | 0 | 13% |
| ordering | 5 | n/a | n/a | 0 | 13% |
| direct3d | 21 | 10% | 32% | 0 | 19% |
| krylov | 13 | n/a | n/a | 0 | 13% |
| pc | 7 | n/a | n/a | 0 | 13% |
| smoother | 3 | 30% | 36% | 0 | 13% |
| mg | 1 | 26% | 26% | 0 | 12% |
| sparse_eig | 4 | n/a | n/a | 0 | 13% |
| mixed | 3 | 17% | 40% | 0 | 13% |
| integer | 9 | n/a | n/a | 0 | 89% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| blas1 | dot | f64 | n=8388608 | 1.400 ms | 11.98 | 95.84 | 117% | ok | 4.1x (51%) |
| blas1 | dot | f32 | n=8388608 | 0.649 ms | 25.85 | 103.41 | 126% | ok | 6.6x (83%) |
| blas1 | axpy | f64 | n=8388608 | 2.745 ms | 6.11 | 73.33 | 90% | ok | 2.3x (29%) |
| blas1 | axpy | f32 | n=8388608 | 1.364 ms | 12.30 | 73.80 | 90% | ok | 3.6x (45%) |
| blas1 | scale | f64 | n=8388608 | 1.775 ms | 4.72 | 75.60 | 92% | ok | 2.0x (25%) |
| blas1 | two_norm | f64 | n=8388608 | 0.745 ms | 22.53 | 90.11 | 110% | ok | 6.9x (86%) |
| blas1 | one_norm | f64 | n=8388608 | 3.976 ms | 2.11 | 16.88 | 21% | ok | 1.0x (13%) |
| blas1 | infinity_norm | f64 | n=8388608 | 6.970 ms | 1.20 | 9.63 | 12% | ok | 1.0x (13%) |
| blas1 | sum | f64 | n=8388608 | 3.942 ms | 2.13 | 17.02 | 21% | ok | 1.0x (13%) |
| blas1 | dot_k3 | f64 | n=8388608 | 76.239 ms | 2.42 | 1.76 | 2% | ok | 1.0x (13%) |
| blas2 | gemv | f64 | n=4096 | 1.440 ms | 23.31 | 93.28 | 114% | ok | 2.5x (31%) |
| blas2 | gemv | f32 | n=4096 | 0.541 ms | 62.08 | 124.21 | 152% ! | ok | 3.2x (40%) |
| blas2 | gemv_colmajor | f64 | n=4096 | 1.447 ms | 23.18 | 92.77 | 113% | ok | 2.6x (32%) |
| blas2 | gemv_colmajor | f32 | n=4096 | 0.738 ms | 45.49 | 91.02 | 111% | ok | 2.2x (28%) |
| blas2 | symv | f64 | n=4096 | 0.638 ms | 52.62 | 105.34 | 129% | ok | 3.0x (38%) |
| blas2 | trmv | f64 | n=4096 | 0.612 ms | 27.39 | 109.68 | 134% | ok | 3.1x (38%) |
| blas2 | trmv | f32 | n=4096 | 0.208 ms | 80.68 | 161.52 | 197% ! | ok | 4.6x (57%) |
| blas2 | trsv | f64 | n=4096 | 1.778 ms | 9.43 | 37.77 | 46% | ok | 1.0x (13%) |
| blas2 | trsv | f32 | n=4096 | 0.860 ms | 19.52 | 39.08 | 48% | ok | 1.0x (13%) |
| blas2 | ger | f64 | n=4096 | 3.664 ms | 9.16 | 73.28 | 90% | ok | 1.9x (23%) |
| blas3 | gemm | f64 | 512x512x512 | 0.549 ms | 489.05 | 11.46 | 81% | ok | 6.8x (85%) |
| blas3 | gemm | f32 | 512x512x512 | 0.268 ms | 1000.80 | 11.73 | 83% | ok | 6.8x (86%) |
| blas3 | gemmt | f64 | 512x512x512 | 0.730 ms | 183.91 | 8.62 | 31% | ok | 3.5x (44%) |
| blas3 | symm | f64 | 512x512x512 | 0.548 ms | 490.26 | 11.49 | 82% | ok | 6.8x (85%) |
| blas3 | syrk | f64 | 512x512x512 | 0.778 ms | 172.61 | 5.39 | 29% | ok | 3.3x (41%) |
| blas3 | syr2k | f64 | 512x512x512 | 1.140 ms | 235.47 | 5.52 | 39% | ok | 4.2x (52%) |
| blas3 | trmm | f64 | 512x512x512 | 0.340 ms | 394.57 | 15.41 | 66% | ok | 6.2x (78%) |
| blas3 | trsm | f64 | 512x512x512 | 0.340 ms | 395.07 | 15.43 | 66% | ok | 6.3x (79%) |
| blas3 | trsm | f32 | 512x512x512 | 0.162 ms | 829.86 | 16.21 | 69% | ok | 6.0x (75%) |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 13.124 ms | 0.40 | 3.24 | 4% | ok | 1.0x (13%) |
| factor | lu | f64 | 512x512 | 1.181 ms | 75.75 | 3.55 | 13% | ok | 2.0x (25%) |
| factor | lu | f32 | 512x512 | 0.687 ms | 130.19 | 3.05 | 11% | ok | 1.8x (22%) |
| factor | cholesky | f64 | 512x512 | 0.291 ms | 153.79 | 14.42 | 26% | ok | 3.4x (42%) |
| factor | cholesky | f32 | 512x512 | 0.211 ms | 212.49 | 9.96 | 18% | ok | 2.3x (29%) |
| factor | ldlt | f64 | 512x512 | 7.241 ms | 6.18 | 0.58 | 1% | ok | 1.1x (13%) |
| factor | ldlt_bk | f64 | 512x512 | 4.556 ms | 9.82 | 0.92 | 2% | ok | 1.1x (13%) |
| factor | qr | f64 | 512x512 | 3.308 ms | 54.10 | 1.27 | 9% | ok | 1.5x (19%) |
| factor | lq | f64 | 512x512 | 16.602 ms | 10.78 | 0.25 | 2% | ok | 1.6x (20%) |
| factor | hessenberg | f64 | 512x512 | 152.972 ms | 2.92 | 0.03 | 0% | ok | 1.9x (23%) |
| factor | householder | f64 | 512x512 | 0.409 ms | 2.57 | 10.25 | 13%\* | ok | 4.4x (55%) |
| factor | inv | f64 | 512x512 | 45.313 ms | 5.92 | 0.09 | 1% | ok | 1.0x (13%) |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 2.173 ms | 41.17 | 1.93 | 7% | ok | 1.5x (19%) |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 1.680 ms | 13.31 | 0.62 | 2% | ok | 1.1x (13%) |
| eigen | eigen_symmetric | f64 | 256x256 | 57.836 ms | 2.61 | 0.02 | 0% | ok | 1.0x (13%) |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 745.554 ms | 0.20 | 0.00 | 0% | ok | 1.0x (13%) |
| eigen | eigenvalue | f64 | 256x256 | 17.723 ms | 9.47 | 0.06 | 2% | ok | 0.9x (12%) |
| eigen | schur | f64 | 256x256 | 22.026 ms | 19.04 | 0.05 | 3% | ok | 1.0x (12%) |
| eigen | svd | f64 | 256x256 | 6.240 ms | 59.15 | 0.17 | 10% | ok | 1.1x (14%) |
| eigen | expm | f64 | 256x256 | 8.620 ms | 29.20 | 0.12 | 5% | ok | 1.3x (16%) |
| eigen | sqrtm | f64 | 256x256 | 24.007 ms | 20.97 | 0.04 | 3% | ok | 1.0x (12%) |
| eigen | logm | f64 | 256x256 | 52.507 ms | 11.18 | 0.02 | 2% | ok | 1.0x (13%) |
| eigen | sylvester | f64 | 256x256 | 55.806 ms | 18.04 | 0.03 | 3% | ok | 1.0x (12%) |
| elementwise | exp | f64 | n=8388608 | 39.720 ms | 0.21 | 3.38 | 4% | ok | 1.0x (13%) |
| elementwise | log | f64 | n=8388608 | 45.688 ms | 0.18 | 2.94 | 4% | ok | 1.1x (13%) |
| elementwise | sin | f64 | n=8388608 | 60.004 ms | 0.14 | 2.24 | 3% | ok | 1.0x (13%) |
| elementwise | sqrt | f64 | n=8388608 | 29.005 ms | 0.29 | 4.63 | 6% | ok | 1.0x (13%) |
| elementwise | erf | f64 | n=8388608 | 203.390 ms | 0.04 | 0.66 | 1% | ok | 1.0x (13%) |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.112 ms | 23.27 | 242.14 | 296% ! | ok | 6.8x (85%) |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.908 ms | 2.88 | 30.00 | 37% | ok | 1.1x (14%) |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 1.328 ms | 31.53 | 66.28 | 81% | ok | 3.6x (45%) |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.765 ms | 0.68 | 2.41 | 3%\* | ok | 1.1x (13%) |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 446.697 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.542 ms | 1.30 | 10.80 | 13%\* | ok | 1.0x (12%) |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 14.466 ms | 0.77 | 0.05 | 0% | ok | 1.0x (13%) |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.673 ms | 0.45 | 0.03 | 0% | ok | 1.0x (13%) |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 8.495 ms | 1.32 | 0.09 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 40.581 ms | 0.55 | 0.02 | 0% | ok | 1.0x (13%) |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 44.722 ms | 0.50 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 20.958 ms | 1.07 | 0.03 | 0% | ok | 0.8x (10%) |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 24.452 ms | 0.08 | 0.01 | 0% | ok | 1.0x (13%) |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 3.288 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.868 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 57.210 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.174 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 14.985 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.054 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.573 ms | 0.89 | 0.06 | 0% | ok | 1.0x (13%) |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.253 ms | 2.99 | 11.96 | 15%\* | ok | 1.0x (12%) |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 3.990 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.029 ms | 2.78 | 0.18 | 0% | ok | 1.0x (13%) |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.258 ms | 2.93 | 11.71 | 14%\* | ok | 1.0x (12%) |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.069 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 36.890 ms | 0.61 | 0.02 | 0% | ok | 1.0x (12%) |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.655 ms | 1.15 | 4.62 | 6%\* | ok | 1.0x (12%) |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.397 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 38.922 ms | 0.57 | 0.02 | 0% | ok | 1.0x (13%) |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.603 ms | 1.25 | 5.02 | 6%\* | ok | 1.1x (14%) |
| direct | ref_cholmod | f64 | 96^2 grid, nnz 45696 | 6.025 ms | 1.86 | 0.12 | 0% | ok | 1.0x (12%) |
| direct | ref_cholmod.analyze | f64 | 96^2 grid, nnz 45696 | 1.852 ms | 0.00 | 0.00 | n/a | ok | 1.6x (20%) |
| direct | ref_cholmod.factor | f64 | 96^2 grid, nnz 45696 | 3.680 ms | 3.04 | 0.20 | 1% | ok | 1.8x (22%) |
| direct | ref_cholmod.solve | f64 | 96^2 grid, nnz 45696 | 0.331 ms | 2.28 | 9.14 | 11%\* | ok | 1.9x (23%) |
| direct | ref_pardiso_spd | f64 | 96^2 grid, nnz 45696 | 3.226 ms | 3.47 | 0.23 | 1% | ok | 2.6x (32%) |
| direct | ref_pardiso_spd.analyze | f64 | 96^2 grid, nnz 45696 | 1.999 ms | 0.00 | 0.00 | n/a | ok | 1.6x (21%) |
| direct | ref_pardiso_spd.factor | f64 | 96^2 grid, nnz 45696 | 0.622 ms | 17.97 | 1.17 | 3% | ok | 6.5x (81%) |
| direct | ref_pardiso_spd.solve | f64 | 96^2 grid, nnz 45696 | 0.499 ms | 1.51 | 6.06 | 7%\* | ok | 1.7x (21%) |
| direct | ref_pardiso_lu | f64 | 96^2 grid, nnz 45696 | 5.556 ms | 4.03 | 0.13 | 1% | ok | 2.6x (33%) |
| direct | ref_pardiso_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.517 ms | 0.00 | 0.00 | n/a | ok | 1.8x (22%) |
| direct | ref_pardiso_lu.factor | f64 | 96^2 grid, nnz 45696 | 1.096 ms | 20.41 | 0.67 | 3% | ok | 6.2x (78%) |
| direct | ref_pardiso_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.646 ms | 1.17 | 4.68 | 6%\* | ok | 1.9x (24%) |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 4.864 ms | 0.00 | 0.00 | n/a | ok | 1.5x (19%) |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 194.056 ms | 1.59 | 0.00 | 0% | ok | 1.8x (23%) |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.614 ms | 2.09 | 8.35 | 10%\* | ok | 2.2x (28%) |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 9.505 ms | 0.00 | 0.00 | n/a | ok | 1.7x (21%) |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 58.031 ms | 5.32 | 0.01 | 1% | ok | 1.9x (23%) |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.659 ms | 2.03 | 8.13 | 10%\* | ok | 2.3x (29%) |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.771 ms | 0.00 | 0.00 | n/a | ok | 1.6x (20%) |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 545.883 ms | 1.13 | 0.00 | 0% | ok | 2.0x (25%) |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.810 ms | 0.43 | 1.73 | 2%\* | ok | 1.7x (21%) |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.124 ms | 0.00 | 0.00 | n/a | ok | 1.5x (19%) |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 450.546 ms | 1.37 | 0.00 | 0% | ok | 1.0x (13%) |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.783 ms | 0.43 | 1.73 | 2%\* | ok | 1.0x (13%) |
| direct3d | ref_cholmod.analyze | f64 | 20^3 grid, nnz 53600 | 3.858 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| direct3d | ref_cholmod.factor | f64 | 20^3 grid, nnz 53600 | 8.523 ms | 36.21 | 0.10 | 6% | ok | 1.4x (17%) |
| direct3d | ref_cholmod.solve | f64 | 20^3 grid, nnz 53600 | 0.516 ms | 6.53 | 26.12 | 32%\* | ok | 1.0x (12%) |
| direct3d | ref_pardiso_spd.analyze | f64 | 20^3 grid, nnz 53600 | 7.081 ms | 0.00 | 0.00 | n/a | ok | 1.1x (14%) |
| direct3d | ref_pardiso_spd.factor | f64 | 20^3 grid, nnz 53600 | 2.288 ms | 134.90 | 0.37 | 22% | ok | 4.3x (54%) |
| direct3d | ref_pardiso_spd.solve | f64 | 20^3 grid, nnz 53600 | 0.956 ms | 3.52 | 14.10 | 17%\* | ok | 0.9x (11%) |
| direct3d | ref_pardiso_lu.analyze | f64 | 20^3 grid, nnz 53600 | 8.223 ms | 0.00 | 0.00 | n/a | ok | 1.1x (14%) |
| direct3d | ref_pardiso_lu.factor | f64 | 20^3 grid, nnz 53600 | 5.596 ms | 110.28 | 0.15 | 18% | ok | 3.5x (44%) |
| direct3d | ref_pardiso_lu.solve | f64 | 20^3 grid, nnz 53600 | 1.178 ms | 2.86 | 11.44 | 14%\* | ok | 0.9x (12%) |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 30.719 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 34.401 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 22.521 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 12.394 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 14.935 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 13.831 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 27.192 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 25.232 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 13.976 ms | 0.00 | 0.00 | n/a | ok | 1.3x (17%) |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 17.768 ms | 0.00 | 0.00 | n/a | ok | 1.4x (18%) |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 16.347 ms | 0.00 | 0.00 | n/a | ok | 1.4x (18%) |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 15.943 ms | 0.00 | 0.00 | n/a | ok | 1.4x (18%) |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 18.810 ms | 0.00 | 0.00 | n/a | ok | 1.5x (19%) |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.039 ms | 0.00 | 0.00 | n/a | ok | 1.6x (19%) |
| pc | ilu_0 | f64 | 128^2 grid | 1.533 ms | 0.00 | 0.00 | n/a | ok | 1.6x (20%) |
| pc | ilut | f64 | 128^2 grid | 11.289 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ic_0 | f64 | 128^2 grid | 1.085 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ildl | f64 | 128^2 grid | 0.992 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| pc | ssor | f64 | 128^2 grid | 0.026 ms | 0.00 | 0.00 | n/a | ok | 1.1x (13%) |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.113 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.992 ms | 2.64 | 29.57 | 36% | ok | 1.0x (13%) |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 1.209 ms | 2.16 | 24.25 | 30% | ok | 1.0x (13%) |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 1.545 ms | 1.69 | 18.98 | 23% | ok | 1.0x (13%) |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 13.591 ms | 2.83 | 21.39 | 26% | ok | 1.0x (12%) |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 29.726 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 31.306 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 32.744 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 4.904 ms | 0.00 | 0.00 | n/a | ok | 1.0x (13%) |
| mixed | dot | f32>f64 | n=8388608 | 4.817 ms | 3.48 | 13.93 | 17% | ok | 1.0x (13%) |
| mixed | gemm | f32>f64 | 512x512x512 | 5.127 ms | 52.36 | 0.82 | 9% | ok | 7.7x (96%) |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.546 ms | 30.71 | 32.62 | 40%\* | ok | 1.0x (13%) |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 2.313 ms | 7.25 | 29.01 | n/a | ok | 1.0x (13%) |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 0.995 ms | 16.86 | 33.72 | n/a | ok | 1.0x (13%) |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.689 ms | 9.93 | 9.93 | n/a | ok | 1.0x (13%) |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.694 ms | 9.90 | 9.90 | n/a | ok | 1.0x (13%) |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 2.466 ms | 108.85 | 1.28 | n/a | ok | 7.1x (89%) |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 2.746 ms | 97.74 | 0.76 | n/a | ok | 7.6x (95%) |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 1.354 ms | 198.23 | 1.16 | n/a | ok | 7.6x (95%) |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 1.354 ms | 198.21 | 1.16 | n/a | ok | 7.6x (95%) |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 3.543 ms | 75.77 | 0.44 | n/a | ok | 7.6x (95%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

