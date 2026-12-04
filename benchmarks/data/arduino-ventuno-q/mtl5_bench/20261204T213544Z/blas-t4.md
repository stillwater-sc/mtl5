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

