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

