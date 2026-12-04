## mac-mini-m2 -- blas, 1 thread, class medium

| | |
|---|---|
| CPU | Apple M2 (aarch64, 8 logical cores) |
| OS | macOS 26.4.1 |
| compiler | Apple Clang 21.0.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 55.3 GFLOP/s, f32 110.0 GFLOP/s |
| ... hardware, NEON | f64 55.3, f32 110.0 GFLOP/s |
| ... this build, scalar | f64 27.6, f32 27.6 GFLOP/s |
| bandwidth | read 36.9, update 76.9, triad 73.3 GB/s (ceiling 76.9) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 36% | 118% | 0 |
| blas2 | 10 | 48% | 107% | 0 |
| blas3 | 10 | 586% | 1247% | 0 |
| factor | 12 | 40% | 397% | 0 |
| eigen | 10 | 32% | 96% | 0 |
| elementwise | 5 | 5% | 57% | 0 |
| sparse | 6 | 22% | 58% | 0 |
| direct | 19 | 2% | 11% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 12 | 3% | 10% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 19% | 43% | 0 |
| mg | 1 | 20% | 20% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 36% | 60% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 2.426 ms | 6.91 | 55.31 | 72% | ok |
| blas1 | dot | f32 | n=8388608 | 2.399 ms | 6.99 | 27.98 | 36% | ok |
| blas1 | axpy | f64 | n=8388608 | 2.621 ms | 6.40 | 76.82 | 100% | ok |
| blas1 | axpy | f32 | n=8388608 | 1.227 ms | 13.67 | 82.05 | 107% | ok |
| blas1 | scale | f64 | n=8388608 | 1.474 ms | 5.69 | 91.06 | 118% | ok |
| blas1 | two_norm | f64 | n=8388608 | 2.400 ms | 6.99 | 27.97 | 36% | ok |
| blas1 | one_norm | f64 | n=8388608 | 7.191 ms | 1.17 | 9.33 | 12% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 20.369 ms | 0.41 | 3.29 | 4% | ok |
| blas1 | sum | f64 | n=8388608 | 7.191 ms | 1.17 | 9.33 | 12% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 43.617 ms | 4.23 | 3.08 | 8% | ok |
| blas2 | gemv | f64 | n=4096 | 2.235 ms | 15.02 | 60.09 | 78% | ok |
| blas2 | gemv | f32 | n=4096 | 1.172 ms | 28.63 | 57.28 | 74% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 5.847 ms | 5.74 | 22.96 | 30% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 2.778 ms | 12.08 | 24.17 | 31% | ok |
| blas2 | symv | f64 | n=4096 | 4.721 ms | 7.11 | 14.23 | 18% | ok |
| blas2 | trmv | f64 | n=4096 | 1.807 ms | 9.29 | 37.18 | 48% | ok |
| blas2 | trmv | f32 | n=4096 | 0.975 ms | 17.21 | 34.45 | 45% | ok |
| blas2 | trsv | f64 | n=4096 | 1.679 ms | 9.99 | 40.00 | 52% | ok |
| blas2 | trsv | f32 | n=4096 | 1.001 ms | 16.77 | 33.57 | 44% | ok |
| blas2 | ger | f64 | n=4096 | 3.269 ms | 10.26 | 82.14 | 107% | ok |
| blas3 | gemm | f64 | 512x512x512 | 0.756 ms | 355.01 | 8.32 | 642% | ok |
| blas3 | gemm | f32 | 512x512x512 | 0.196 ms | 1371.61 | 16.07 | 1247% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 0.675 ms | 198.88 | 9.32 | 360% | ok |
| blas3 | symm | f64 | 512x512x512 | 0.786 ms | 341.67 | 8.01 | 618% | ok |
| blas3 | syrk | f64 | 512x512x512 | 0.824 ms | 162.80 | 5.09 | 294% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 1.298 ms | 206.83 | 4.85 | 374% | ok |
| blas3 | trmm | f64 | 512x512x512 | 0.414 ms | 324.26 | 12.67 | 586% | ok |
| blas3 | trsm | f64 | 512x512x512 | 0.729 ms | 184.21 | 7.20 | 333% | ok |
| blas3 | trsm | f32 | 512x512x512 | 0.205 ms | 653.66 | 12.77 | 594% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 4.413 ms | 1.20 | 9.62 | 13% | ok |
| factor | lu | f64 | 512x512 | 1.117 ms | 80.12 | 3.76 | 145% | ok |
| factor | lu | f32 | 512x512 | 0.691 ms | 129.53 | 3.04 | 118% | ok |
| factor | cholesky | f64 | 512x512 | 0.262 ms | 170.98 | 16.03 | 309% | ok |
| factor | cholesky | f32 | 512x512 | 0.103 ms | 436.30 | 20.45 | 397% | ok |
| factor | ldlt | f64 | 512x512 | 11.778 ms | 3.80 | 0.36 | 7% | ok |
| factor | ldlt_bk | f64 | 512x512 | 4.513 ms | 9.91 | 0.93 | 18% | ok |
| factor | qr | f64 | 512x512 | 2.785 ms | 64.26 | 1.51 | 116% | ok |
| factor | lq | f64 | 512x512 | 44.067 ms | 4.06 | 0.10 | 7% | ok |
| factor | hessenberg | f64 | 512x512 | 298.009 ms | 1.50 | 0.01 | 3% | ok |
| factor | householder | f64 | 512x512 | 1.412 ms | 0.74 | 2.97 | 4%\* | ok |
| factor | inv | f64 | 512x512 | 79.082 ms | 3.39 | 0.05 | 6% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 3.997 ms | 22.38 | 1.05 | 40% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 2.838 ms | 7.88 | 0.37 | 14% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 97.985 ms | 1.54 | 0.01 | 3% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 505.801 ms | 0.30 | 0.00 | 1% | ok |
| eigen | eigenvalue | f64 | 256x256 | 17.413 ms | 9.64 | 0.06 | 17% | ok |
| eigen | schur | f64 | 256x256 | 22.091 ms | 18.99 | 0.05 | 34% | ok |
| eigen | svd | f64 | 256x256 | 6.954 ms | 53.08 | 0.15 | 96% | ok |
| eigen | expm | f64 | 256x256 | 12.705 ms | 19.81 | 0.08 | 36% | ok |
| eigen | sqrtm | f64 | 256x256 | 23.455 ms | 21.46 | 0.04 | 39% | ok |
| eigen | logm | f64 | 256x256 | 73.156 ms | 8.03 | 0.01 | 15% | ok |
| eigen | sylvester | f64 | 256x256 | 56.581 ms | 17.79 | 0.03 | 32% | ok |
| elementwise | exp | f64 | n=8388608 | 47.083 ms | 0.18 | 2.85 | 4% | ok |
| elementwise | log | f64 | n=8388608 | 35.707 ms | 0.23 | 3.76 | 5% | ok |
| elementwise | sin | f64 | n=8388608 | 31.636 ms | 0.27 | 4.24 | 6% | ok |
| elementwise | sqrt | f64 | n=8388608 | 3.040 ms | 2.76 | 44.15 | 57% | ok |
| elementwise | erf | f64 | n=8388608 | 86.633 ms | 0.10 | 1.55 | 2% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.615 ms | 4.25 | 44.26 | 58% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 0.989 ms | 2.65 | 27.54 | 36% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 5.294 ms | 7.91 | 16.63 | 22% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 4.749 ms | 0.69 | 2.42 | 3%\* | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 525.634 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.230 ms | 1.63 | 13.53 | 18%\* | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 15.400 ms | 0.73 | 0.05 | 1% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 24.799 ms | 0.45 | 0.03 | 1% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 9.133 ms | 1.22 | 0.08 | 2% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 33.364 ms | 0.67 | 0.02 | 1% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 35.338 ms | 0.63 | 0.02 | 1% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 16.868 ms | 1.33 | 0.04 | 2% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 40.764 ms | 0.05 | 0.00 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 2.991 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 4.562 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 50.621 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.316 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 17.378 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 2.389 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 12.584 ms | 0.89 | 0.06 | 2% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.355 ms | 2.13 | 8.53 | 11%\* | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 4.547 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 4.140 ms | 2.70 | 0.18 | 5% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.362 ms | 2.09 | 8.36 | 11%\* | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 2.125 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.422 ms | 0.74 | 0.02 | 1% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.762 ms | 0.99 | 3.97 | 5%\* | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 3.425 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 30.484 ms | 0.73 | 0.02 | 1% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 0.763 ms | 0.99 | 3.96 | 5%\* | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 6.206 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 216.286 ms | 1.43 | 0.00 | 3% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 1.789 ms | 1.88 | 7.53 | 10%\* | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 11.239 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 66.885 ms | 4.61 | 0.01 | 8% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 1.835 ms | 1.84 | 7.34 | 10%\* | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 4.666 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 491.726 ms | 1.26 | 0.00 | 2% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.951 ms | 0.42 | 1.70 | 2%\* | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 6.837 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 333.719 ms | 1.85 | 0.00 | 3% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 7.946 ms | 0.42 | 1.70 | 2%\* | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 38.170 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 29.916 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 31.941 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 16.395 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 19.494 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 18.898 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 29.144 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 32.363 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 18.646 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 21.669 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 19.524 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 18.356 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 20.467 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.046 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 1.640 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 11.690 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 1.380 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 1.400 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.030 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.011 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 0.890 ms | 2.94 | 32.94 | 43% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.020 ms | 1.30 | 14.52 | 19% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.316 ms | 1.13 | 12.66 | 16% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 18.924 ms | 2.03 | 15.36 | 20% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 56.073 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 59.142 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 51.205 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 6.078 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 2.401 ms | 6.99 | 27.95 | 36% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 18.788 ms | 14.29 | 0.22 | 26% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 0.509 ms | 32.96 | 35.02 | 60% | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 1.020 ms | 16.44 | 65.77 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 2.571 ms | 6.53 | 13.05 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 0.988 ms | 16.98 | 16.98 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 0.986 ms | 17.01 | 17.01 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 9.490 ms | 28.29 | 0.33 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 13.257 ms | 20.25 | 0.16 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 13.808 ms | 19.44 | 0.11 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 13.812 ms | 19.44 | 0.11 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 13.397 ms | 20.04 | 0.12 | n/a | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

Skipped in this build:

- CHOLMOD not found when this build was configured: `direct/ref_cholmod/f64`, `direct/ref_cholmod.analyze/f64`, `direct/ref_cholmod.factor/f64`, `direct/ref_cholmod.solve/f64`, `direct3d/ref_cholmod.analyze/f64`, `direct3d/ref_cholmod.factor/f64`, `direct3d/ref_cholmod.solve/f64`
- libmkl_rt not found: `direct/ref_pardiso_spd/f64`, `direct/ref_pardiso_spd.analyze/f64`, `direct/ref_pardiso_spd.factor/f64`, `direct/ref_pardiso_spd.solve/f64`, `direct/ref_pardiso_lu/f64`, `direct/ref_pardiso_lu.analyze/f64`, `direct/ref_pardiso_lu.factor/f64`, `direct/ref_pardiso_lu.solve/f64`, `direct3d/ref_pardiso_spd.analyze/f64`, `direct3d/ref_pardiso_spd.factor/f64`, `direct3d/ref_pardiso_spd.solve/f64`, `direct3d/ref_pardiso_lu.analyze/f64`, `direct3d/ref_pardiso_lu.factor/f64`, `direct3d/ref_pardiso_lu.solve/f64`

