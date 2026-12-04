## ryzen-9-8945hs -- blas, 1 thread, class medium

| | |
|---|---|
| CPU | AMD Ryzen 9 8945HS w/ Radeon 780M Graphics (x86_64, 16 logical cores) |
| OS | Windows 10.0.26300 (26H2) |
| compiler | MSVC 19.52.37029 |
| build | `/DWIN32 /D_WINDOWS /EHsc /O2 /Ob2 /DNDEBUG`, SIMD scalar |
| commit | `cba61d3d7f5f` |
| FMA peak (ceiling) | f64 77.7 GFLOP/s, f32 126.5 GFLOP/s |
| ... hardware, AVX-512F | f64 77.7, f32 126.5 GFLOP/s |
| ... this build, scalar | f64 1.9, f32 1.9 GFLOP/s |
| bandwidth | read 36.9, update 51.8, triad 38.3 GB/s (ceiling 51.8) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| blas1 | 10 | 20% | 99% | 0 |
| blas2 | 10 | 71% | 87% | 0 |
| blas3 | 10 | 65% | 89% | 0 |
| factor | 12 | 18% | 33% | 0 |
| eigen | 10 | 14% | 43% | 0 |
| elementwise | 5 | 6% | 10% | 0 |
| sparse | 6 | 21% | 57% | 0 |
| direct | 19 | 1% | 17% | 0 |
| ordering | 5 | n/a | n/a | 0 |
| direct3d | 12 | 2% | 12% | 0 |
| krylov | 13 | n/a | n/a | 0 |
| pc | 7 | n/a | n/a | 0 |
| smoother | 3 | 27% | 34% | 0 |
| mg | 1 | 28% | 28% | 0 |
| sparse_eig | 4 | n/a | n/a | 0 |
| mixed | 3 | 11% | 20% | 0 |
| integer | 9 | n/a | n/a | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| blas1 | dot | f64 | n=8388608 | 12.272 ms | 1.37 | 10.94 | 21% | ok |
| blas1 | dot | f32 | n=8388608 | 12.237 ms | 1.37 | 5.48 | 11% | ok |
| blas1 | axpy | f64 | n=8388608 | 12.884 ms | 1.30 | 15.63 | 30% | ok |
| blas1 | axpy | f32 | n=8388608 | 12.797 ms | 1.31 | 7.87 | 15% | ok |
| blas1 | scale | f64 | n=8388608 | 2.631 ms | 3.19 | 51.01 | 99% | ok |
| blas1 | two_norm | f64 | n=8388608 | 11.703 ms | 1.43 | 5.73 | 11% | ok |
| blas1 | one_norm | f64 | n=8388608 | 6.414 ms | 1.31 | 10.46 | 20% | ok |
| blas1 | infinity_norm | f64 | n=8388608 | 6.458 ms | 1.30 | 10.39 | 20% | ok |
| blas1 | sum | f64 | n=8388608 | 6.408 ms | 1.31 | 10.47 | 20% | ok |
| blas1 | dot_k3 | f64 | n=8388608 | 101.648 ms | 1.82 | 1.32 | 3% | ok |
| blas2 | gemv | f64 | n=4096 | 3.650 ms | 9.19 | 36.79 | 71% | ok |
| blas2 | gemv | f32 | n=4096 | 1.488 ms | 22.55 | 45.13 | 87% | ok |
| blas2 | gemv_colmajor | f64 | n=4096 | 3.558 ms | 9.43 | 37.74 | 73% | ok |
| blas2 | gemv_colmajor | f32 | n=4096 | 1.559 ms | 21.53 | 43.08 | 83% | ok |
| blas2 | symv | f64 | n=4096 | 2.008 ms | 16.71 | 33.46 | 65% | ok |
| blas2 | trmv | f64 | n=4096 | 1.865 ms | 9.00 | 36.02 | 70% | ok |
| blas2 | trmv | f32 | n=4096 | 0.949 ms | 17.68 | 35.40 | 68% | ok |
| blas2 | trsv | f64 | n=4096 | 1.816 ms | 9.24 | 36.99 | 71% | ok |
| blas2 | trsv | f32 | n=4096 | 0.942 ms | 17.81 | 35.65 | 69% | ok |
| blas2 | ger | f64 | n=4096 | 6.618 ms | 5.07 | 40.57 | 78% | ok |
| blas3 | gemm | f64 | 512x512x512 | 4.572 ms | 58.72 | 1.38 | 76% | ok |
| blas3 | gemm | f32 | 512x512x512 | 2.375 ms | 113.02 | 1.32 | 89% | ok |
| blas3 | gemmt | f64 | 512x512x512 | 3.435 ms | 39.07 | 1.83 | 50% | ok |
| blas3 | symm | f64 | 512x512x512 | 4.765 ms | 56.34 | 1.32 | 73% | ok |
| blas3 | syrk | f64 | 512x512x512 | 3.711 ms | 36.17 | 1.13 | 47% | ok |
| blas3 | syr2k | f64 | 512x512x512 | 6.081 ms | 44.14 | 1.03 | 57% | ok |
| blas3 | trmm | f64 | 512x512x512 | 2.363 ms | 56.79 | 2.22 | 73% | ok |
| blas3 | trsm | f64 | 512x512x512 | 3.497 ms | 38.38 | 1.50 | 49% | ok |
| blas3 | trsm | f32 | 512x512x512 | 1.642 ms | 81.73 | 1.60 | 65% | ok |
| blas3 | kron | f64 | 48x48 (x) 48x48 | 10.232 ms | 0.52 | 4.15 | 8% | ok |
| factor | lu | f64 | 512x512 | 4.070 ms | 21.98 | 1.03 | 28% | ok |
| factor | lu | f32 | 512x512 | 2.335 ms | 38.32 | 0.90 | 30% | ok |
| factor | cholesky | f64 | 512x512 | 1.723 ms | 25.97 | 2.43 | 33% | ok |
| factor | cholesky | f32 | 512x512 | 1.081 ms | 41.37 | 1.94 | 33% | ok |
| factor | ldlt | f64 | 512x512 | 14.766 ms | 3.03 | 0.28 | 4% | ok |
| factor | ldlt_bk | f64 | 512x512 | 12.443 ms | 3.60 | 0.34 | 5% | ok |
| factor | qr | f64 | 512x512 | 10.440 ms | 17.14 | 0.40 | 22% | ok |
| factor | lq | f64 | 512x512 | 82.125 ms | 2.18 | 0.05 | 3% | ok |
| factor | hessenberg | f64 | 512x512 | 947.745 ms | 0.47 | 0.00 | 1% | ok |
| factor | householder | f64 | 512x512 | 4.895 ms | 0.21 | 0.86 | 2%\* | ok |
| factor | inv | f64 | 512x512 | 73.887 ms | 3.63 | 0.06 | 5% | ok |
| factor | lu_iterative_refine | f32>f64 | 512x512 | 6.390 ms | 14.00 | 0.66 | 18% | ok |
| eigen | eigenvalue_symmetric | f64 | 256x256 | 2.149 ms | 10.41 | 0.49 | 13% | ok |
| eigen | eigen_symmetric | f64 | 256x256 | 168.832 ms | 0.89 | 0.01 | 1% | ok |
| eigen | eigen_symmetric_jacobi | f64 | 256x256 | 637.279 ms | 0.24 | 0.00 | 0% | ok |
| eigen | eigenvalue | f64 | 256x256 | 21.381 ms | 7.85 | 0.05 | 10% | ok |
| eigen | schur | f64 | 256x256 | 27.341 ms | 15.34 | 0.04 | 20% | ok |
| eigen | svd | f64 | 256x256 | 10.961 ms | 33.67 | 0.10 | 43% | ok |
| eigen | expm | f64 | 256x256 | 19.306 ms | 13.03 | 0.05 | 17% | ok |
| eigen | sqrtm | f64 | 256x256 | 34.799 ms | 14.46 | 0.03 | 19% | ok |
| eigen | logm | f64 | 256x256 | 143.019 ms | 4.11 | 0.01 | 5% | ok |
| eigen | sylvester | f64 | 256x256 | 92.052 ms | 10.94 | 0.02 | 14% | ok |
| elementwise | exp | f64 | n=8388608 | 32.596 ms | 0.26 | 4.12 | 8% | ok |
| elementwise | log | f64 | n=8388608 | 52.118 ms | 0.16 | 2.58 | 5% | ok |
| elementwise | sin | f64 | n=8388608 | 47.064 ms | 0.18 | 2.85 | 6% | ok |
| elementwise | sqrt | f64 | n=8388608 | 25.669 ms | 0.33 | 5.23 | 10% | ok |
| elementwise | erf | f64 | n=8388608 | 41.688 ms | 0.20 | 3.22 | 6% | ok |
| sparse | spmv | f64 | 512^2 grid, nnz 1308672 | 0.915 ms | 2.86 | 29.74 | 57% | ok |
| sparse | spmv_trans | f64 | 512^2 grid, nnz 1308672 | 1.548 ms | 1.69 | 17.59 | 34% | ok |
| sparse | crs_dense | f64 | 512^2 grid, nnz 1308672 x 16 | 8.092 ms | 5.18 | 10.88 | 21% | ok |
| sparse | spgemm | f64 | 256^2 grid, nnz 326656 | 19.051 ms | 0.17 | 0.60 | 1%\* | ok |
| sparse | expm_multiply | f64 | 256^2 grid, nnz 326656, t = -20 | 697.208 ms | 0.00 | 0.00 | n/a | ok |
| sparse | lower_solve_level | f64 | 192^2 grid, nnz(L) 1003564 | 1.912 ms | 1.05 | 8.71 | 17%\* | ok |
| direct | sparse_cholesky | f64 | 96^2 grid, nnz 45696 | 23.526 ms | 0.48 | 0.03 | 1% | ok |
| direct | sparse_ldlt | f64 | 96^2 grid, nnz 45696 | 35.618 ms | 0.31 | 0.02 | 0% | ok |
| direct | supernodal_ldlt | f64 | 96^2 grid, nnz 45696 | 17.112 ms | 0.65 | 0.04 | 1% | ok |
| direct | sparse_lu | f64 | 96^2 grid, nnz 45696 | 64.685 ms | 0.35 | 0.01 | 0% | ok |
| direct | supernodal_lu | f64 | 96^2 grid, nnz 45696 | 68.955 ms | 0.32 | 0.01 | 0% | ok |
| direct | native_klu | f64 | 96^2 grid, nnz 45696 | 29.848 ms | 0.75 | 0.02 | 1% | ok |
| direct | sparse_qr | f64 | 48^2 grid, nnz 11328 | 43.409 ms | 0.04 | 0.00 | 0% | ok |
| ordering | amd | f64 | 96^2 grid, nnz 45696, scrambled | 4.539 ms | 0.00 | 0.00 | n/a | ok |
| ordering | colamd | f64 | 96^2 grid, nnz 45696, columns scrambled | 7.001 ms | 0.00 | 0.00 | n/a | ok |
| ordering | nested_dissection | f64 | 96^2 grid, nnz 45696, scrambled | 77.114 ms | 0.00 | 0.00 | n/a | ok |
| ordering | rcm | f64 | 96^2 grid, nnz 45696, scrambled | 0.239 ms | 0.00 | 0.00 | n/a | ok |
| ordering | block_triangular_form | f64 | 32 planted blocks, n 8192 | 17.809 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.analyze | f64 | 96^2 grid, nnz 45696 | 3.646 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_cholesky.factor | f64 | 96^2 grid, nnz 45696 | 17.526 ms | 0.64 | 0.04 | 1% | ok |
| direct | sparse_cholesky.solve | f64 | 96^2 grid, nnz 45696 | 0.370 ms | 2.05 | 8.18 | 16%\* | ok |
| direct | supernodal_ldlt.analyze | f64 | 96^2 grid, nnz 45696 | 8.041 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_ldlt.factor | f64 | 96^2 grid, nnz 45696 | 6.953 ms | 1.61 | 0.11 | 2% | ok |
| direct | supernodal_ldlt.solve | f64 | 96^2 grid, nnz 45696 | 0.351 ms | 2.15 | 8.61 | 17%\* | ok |
| direct | sparse_lu.analyze | f64 | 96^2 grid, nnz 45696 | 4.030 ms | 0.00 | 0.00 | n/a | ok |
| direct | sparse_lu.factor | f64 | 96^2 grid, nnz 45696 | 57.418 ms | 0.39 | 0.01 | 1% | ok |
| direct | sparse_lu.solve | f64 | 96^2 grid, nnz 45696 | 1.238 ms | 0.61 | 2.44 | 5%\* | ok |
| direct | supernodal_lu.analyze | f64 | 96^2 grid, nnz 45696 | 5.890 ms | 0.00 | 0.00 | n/a | ok |
| direct | supernodal_lu.factor | f64 | 96^2 grid, nnz 45696 | 59.152 ms | 0.38 | 0.01 | 0% | ok |
| direct | supernodal_lu.solve | f64 | 96^2 grid, nnz 45696 | 1.296 ms | 0.58 | 2.33 | 5%\* | ok |
| direct3d | sparse_cholesky.analyze | f64 | 20^3 grid, nnz 53600 | 6.992 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_cholesky.factor | f64 | 20^3 grid, nnz 53600 | 343.272 ms | 0.90 | 0.00 | 1% | ok |
| direct3d | sparse_cholesky.solve | f64 | 20^3 grid, nnz 53600 | 2.216 ms | 1.52 | 6.08 | 12%\* | ok |
| direct3d | supernodal_ldlt.analyze | f64 | 20^3 grid, nnz 53600 | 17.003 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_ldlt.factor | f64 | 20^3 grid, nnz 53600 | 84.680 ms | 3.64 | 0.01 | 5% | ok |
| direct3d | supernodal_ldlt.solve | f64 | 20^3 grid, nnz 53600 | 2.260 ms | 1.49 | 5.96 | 12%\* | ok |
| direct3d | sparse_lu.analyze | f64 | 20^3 grid, nnz 53600 | 7.439 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | sparse_lu.factor | f64 | 20^3 grid, nnz 53600 | 1146.451 ms | 0.54 | 0.00 | 1% | ok |
| direct3d | sparse_lu.solve | f64 | 20^3 grid, nnz 53600 | 11.283 ms | 0.30 | 1.19 | 2%\* | ok |
| direct3d | supernodal_lu.analyze | f64 | 20^3 grid, nnz 53600 | 10.580 ms | 0.00 | 0.00 | n/a | ok |
| direct3d | supernodal_lu.factor | f64 | 20^3 grid, nnz 53600 | 628.495 ms | 0.98 | 0.00 | 1% | ok |
| direct3d | supernodal_lu.solve | f64 | 20^3 grid, nnz 53600 | 11.092 ms | 0.30 | 1.21 | 2%\* | ok |
| krylov | cg+ic0 | f64 | 128^2 grid, n 16384 | 49.457 ms | 0.00 | 0.00 | n/a | ok |
| krylov | minres+diag | f64 | 128^2 grid, n 16384 | 75.124 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicg+ilu0 | f64 | 128^2 grid, n 16384 | 39.767 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab+ilu0 | f64 | 128^2 grid, n 16384 | 21.229 ms | 0.00 | 0.00 | n/a | ok |
| krylov | bicgstab_ell+ilu0 | f64 | 128^2 grid, n 16384 | 27.657 ms | 0.00 | 0.00 | n/a | ok |
| krylov | cgs+ilu0 | f64 | 128^2 grid, n 16384 | 22.446 ms | 0.00 | 0.00 | n/a | ok |
| krylov | gmres30+ilu0 | f64 | 128^2 grid, n 16384 | 69.248 ms | 0.00 | 0.00 | n/a | ok |
| krylov | qmr+ilu0 | f64 | 128^2 grid, n 16384 | 43.923 ms | 0.00 | 0.00 | n/a | ok |
| krylov | tfqmr+ilu0 | f64 | 128^2 grid, n 16384 | 25.069 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s1+ilu0 | f64 | 128^2 grid, n 16384 | 32.906 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s2+ilu0 | f64 | 128^2 grid, n 16384 | 31.065 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s4+ilu0 | f64 | 128^2 grid, n 16384 | 32.502 ms | 0.00 | 0.00 | n/a | ok |
| krylov | idr_s8+ilu0 | f64 | 128^2 grid, n 16384 | 42.351 ms | 0.00 | 0.00 | n/a | ok |
| pc | diagonal | f64 | 128^2 grid, rows scaled | 0.054 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilu_0 | f64 | 128^2 grid | 2.920 ms | 0.00 | 0.00 | n/a | ok |
| pc | ilut | f64 | 128^2 grid | 27.302 ms | 0.00 | 0.00 | n/a | ok |
| pc | ic_0 | f64 | 128^2 grid | 2.235 ms | 0.00 | 0.00 | n/a | ok |
| pc | ildl | f64 | 128^2 grid | 2.165 ms | 0.00 | 0.00 | n/a | ok |
| pc | ssor | f64 | 128^2 grid | 0.035 ms | 0.00 | 0.00 | n/a | ok |
| pc | block_diagonal4 | f64 | 128^2 grid, rows scaled | 1.680 ms | 0.00 | 0.00 | n/a | ok |
| smoother | jacobi | f64 | 512^2 grid, nnz 1308672 | 1.676 ms | 1.56 | 17.50 | 34% | ok |
| smoother | gauss_seidel | f64 | 512^2 grid, nnz 1308672 | 2.102 ms | 1.25 | 13.95 | 27% | ok |
| smoother | sor1.5 | f64 | 512^2 grid, nnz 1308672 | 2.241 ms | 1.17 | 13.08 | 25% | ok |
| mg | poisson2d_vcycle | f64 | 255^2 grid, 6 levels, 10 V(1,1) | 19.899 ms | 1.93 | 14.61 | 28% | ok |
| sparse_eig | lanczos | f64 | 64x65 Laplacian, k=4, m=80 | 40.742 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | arnoldi | f64 | 64x65 convection-diffusion, k=4, m=80 | 41.121 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | shift_invert | f64 | 64x65 Laplacian, k=4 nearest 0, m=40 | 65.841 ms | 0.00 | 0.00 | n/a | ok |
| sparse_eig | power_iteration | f64 | 64x65 Laplacian, 300 steps | 9.743 ms | 0.00 | 0.00 | n/a | ok |
| mixed | dot | f32>f64 | n=8388608 | 11.740 ms | 1.43 | 5.72 | 11% | ok |
| mixed | gemm | f32>f64 | 512x512x512 | 37.413 ms | 7.17 | 0.11 | 9% | ok |
| mixed | block_scaled_dot | i8+f32 | n=8388608, block 32 | 1.718 ms | 9.77 | 10.38 | 20% | ok |
| integer | dot | i32 | n=8388608, \|v\| <= 15 | 4.036 ms | 4.16 | 16.63 | n/a | ok |
| integer | dot | i16>i32 | n=8388608, \|v\| <= 15 | 3.226 ms | 5.20 | 10.40 | n/a | ok |
| integer | dot | i8>i32 | n=8388608, \|v\| <= 15 | 1.727 ms | 9.71 | 9.71 | n/a | ok |
| integer | dot | u8i8>i32 | n=8388608, \|v\| <= 15 | 1.727 ms | 9.72 | 9.72 | n/a | ok |
| integer | gemm | i32 | 512^3, \|v\| <= 2047 | 10.282 ms | 26.11 | 0.31 | n/a | ok |
| integer | gemm | i16>i32 | 512^3, \|v\| <= 2047 | 38.421 ms | 6.99 | 0.05 | n/a | ok |
| integer | gemm | i8>i32 | 512^3, \|v\| <= 127 | 34.587 ms | 7.76 | 0.05 | n/a | ok |
| integer | gemm_quad | i8>i32 | 512^3, \|v\| <= 127 | 34.702 ms | 7.74 | 0.05 | n/a | ok |
| integer | gemm_quad | u8i8>i32 | 512^3, \|v\| <= 127 | 34.636 ms | 7.75 | 0.05 | n/a | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

Skipped in this build:

- CHOLMOD not found when this build was configured: `direct/ref_cholmod/f64`, `direct/ref_cholmod.analyze/f64`, `direct/ref_cholmod.factor/f64`, `direct/ref_cholmod.solve/f64`, `direct3d/ref_cholmod.analyze/f64`, `direct3d/ref_cholmod.factor/f64`, `direct3d/ref_cholmod.solve/f64`
- MKL PARDISO is loaded only on Linux and macOS: `direct/ref_pardiso_spd/f64`, `direct/ref_pardiso_spd.analyze/f64`, `direct/ref_pardiso_spd.factor/f64`, `direct/ref_pardiso_spd.solve/f64`, `direct/ref_pardiso_lu/f64`, `direct/ref_pardiso_lu.analyze/f64`, `direct/ref_pardiso_lu.factor/f64`, `direct/ref_pardiso_lu.solve/f64`, `direct3d/ref_pardiso_spd.analyze/f64`, `direct3d/ref_pardiso_spd.factor/f64`, `direct3d/ref_pardiso_spd.solve/f64`, `direct3d/ref_pardiso_lu.analyze/f64`, `direct3d/ref_pardiso_lu.factor/f64`, `direct3d/ref_pardiso_lu.solve/f64`

