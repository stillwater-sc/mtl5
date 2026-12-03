## mac-mini-m2 -- metal, 8 threads, class medium

| | |
|---|---|
| CPU | Apple M2 (aarch64, 8 logical cores) |
| OS | macOS 26.4.1 |
| compiler | Apple Clang 21.0.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `2fe450cf48b4` |
| FMA peak (ceiling) | f64 271.7 GFLOP/s, f32 539.5 GFLOP/s |
| ... hardware, NEON | f64 271.7, f32 539.5 GFLOP/s |
| ... this build, scalar | f64 136.0, f32 136.3 GFLOP/s |
| bandwidth | read 58.5, update 74.4, triad 59.9 GB/s (ceiling 74.4) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| accel | 75 | 81% | 428% | 0 | 13% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| accel | gemm.n256@host | f32 | 256x256x256 | 0.031 ms | 1069.46 | 25.07 | 198% | ok | 1.0x (12%) |
| accel | gemm.n512@host | f32 | 512x512x512 | 0.196 ms | 1371.61 | 16.07 | 254% | ok | 1.0x (13%) |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 1.543 ms | 1391.50 | 8.15 | 258% | ok | 1.0x (12%) |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 16.242 ms | 1057.74 | 3.10 | 196% | ok | 1.0x (13%) |
| accel | gemv.n1024@host | f32 | n=1024 | 0.018 ms | 119.26 | 239.00 | 321%\* | ok | 1.0x (13%) |
| accel | gemv.n2048@host | f32 | n=2048 | 0.129 ms | 64.94 | 130.02 | 175% ! | ok | 1.0x (13%) |
| accel | gemv.n4096@host | f32 | n=4096 | 1.177 ms | 28.52 | 57.07 | 77% | ok | 1.0x (12%) |
| accel | lu.n256@host | f32 | 256x256 | 0.224 ms | 49.94 | 2.34 | 9% | ok | 1.0x (12%) |
| accel | lu.n512@host | f32 | 512x512 | 1.392 ms | 64.28 | 1.51 | 12% | ok | 1.0x (12%) |
| accel | lu.n1024@host | f32 | 1024x1024 | 7.924 ms | 90.34 | 1.06 | 17% | ok | 1.0x (12%) |
| accel | lu.n2048@host | f32 | 2048x2048 | 64.033 ms | 89.43 | 0.52 | 17% | ok | 1.0x (13%) |
| accel | cholesky.n256@host | f32 | 256x256 | 0.027 ms | 207.13 | 19.42 | 38% | ok | 1.0x (13%) |
| accel | cholesky.n512@host | f32 | 512x512 | 0.102 ms | 436.48 | 20.46 | 81% | ok | 1.0x (12%) |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 1.119 ms | 319.86 | 7.50 | 59% | ok | 1.0x (12%) |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 4.973 ms | 575.80 | 6.75 | 107% | ok | 1.0x (12%) |
| accel | gemm.n256@device | f32 | 256x256x256 | 0.247 ms | 135.83 | 3.18 | n/a | ok | 1.1x (14%) |
| accel | gemm.n512@device | f32 | 512x512x512 | 0.357 ms | 752.80 | 8.82 | n/a | ok | 1.0x (13%) |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 1.047 ms | 2051.00 | 12.02 | n/a | ok | 1.0x (12%) |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 6.362 ms | 2700.26 | 7.91 | n/a | ok | 1.0x (13%) |
| accel | gemv.n1024@device | f32 | n=1024 | 0.280 ms | 7.48 | 15.00 | n/a | ok | 1.0x (13%) |
| accel | gemv.n2048@device | f32 | n=2048 | 0.396 ms | 21.16 | 42.37 | n/a | ok | 1.0x (12%) |
| accel | gemv.n4096@device | f32 | n=4096 | 0.964 ms | 34.82 | 69.66 | n/a | ok | 1.0x (12%) |
| accel | lu.n256@device | f32 | 256x256 | 3.910 ms | 2.86 | 0.13 | n/a | ok | 1.0x (12%) |
| accel | lu.n512@device | f32 | 512x512 | 7.510 ms | 11.91 | 0.28 | n/a | ok | 1.0x (12%) |
| accel | lu.n1024@device | f32 | 1024x1024 | 14.895 ms | 48.06 | 0.56 | n/a | ok | 1.0x (13%) |
| accel | lu.n2048@device | f32 | 2048x2048 | 38.377 ms | 149.22 | 0.87 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n256@device | f32 | 256x256 | 0.377 ms | 14.83 | 1.39 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n512@device | f32 | 512x512 | 0.617 ms | 72.51 | 3.40 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n1024@device | f32 | 1024x1024 | 2.425 ms | 147.61 | 3.46 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n2048@device | f32 | 2048x2048 | 9.515 ms | 300.92 | 3.53 | n/a | ok | 1.0x (13%) |
| accel | gemm.n256@shared | f32 | 256x256x256 | 0.247 ms | 135.78 | 3.18 | n/a | ok | 1.0x (12%) |
| accel | gemm.n512@shared | f32 | 512x512x512 | 0.354 ms | 757.58 | 8.88 | n/a | ok | 1.0x (13%) |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 1.048 ms | 2049.70 | 12.01 | n/a | ok | 1.0x (12%) |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 6.369 ms | 2697.56 | 7.90 | n/a | ok | 1.0x (12%) |
| accel | gemv.n1024@shared | f32 | n=1024 | 0.281 ms | 7.46 | 14.96 | n/a | ok | 1.0x (12%) |
| accel | gemv.n2048@shared | f32 | n=2048 | 0.393 ms | 21.35 | 42.75 | n/a | ok | 1.0x (13%) |
| accel | gemv.n4096@shared | f32 | n=4096 | 0.952 ms | 35.26 | 70.55 | n/a | ok | 1.1x (13%) |
| accel | lu.n256@shared | f32 | 256x256 | 3.704 ms | 3.02 | 0.14 | n/a | ok | 1.0x (12%) |
| accel | lu.n512@shared | f32 | 512x512 | 7.314 ms | 12.23 | 0.29 | n/a | ok | 1.0x (12%) |
| accel | lu.n1024@shared | f32 | 1024x1024 | 15.046 ms | 47.57 | 0.56 | n/a | ok | 1.0x (13%) |
| accel | lu.n2048@shared | f32 | 2048x2048 | 39.350 ms | 145.53 | 0.85 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n256@shared | f32 | 256x256 | 0.038 ms | 146.69 | 13.75 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n512@shared | f32 | 512x512 | 0.146 ms | 305.82 | 14.34 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n1024@shared | f32 | 1024x1024 | 1.296 ms | 276.25 | 6.47 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n2048@shared | f32 | 2048x2048 | 5.670 ms | 505.00 | 5.92 | n/a | ok | 1.0x (12%) |
| accel | gemm.n256@copy | f32 | 256x256x256 | 1.000 ms | 33.56 | 0.79 | n/a | ok | 1.0x (12%) |
| accel | gemm.n512@copy | f32 | 512x512x512 | 1.418 ms | 189.27 | 2.22 | n/a | ok | 0.8x (11%) |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 3.046 ms | 704.93 | 4.13 | n/a | ok | 1.0x (13%) |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 12.906 ms | 1331.10 | 3.90 | n/a | ok | 1.0x (13%) |
| accel | gemv.n1024@copy | f32 | n=1024 | 1.197 ms | 1.75 | 3.51 | n/a | ok | 1.0x (13%) |
| accel | gemv.n2048@copy | f32 | n=2048 | 2.855 ms | 2.94 | 5.88 | n/a | ok | 1.0x (13%) |
| accel | gemv.n4096@copy | f32 | n=4096 | 10.639 ms | 3.15 | 6.31 | n/a | ok | 1.1x (14%) |
| accel | lu.n256@copy | f32 | 256x256 | 4.442 ms | 2.52 | 0.12 | n/a | ok | 1.0x (12%) |
| accel | lu.n512@copy | f32 | 512x512 | 8.284 ms | 10.80 | 0.25 | n/a | ok | 1.0x (13%) |
| accel | lu.n1024@copy | f32 | 1024x1024 | 16.455 ms | 43.50 | 0.51 | n/a | ok | 1.0x (12%) |
| accel | lu.n2048@copy | f32 | 2048x2048 | 43.363 ms | 132.06 | 0.77 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n256@copy | f32 | 256x256 | 0.714 ms | 7.83 | 0.73 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n512@copy | f32 | 512x512 | 1.162 ms | 38.51 | 1.81 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n1024@copy | f32 | 1024x1024 | 3.746 ms | 95.55 | 2.24 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n2048@copy | f32 | 2048x2048 | 14.293 ms | 200.33 | 2.35 | n/a | ok | 1.0x (13%) |
| accel | gemm.n256@host | f64 | 256x256x256 | 0.099 ms | 339.50 | 15.91 | 125% | ok | 1.0x (13%) |
| accel | gemm.n512@host | f64 | 512x512x512 | 0.756 ms | 355.07 | 8.32 | 131% | ok | 1.0x (12%) |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 7.139 ms | 300.79 | 3.52 | 111% | ok | 1.0x (13%) |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 68.720 ms | 250.00 | 1.46 | 92% | ok | 1.0x (13%) |
| accel | gemv.n1024@host | f64 | n=1024 | 0.026 ms | 79.39 | 318.17 | 428%\* | ok | 1.0x (13%) |
| accel | gemv.n2048@host | f64 | n=2048 | 0.446 ms | 18.80 | 75.27 | 101% | ok | 1.0x (13%) |
| accel | gemv.n4096@host | f64 | n=4096 | 2.234 ms | 15.02 | 60.12 | 81% | ok | 1.0x (13%) |
| accel | lu.n256@host | f64 | 256x256 | 0.381 ms | 29.38 | 2.75 | 11% | ok | 1.0x (13%) |
| accel | lu.n512@host | f64 | 512x512 | 1.982 ms | 45.15 | 2.12 | 17% | ok | 1.0x (12%) |
| accel | lu.n1024@host | f64 | 1024x1024 | 10.888 ms | 65.75 | 1.54 | 24% | ok | 1.0x (12%) |
| accel | lu.n2048@host | f64 | 2048x2048 | 83.142 ms | 68.88 | 0.81 | 25% | ok | 1.0x (12%) |
| accel | cholesky.n256@host | f64 | 256x256 | 0.051 ms | 108.68 | 20.38 | 40% | ok | 1.0x (12%) |
| accel | cholesky.n512@host | f64 | 512x512 | 0.262 ms | 170.82 | 16.01 | 63% | ok | 1.0x (13%) |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 2.448 ms | 146.18 | 6.85 | 54% | ok | 1.0x (12%) |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 15.686 ms | 182.54 | 4.28 | 67% | ok | 1.0x (12%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

Skipped in this build:

- metal does not compute in f64: `accel/gemm.n256@device/f64`, `accel/gemm.n512@device/f64`, `accel/gemm.n1024@device/f64`, `accel/gemm.n2048@device/f64`, `accel/gemv.n1024@device/f64`, `accel/gemv.n2048@device/f64`, `accel/gemv.n4096@device/f64`, `accel/lu.n256@device/f64`, `accel/lu.n512@device/f64`, `accel/lu.n1024@device/f64`, `accel/lu.n2048@device/f64`, `accel/cholesky.n256@device/f64`, `accel/cholesky.n512@device/f64`, `accel/cholesky.n1024@device/f64`, `accel/cholesky.n2048@device/f64`, `accel/gemm.n256@shared/f64`, `accel/gemm.n512@shared/f64`, `accel/gemm.n1024@shared/f64`, `accel/gemm.n2048@shared/f64`, `accel/gemv.n1024@shared/f64`, `accel/gemv.n2048@shared/f64`, `accel/gemv.n4096@shared/f64`, `accel/lu.n256@shared/f64`, `accel/lu.n512@shared/f64`, `accel/lu.n1024@shared/f64`, `accel/lu.n2048@shared/f64`, `accel/cholesky.n256@shared/f64`, `accel/cholesky.n512@shared/f64`, `accel/cholesky.n1024@shared/f64`, `accel/cholesky.n2048@shared/f64`, `accel/gemm.n256@copy/f64`, `accel/gemm.n512@copy/f64`, `accel/gemm.n1024@copy/f64`, `accel/gemm.n2048@copy/f64`, `accel/gemv.n1024@copy/f64`, `accel/gemv.n2048@copy/f64`, `accel/gemv.n4096@copy/f64`, `accel/lu.n256@copy/f64`, `accel/lu.n512@copy/f64`, `accel/lu.n1024@copy/f64`, `accel/lu.n2048@copy/f64`, `accel/cholesky.n256@copy/f64`, `accel/cholesky.n512@copy/f64`, `accel/cholesky.n1024@copy/f64`, `accel/cholesky.n2048@copy/f64`

