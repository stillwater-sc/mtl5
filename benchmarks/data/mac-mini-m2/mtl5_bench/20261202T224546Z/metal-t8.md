## mac-mini-m2 -- metal, 8 threads, class medium

| | |
|---|---|
| CPU | Apple M2 (aarch64, 8 logical cores) |
| OS | macOS 26.4.1 |
| compiler | Apple Clang 21.0.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `3ebe7cdbe9e1` |
| FMA peak (ceiling) | f64 274.1 GFLOP/s, f32 542.0 GFLOP/s |
| ... hardware, NEON | f64 274.1, f32 542.0 GFLOP/s |
| ... this build, scalar | f64 136.5, f32 134.0 GFLOP/s |
| bandwidth | read 62.2, update 76.0, triad 61.0 GB/s (ceiling 76.0) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| accel | 75 | 25% | 420% | 0 | 12% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| accel | gemm.n256@host | f32 | 256x256x256 | 0.031 ms | 1079.48 | 25.30 | 199% | ok | 1.0x (13%) |
| accel | gemm.n512@host | f32 | 512x512x512 | 0.196 ms | 1371.90 | 16.08 | 253% | ok | 1.0x (12%) |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 1.544 ms | 1391.01 | 8.15 | 257% | ok | 1.0x (12%) |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 14.712 ms | 1167.74 | 3.42 | 215% | ok | 1.1x (14%) |
| accel | gemv.n1024@host | f32 | n=1024 | 0.018 ms | 119.26 | 239.00 | 314%\* | ok | 1.0x (13%) |
| accel | gemv.n2048@host | f32 | n=2048 | 0.139 ms | 60.24 | 120.60 | 159% ! | ok | 1.0x (12%) |
| accel | gemv.n4096@host | f32 | n=4096 | 1.150 ms | 29.17 | 58.36 | 77% | ok | 1.0x (13%) |
| accel | lu.n256@host | f32 | 256x256 | 0.223 ms | 50.10 | 2.35 | 9% | ok | 1.0x (12%) |
| accel | lu.n512@host | f32 | 512x512 | 1.377 ms | 64.97 | 1.52 | 12% | ok | 1.0x (13%) |
| accel | lu.n1024@host | f32 | 1024x1024 | 7.842 ms | 91.28 | 1.07 | 17% | ok | 1.0x (13%) |
| accel | lu.n2048@host | f32 | 2048x2048 | 63.462 ms | 90.24 | 0.53 | 17% | ok | 1.0x (13%) |
| accel | cholesky.n256@host | f32 | 256x256 | 0.124 ms | 45.05 | 4.22 | 8% | ok | 1.0x (12%) |
| accel | cholesky.n512@host | f32 | 512x512 | 0.946 ms | 47.28 | 2.22 | 9% | ok | 1.0x (13%) |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 4.791 ms | 74.70 | 1.75 | 14% | ok | 1.0x (12%) |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 30.115 ms | 95.08 | 1.11 | 18% | ok | 1.0x (12%) |
| accel | gemm.n256@device | f32 | 256x256x256 | 0.253 ms | 132.80 | 3.11 | n/a | ok | 1.1x (14%) |
| accel | gemm.n512@device | f32 | 512x512x512 | 0.361 ms | 743.24 | 8.71 | n/a | ok | 1.0x (12%) |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 1.051 ms | 2043.36 | 11.97 | n/a | ok | 1.0x (12%) |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 6.368 ms | 2697.65 | 7.90 | n/a | ok | 1.0x (13%) |
| accel | gemv.n1024@device | f32 | n=1024 | 0.271 ms | 7.74 | 15.50 | n/a | ok | 1.0x (13%) |
| accel | gemv.n2048@device | f32 | n=2048 | 0.401 ms | 20.93 | 41.91 | n/a | ok | 1.0x (12%) |
| accel | gemv.n4096@device | f32 | n=4096 | 0.957 ms | 35.06 | 70.16 | n/a | ok | 1.0x (13%) |
| accel | lu.n256@device | f32 | 256x256 | 3.929 ms | 2.85 | 0.13 | n/a | ok | 1.0x (12%) |
| accel | lu.n512@device | f32 | 512x512 | 7.510 ms | 11.91 | 0.28 | n/a | ok | 1.0x (12%) |
| accel | lu.n1024@device | f32 | 1024x1024 | 15.102 ms | 47.40 | 0.56 | n/a | ok | 1.0x (12%) |
| accel | lu.n2048@device | f32 | 2048x2048 | 39.025 ms | 146.74 | 0.86 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n256@device | f32 | 256x256 | 5.569 ms | 1.00 | 0.09 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n512@device | f32 | 512x512 | 23.600 ms | 1.90 | 0.09 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n1024@device | f32 | 1024x1024 | 109.497 ms | 3.27 | 0.08 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n2048@device | f32 | 2048x2048 | 483.907 ms | 5.92 | 0.07 | n/a | ok | 1.0x (12%) |
| accel | gemm.n256@shared | f32 | 256x256x256 | 0.256 ms | 131.11 | 3.07 | n/a | ok | 1.0x (12%) |
| accel | gemm.n512@shared | f32 | 512x512x512 | 0.358 ms | 750.43 | 8.79 | n/a | ok | 1.0x (12%) |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 1.044 ms | 2057.06 | 12.05 | n/a | ok | 1.0x (13%) |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 6.362 ms | 2700.41 | 7.91 | n/a | ok | 1.0x (13%) |
| accel | gemv.n1024@shared | f32 | n=1024 | 0.284 ms | 7.39 | 14.81 | n/a | ok | 0.9x (11%) |
| accel | gemv.n2048@shared | f32 | n=2048 | 0.405 ms | 20.74 | 41.52 | n/a | ok | 1.0x (12%) |
| accel | gemv.n4096@shared | f32 | n=4096 | 0.962 ms | 34.87 | 69.78 | n/a | ok | 1.0x (12%) |
| accel | lu.n256@shared | f32 | 256x256 | 3.718 ms | 3.01 | 0.14 | n/a | ok | 1.0x (12%) |
| accel | lu.n512@shared | f32 | 512x512 | 7.328 ms | 12.21 | 0.29 | n/a | ok | 1.0x (13%) |
| accel | lu.n1024@shared | f32 | 1024x1024 | 15.103 ms | 47.40 | 0.56 | n/a | ok | 1.0x (12%) |
| accel | lu.n2048@shared | f32 | 2048x2048 | 39.386 ms | 145.40 | 0.85 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n256@shared | f32 | 256x256 | 5.379 ms | 1.04 | 0.10 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n512@shared | f32 | 512x512 | 24.237 ms | 1.85 | 0.09 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n1024@shared | f32 | 1024x1024 | 110.865 ms | 3.23 | 0.08 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n2048@shared | f32 | 2048x2048 | 484.736 ms | 5.91 | 0.07 | n/a | ok | 1.0x (12%) |
| accel | gemm.n256@copy | f32 | 256x256x256 | 1.005 ms | 33.38 | 0.78 | n/a | ok | 0.9x (11%) |
| accel | gemm.n512@copy | f32 | 512x512x512 | 1.201 ms | 223.60 | 2.62 | n/a | ok | 1.2x (15%) |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 3.038 ms | 706.89 | 4.14 | n/a | ok | 1.0x (13%) |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 12.939 ms | 1327.78 | 3.89 | n/a | ok | 1.0x (13%) |
| accel | gemv.n1024@copy | f32 | n=1024 | 1.208 ms | 1.74 | 3.48 | n/a | ok | 1.0x (13%) |
| accel | gemv.n2048@copy | f32 | n=2048 | 2.859 ms | 2.93 | 5.87 | n/a | ok | 1.0x (13%) |
| accel | gemv.n4096@copy | f32 | n=4096 | 11.289 ms | 2.97 | 5.95 | n/a | ok | 1.0x (13%) |
| accel | lu.n256@copy | f32 | 256x256 | 4.457 ms | 2.51 | 0.12 | n/a | ok | 1.0x (13%) |
| accel | lu.n512@copy | f32 | 512x512 | 8.221 ms | 10.88 | 0.26 | n/a | ok | 1.0x (13%) |
| accel | lu.n1024@copy | f32 | 1024x1024 | 16.486 ms | 43.42 | 0.51 | n/a | ok | 1.0x (12%) |
| accel | lu.n2048@copy | f32 | 2048x2048 | 43.483 ms | 131.70 | 0.77 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n256@copy | f32 | 256x256 | 6.039 ms | 0.93 | 0.09 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n512@copy | f32 | 512x512 | 25.146 ms | 1.78 | 0.08 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n1024@copy | f32 | 1024x1024 | 112.525 ms | 3.18 | 0.07 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n2048@copy | f32 | 2048x2048 | 489.112 ms | 5.85 | 0.07 | n/a | ok | 1.0x (12%) |
| accel | gemm.n256@host | f64 | 256x256x256 | 0.099 ms | 339.36 | 15.91 | 124% | ok | 1.0x (13%) |
| accel | gemm.n512@host | f64 | 512x512x512 | 0.758 ms | 354.21 | 8.30 | 129% | ok | 1.0x (12%) |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 7.199 ms | 298.32 | 3.50 | 109% | ok | 1.0x (12%) |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 69.569 ms | 246.95 | 1.45 | 90% | ok | 1.0x (12%) |
| accel | gemv.n1024@host | f64 | n=1024 | 0.026 ms | 79.64 | 319.17 | 420%\* | ok | 1.0x (12%) |
| accel | gemv.n2048@host | f64 | n=2048 | 0.452 ms | 18.57 | 74.34 | 98% | ok | 1.0x (13%) |
| accel | gemv.n4096@host | f64 | n=4096 | 2.251 ms | 14.91 | 59.65 | 78% | ok | 1.0x (12%) |
| accel | lu.n256@host | f64 | 256x256 | 0.378 ms | 29.60 | 2.77 | 11% | ok | 1.0x (13%) |
| accel | lu.n512@host | f64 | 512x512 | 1.994 ms | 44.87 | 2.10 | 16% | ok | 1.0x (12%) |
| accel | lu.n1024@host | f64 | 1024x1024 | 10.843 ms | 66.02 | 1.55 | 24% | ok | 1.0x (13%) |
| accel | lu.n2048@host | f64 | 2048x2048 | 83.163 ms | 68.86 | 0.81 | 25% | ok | 1.0x (13%) |
| accel | cholesky.n256@host | f64 | 256x256 | 0.253 ms | 22.14 | 4.15 | 8% | ok | 1.0x (12%) |
| accel | cholesky.n512@host | f64 | 512x512 | 1.281 ms | 34.92 | 3.27 | 13% | ok | 1.0x (13%) |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 7.774 ms | 46.04 | 2.16 | 17% | ok | 1.0x (13%) |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 52.266 ms | 54.78 | 1.28 | 20% | ok | 1.0x (12%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

Skipped in this build:

- metal does not compute in f64: `accel/gemm.n256@device/f64`, `accel/gemm.n512@device/f64`, `accel/gemm.n1024@device/f64`, `accel/gemm.n2048@device/f64`, `accel/gemv.n1024@device/f64`, `accel/gemv.n2048@device/f64`, `accel/gemv.n4096@device/f64`, `accel/lu.n256@device/f64`, `accel/lu.n512@device/f64`, `accel/lu.n1024@device/f64`, `accel/lu.n2048@device/f64`, `accel/cholesky.n256@device/f64`, `accel/cholesky.n512@device/f64`, `accel/cholesky.n1024@device/f64`, `accel/cholesky.n2048@device/f64`, `accel/gemm.n256@shared/f64`, `accel/gemm.n512@shared/f64`, `accel/gemm.n1024@shared/f64`, `accel/gemm.n2048@shared/f64`, `accel/gemv.n1024@shared/f64`, `accel/gemv.n2048@shared/f64`, `accel/gemv.n4096@shared/f64`, `accel/lu.n256@shared/f64`, `accel/lu.n512@shared/f64`, `accel/lu.n1024@shared/f64`, `accel/lu.n2048@shared/f64`, `accel/cholesky.n256@shared/f64`, `accel/cholesky.n512@shared/f64`, `accel/cholesky.n1024@shared/f64`, `accel/cholesky.n2048@shared/f64`, `accel/gemm.n256@copy/f64`, `accel/gemm.n512@copy/f64`, `accel/gemm.n1024@copy/f64`, `accel/gemm.n2048@copy/f64`, `accel/gemv.n1024@copy/f64`, `accel/gemv.n2048@copy/f64`, `accel/gemv.n4096@copy/f64`, `accel/lu.n256@copy/f64`, `accel/lu.n512@copy/f64`, `accel/lu.n1024@copy/f64`, `accel/lu.n2048@copy/f64`, `accel/cholesky.n256@copy/f64`, `accel/cholesky.n512@copy/f64`, `accel/cholesky.n1024@copy/f64`, `accel/cholesky.n2048@copy/f64`

