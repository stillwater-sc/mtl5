## mac-mini-m2 -- metal, 8 threads, class medium

| | |
|---|---|
| CPU | Apple M2 (aarch64, 8 logical cores) |
| OS | macOS 26.4.1 |
| compiler | Apple Clang 21.0.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `3ebe7cdbe9e1` |
| FMA peak (ceiling) | f64 269.4 GFLOP/s, f32 544.4 GFLOP/s |
| ... hardware, NEON | f64 269.4, f32 544.4 GFLOP/s |
| ... this build, scalar | f64 136.6, f32 137.0 GFLOP/s |
| bandwidth | read 62.1, update 75.6, triad 60.7 GB/s (ceiling 75.6) |
| last-level cache | 16 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| accel | 75 | 26% | 419% | 0 | 13% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| accel | gemm.n256@host | f32 | 256x256x256 | 0.031 ms | 1069.46 | 25.07 | 196% | ok | 1.0x (12%) |
| accel | gemm.n512@host | f32 | 512x512x512 | 0.196 ms | 1371.32 | 16.07 | 252% | ok | 1.0x (12%) |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 1.544 ms | 1391.27 | 8.15 | 256% | ok | 1.0x (13%) |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 14.714 ms | 1167.57 | 3.42 | 214% | ok | 1.0x (12%) |
| accel | gemv.n1024@host | f32 | n=1024 | 0.018 ms | 118.99 | 238.44 | 315%\* | ok | 1.0x (13%) |
| accel | gemv.n2048@host | f32 | n=2048 | 0.140 ms | 59.81 | 119.74 | 158% ! | ok | 0.9x (11%) |
| accel | gemv.n4096@host | f32 | n=4096 | 1.164 ms | 28.81 | 57.66 | 76% | ok | 1.0x (13%) |
| accel | lu.n256@host | f32 | 256x256 | 0.223 ms | 50.12 | 2.35 | 9% | ok | 1.0x (13%) |
| accel | lu.n512@host | f32 | 512x512 | 1.381 ms | 64.78 | 1.52 | 12% | ok | 1.0x (12%) |
| accel | lu.n1024@host | f32 | 1024x1024 | 7.842 ms | 91.28 | 1.07 | 17% | ok | 1.0x (13%) |
| accel | lu.n2048@host | f32 | 2048x2048 | 64.348 ms | 88.99 | 0.52 | 16% | ok | 1.0x (13%) |
| accel | cholesky.n256@host | f32 | 256x256 | 0.124 ms | 45.07 | 4.23 | 8% | ok | 1.0x (13%) |
| accel | cholesky.n512@host | f32 | 512x512 | 0.947 ms | 47.25 | 2.21 | 9% | ok | 1.0x (13%) |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 4.792 ms | 74.68 | 1.75 | 14% | ok | 1.0x (12%) |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 29.913 ms | 95.72 | 1.12 | 18% | ok | 1.0x (12%) |
| accel | gemm.n256@device | f32 | 256x256x256 | 0.256 ms | 131.05 | 3.07 | n/a | ok | 1.1x (14%) |
| accel | gemm.n512@device | f32 | 512x512x512 | 0.361 ms | 742.56 | 8.70 | n/a | ok | 1.0x (12%) |
| accel | gemm.n1024@device | f32 | 1024x1024x1024 | 1.052 ms | 2041.98 | 11.96 | n/a | ok | 1.0x (12%) |
| accel | gemm.n2048@device | f32 | 2048x2048x2048 | 6.362 ms | 2700.25 | 7.91 | n/a | ok | 1.0x (13%) |
| accel | gemv.n1024@device | f32 | n=1024 | 0.285 ms | 7.37 | 14.76 | n/a | ok | 1.0x (12%) |
| accel | gemv.n2048@device | f32 | n=2048 | 0.399 ms | 21.04 | 42.13 | n/a | ok | 1.0x (12%) |
| accel | gemv.n4096@device | f32 | n=4096 | 0.958 ms | 35.04 | 70.11 | n/a | ok | 1.0x (12%) |
| accel | lu.n256@device | f32 | 256x256 | 3.925 ms | 2.85 | 0.13 | n/a | ok | 1.0x (12%) |
| accel | lu.n512@device | f32 | 512x512 | 7.457 ms | 12.00 | 0.28 | n/a | ok | 1.0x (13%) |
| accel | lu.n1024@device | f32 | 1024x1024 | 15.085 ms | 47.45 | 0.56 | n/a | ok | 1.0x (12%) |
| accel | lu.n2048@device | f32 | 2048x2048 | 38.975 ms | 146.93 | 0.86 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n256@device | f32 | 256x256 | 5.576 ms | 1.00 | 0.09 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n512@device | f32 | 512x512 | 24.389 ms | 1.83 | 0.09 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n1024@device | f32 | 1024x1024 | 110.665 ms | 3.23 | 0.08 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n2048@device | f32 | 2048x2048 | 482.325 ms | 5.94 | 0.07 | n/a | ok | 1.0x (13%) |
| accel | gemm.n256@shared | f32 | 256x256x256 | 0.219 ms | 153.22 | 3.59 | n/a | ok | 1.1x (14%) |
| accel | gemm.n512@shared | f32 | 512x512x512 | 0.339 ms | 791.07 | 9.27 | n/a | ok | 1.0x (13%) |
| accel | gemm.n1024@shared | f32 | 1024x1024x1024 | 1.031 ms | 2082.91 | 12.20 | n/a | ok | 1.0x (13%) |
| accel | gemm.n2048@shared | f32 | 2048x2048x2048 | 6.375 ms | 2694.86 | 7.90 | n/a | ok | 1.0x (12%) |
| accel | gemv.n1024@shared | f32 | n=1024 | 0.288 ms | 7.29 | 14.61 | n/a | ok | 1.0x (12%) |
| accel | gemv.n2048@shared | f32 | n=2048 | 0.394 ms | 21.32 | 42.67 | n/a | ok | 1.0x (12%) |
| accel | gemv.n4096@shared | f32 | n=4096 | 0.952 ms | 35.26 | 70.56 | n/a | ok | 1.0x (13%) |
| accel | lu.n256@shared | f32 | 256x256 | 3.712 ms | 3.01 | 0.14 | n/a | ok | 1.0x (12%) |
| accel | lu.n512@shared | f32 | 512x512 | 7.339 ms | 12.19 | 0.29 | n/a | ok | 1.0x (13%) |
| accel | lu.n1024@shared | f32 | 1024x1024 | 15.077 ms | 47.48 | 0.56 | n/a | ok | 1.0x (12%) |
| accel | lu.n2048@shared | f32 | 2048x2048 | 39.428 ms | 145.24 | 0.85 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n256@shared | f32 | 256x256 | 5.386 ms | 1.04 | 0.10 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n512@shared | f32 | 512x512 | 24.206 ms | 1.85 | 0.09 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n1024@shared | f32 | 1024x1024 | 110.900 ms | 3.23 | 0.08 | n/a | ok | 1.0x (12%) |
| accel | cholesky.n2048@shared | f32 | 2048x2048 | 484.706 ms | 5.91 | 0.07 | n/a | ok | 1.0x (12%) |
| accel | gemm.n256@copy | f32 | 256x256x256 | 0.990 ms | 33.91 | 0.79 | n/a | ok | 1.0x (12%) |
| accel | gemm.n512@copy | f32 | 512x512x512 | 1.464 ms | 183.32 | 2.15 | n/a | ok | 0.8x (10%) |
| accel | gemm.n1024@copy | f32 | 1024x1024x1024 | 3.099 ms | 693.01 | 4.06 | n/a | ok | 1.0x (12%) |
| accel | gemm.n2048@copy | f32 | 2048x2048x2048 | 13.093 ms | 1312.16 | 3.84 | n/a | ok | 1.0x (13%) |
| accel | gemv.n1024@copy | f32 | n=1024 | 1.214 ms | 1.73 | 3.46 | n/a | ok | 0.9x (12%) |
| accel | gemv.n2048@copy | f32 | n=2048 | 2.890 ms | 2.90 | 5.81 | n/a | ok | 1.0x (13%) |
| accel | gemv.n4096@copy | f32 | n=4096 | 11.570 ms | 2.90 | 5.80 | n/a | ok | 0.9x (12%) |
| accel | lu.n256@copy | f32 | 256x256 | 4.402 ms | 2.54 | 0.12 | n/a | ok | 1.0x (13%) |
| accel | lu.n512@copy | f32 | 512x512 | 8.126 ms | 11.01 | 0.26 | n/a | ok | 1.0x (13%) |
| accel | lu.n1024@copy | f32 | 1024x1024 | 16.197 ms | 44.20 | 0.52 | n/a | ok | 1.0x (13%) |
| accel | lu.n2048@copy | f32 | 2048x2048 | 43.151 ms | 132.71 | 0.78 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n256@copy | f32 | 256x256 | 6.040 ms | 0.93 | 0.09 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n512@copy | f32 | 512x512 | 24.764 ms | 1.81 | 0.08 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n1024@copy | f32 | 1024x1024 | 110.720 ms | 3.23 | 0.08 | n/a | ok | 1.0x (13%) |
| accel | cholesky.n2048@copy | f32 | 2048x2048 | 488.184 ms | 5.87 | 0.07 | n/a | ok | 1.0x (13%) |
| accel | gemm.n256@host | f64 | 256x256x256 | 0.099 ms | 339.36 | 15.91 | 126% | ok | 1.0x (13%) |
| accel | gemm.n512@host | f64 | 512x512x512 | 0.757 ms | 354.72 | 8.31 | 132% | ok | 1.0x (12%) |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 6.729 ms | 319.14 | 3.74 | 118% | ok | 1.1x (13%) |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 68.694 ms | 250.09 | 1.47 | 93% | ok | 1.0x (13%) |
| accel | gemv.n1024@host | f64 | n=1024 | 0.027 ms | 79.02 | 316.68 | 419%\* | ok | 1.0x (13%) |
| accel | gemv.n2048@host | f64 | n=2048 | 0.462 ms | 18.16 | 72.69 | 96% | ok | 1.0x (12%) |
| accel | gemv.n4096@host | f64 | n=4096 | 2.358 ms | 14.23 | 56.95 | 75% | ok | 0.9x (12%) |
| accel | lu.n256@host | f64 | 256x256 | 0.381 ms | 29.35 | 2.75 | 11% | ok | 1.0x (12%) |
| accel | lu.n512@host | f64 | 512x512 | 1.975 ms | 45.29 | 2.12 | 17% | ok | 1.0x (13%) |
| accel | lu.n1024@host | f64 | 1024x1024 | 10.855 ms | 65.95 | 1.55 | 24% | ok | 1.0x (12%) |
| accel | lu.n2048@host | f64 | 2048x2048 | 83.263 ms | 68.78 | 0.81 | 26% | ok | 1.0x (13%) |
| accel | cholesky.n256@host | f64 | 256x256 | 0.253 ms | 22.14 | 4.15 | 8% | ok | 1.0x (12%) |
| accel | cholesky.n512@host | f64 | 512x512 | 1.281 ms | 34.92 | 3.27 | 13% | ok | 1.0x (13%) |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 7.797 ms | 45.91 | 2.15 | 17% | ok | 1.0x (12%) |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 52.238 ms | 54.81 | 1.28 | 20% | ok | 1.0x (13%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

Skipped in this build:

- metal does not compute in f64: `accel/gemm.n256@device/f64`, `accel/gemm.n512@device/f64`, `accel/gemm.n1024@device/f64`, `accel/gemm.n2048@device/f64`, `accel/gemv.n1024@device/f64`, `accel/gemv.n2048@device/f64`, `accel/gemv.n4096@device/f64`, `accel/lu.n256@device/f64`, `accel/lu.n512@device/f64`, `accel/lu.n1024@device/f64`, `accel/lu.n2048@device/f64`, `accel/cholesky.n256@device/f64`, `accel/cholesky.n512@device/f64`, `accel/cholesky.n1024@device/f64`, `accel/cholesky.n2048@device/f64`, `accel/gemm.n256@shared/f64`, `accel/gemm.n512@shared/f64`, `accel/gemm.n1024@shared/f64`, `accel/gemm.n2048@shared/f64`, `accel/gemv.n1024@shared/f64`, `accel/gemv.n2048@shared/f64`, `accel/gemv.n4096@shared/f64`, `accel/lu.n256@shared/f64`, `accel/lu.n512@shared/f64`, `accel/lu.n1024@shared/f64`, `accel/lu.n2048@shared/f64`, `accel/cholesky.n256@shared/f64`, `accel/cholesky.n512@shared/f64`, `accel/cholesky.n1024@shared/f64`, `accel/cholesky.n2048@shared/f64`, `accel/gemm.n256@copy/f64`, `accel/gemm.n512@copy/f64`, `accel/gemm.n1024@copy/f64`, `accel/gemm.n2048@copy/f64`, `accel/gemv.n1024@copy/f64`, `accel/gemv.n2048@copy/f64`, `accel/gemv.n4096@copy/f64`, `accel/lu.n256@copy/f64`, `accel/lu.n512@copy/f64`, `accel/lu.n1024@copy/f64`, `accel/lu.n2048@copy/f64`, `accel/cholesky.n256@copy/f64`, `accel/cholesky.n512@copy/f64`, `accel/cholesky.n1024@copy/f64`, `accel/cholesky.n2048@copy/f64`

