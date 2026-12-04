## i7-12700k -- cpu, 8 threads, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `00be0014881c` |
| FMA peak (ceiling) | f64 599.3 GFLOP/s, f32 1200.4 GFLOP/s |
| ... hardware, AVX2+FMA | f64 599.3, f32 1200.4 GFLOP/s |
| ... this build, scalar | f64 9.9, f32 10.0 GFLOP/s |
| bandwidth | read 82.6, update 77.2, triad 75.7 GB/s (ceiling 82.6) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks | median parallel efficiency |
|---|---:|---:|---:|---:|---:|
| accel | 30 | 59% | 1146% | 0 | 58% |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check | speedup (efficiency) |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| accel | gemm.n256@host | f32 | 256x256x256 | 0.037 ms | 905.95 | 21.23 | 75% | ok | 6.3x (78%) |
| accel | gemm.n512@host | f32 | 512x512x512 | 0.265 ms | 1013.42 | 11.88 | 84% | ok | 6.9x (87%) |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 1.955 ms | 1098.40 | 6.44 | 92% | ok | 7.4x (92%) |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 15.541 ms | 1105.47 | 3.24 | 92% | ok | 7.3x (92%) |
| accel | gemv.n1024@host | f32 | n=1024 | 0.004 ms | 467.80 | 937.43 | 1135%\* | ok | 13.9x (173%) |
| accel | gemv.n2048@host | f32 | n=2048 | 0.031 ms | 274.22 | 548.97 | 665%\* | ok | 7.8x (97%) |
| accel | gemv.n4096@host | f32 | n=4096 | 0.571 ms | 58.72 | 117.50 | 142% | ok | 2.9x (36%) |
| accel | lu.n256@host | f32 | 256x256 | 0.190 ms | 59.02 | 2.77 | 5% | ok | 1.0x (12%) |
| accel | lu.n512@host | f32 | 512x512 | 0.683 ms | 130.95 | 3.07 | 11% | ok | 1.8x (22%) |
| accel | lu.n1024@host | f32 | 1024x1024 | 2.956 ms | 242.16 | 2.84 | 20% | ok | 2.7x (34%) |
| accel | lu.n2048@host | f32 | 2048x2048 | 13.594 ms | 421.27 | 2.47 | 35% | ok | 3.9x (48%) |
| accel | cholesky.n256@host | f32 | 256x256 | 0.070 ms | 80.10 | 7.51 | 9%\* | ok | 1.1x (13%) |
| accel | cholesky.n512@host | f32 | 512x512 | 0.209 ms | 214.51 | 10.05 | 18% | ok | 2.3x (29%) |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 0.747 ms | 479.26 | 11.23 | 40% | ok | 4.6x (58%) |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 4.032 ms | 710.08 | 8.32 | 59% | ok | 6.0x (75%) |
| accel | gemm.n256@host | f64 | 256x256x256 | 0.080 ms | 419.21 | 19.65 | 70% | ok | 6.0x (75%) |
| accel | gemm.n512@host | f64 | 512x512x512 | 0.540 ms | 497.41 | 11.66 | 83% | ok | 6.9x (86%) |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 4.095 ms | 524.47 | 6.15 | 88% | ok | 7.1x (89%) |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 32.554 ms | 527.73 | 3.09 | 88% | ok | 7.1x (89%) |
| accel | gemv.n1024@host | f64 | n=1024 | 0.009 ms | 236.14 | 946.40 | 1146%\* | ok | 11.5x (143%) |
| accel | gemv.n2048@host | f64 | n=2048 | 0.137 ms | 61.24 | 245.22 | 297% ! | ok | 5.6x (70%) |
| accel | gemv.n4096@host | f64 | n=4096 | 1.466 ms | 22.89 | 91.62 | 111% | ok | 2.4x (30%) |
| accel | lu.n256@host | f64 | 256x256 | 0.238 ms | 46.93 | 4.40 | 8% | ok | 1.4x (18%) |
| accel | lu.n512@host | f64 | 512x512 | 1.155 ms | 77.46 | 3.63 | 13% | ok | 2.1x (26%) |
| accel | lu.n1024@host | f64 | 1024x1024 | 4.471 ms | 160.11 | 3.75 | 27% | ok | 3.3x (41%) |
| accel | lu.n2048@host | f64 | 2048x2048 | 32.804 ms | 174.57 | 2.05 | 29% | ok | 3.3x (41%) |
| accel | cholesky.n256@host | f64 | 256x256 | 0.086 ms | 64.85 | 12.16 | 15%\* | ok | 1.6x (20%) |
| accel | cholesky.n512@host | f64 | 512x512 | 0.292 ms | 153.41 | 14.38 | 26% | ok | 3.4x (42%) |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 1.432 ms | 250.00 | 11.72 | 42% | ok | 4.5x (56%) |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 8.453 ms | 338.73 | 7.94 | 57% | ok | 5.3x (66%) |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

! more than 150% of the DRAM roofline for a bandwidth-bound result: the entry's byte model is probably wrong.

