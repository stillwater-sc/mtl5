## i7-12700k -- cpu, 1 thread, class medium

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700K (x86_64, 20 logical cores) |
| OS | Linux Ubuntu 26.04.1 LTS (7.0.0-44-generic) |
| compiler | GCC 15.2.0 |
| build | ` -O3 -DNDEBUG`, SIMD scalar |
| commit | `00be0014881c` |
| FMA peak (ceiling) | f64 78.3 GFLOP/s, f32 156.5 GFLOP/s |
| ... hardware, AVX2+FMA | f64 78.3, f32 156.5 GFLOP/s |
| ... this build, scalar | f64 1.3, f32 1.3 GFLOP/s |
| bandwidth | read 33.1, update 38.4, triad 32.4 GB/s (ceiling 38.4) |
| last-level cache | 25 MiB |

| area | entries | median %roof | best %roof | failed checks |
|---|---:|---:|---:|---:|
| accel | 30 | 82% | 215% | 0 |

| area | op | type | shape | median | GFLOP/s | GB/s | %roof | check |
|---|---|---|---|---:|---:|---:|---:|---|
| accel | gemm.n256@host | f32 | 256x256x256 | 0.232 ms | 144.34 | 3.38 | 92% | ok |
| accel | gemm.n512@host | f32 | 512x512x512 | 1.834 ms | 146.40 | 1.72 | 94% | ok |
| accel | gemm.n1024@host | f32 | 1024x1024x1024 | 14.427 ms | 148.85 | 0.87 | 95% | ok |
| accel | gemm.n2048@host | f32 | 2048x2048x2048 | 114.187 ms | 150.45 | 0.44 | 96% | ok |
| accel | gemv.n1024@host | f32 | n=1024 | 0.062 ms | 33.70 | 67.54 | 176%\* | ok |
| accel | gemv.n2048@host | f32 | n=2048 | 0.238 ms | 35.18 | 70.43 | 184%\* | ok |
| accel | gemv.n4096@host | f32 | n=4096 | 1.659 ms | 20.23 | 40.48 | 106% | ok |
| accel | lu.n256@host | f32 | 256x256 | 0.188 ms | 59.44 | 2.79 | 38% | ok |
| accel | lu.n512@host | f32 | 512x512 | 1.220 ms | 73.36 | 1.72 | 47% | ok |
| accel | lu.n1024@host | f32 | 1024x1024 | 8.089 ms | 88.50 | 1.04 | 57% | ok |
| accel | lu.n2048@host | f32 | 2048x2048 | 52.573 ms | 108.93 | 0.64 | 70% | ok |
| accel | cholesky.n256@host | f32 | 256x256 | 0.075 ms | 75.02 | 7.03 | 48% | ok |
| accel | cholesky.n512@host | f32 | 512x512 | 0.489 ms | 91.41 | 4.28 | 58% | ok |
| accel | cholesky.n1024@host | f32 | 1024x1024 | 3.449 ms | 103.76 | 2.43 | 66% | ok |
| accel | cholesky.n2048@host | f32 | 2048x2048 | 24.310 ms | 117.78 | 1.38 | 75% | ok |
| accel | gemm.n256@host | f64 | 256x256x256 | 0.483 ms | 69.41 | 3.25 | 89% | ok |
| accel | gemm.n512@host | f64 | 512x512x512 | 3.706 ms | 72.43 | 1.70 | 93% | ok |
| accel | gemm.n1024@host | f64 | 1024x1024x1024 | 29.254 ms | 73.41 | 0.86 | 94% | ok |
| accel | gemm.n2048@host | f64 | 2048x2048x2048 | 230.964 ms | 74.38 | 0.44 | 95% | ok |
| accel | gemv.n1024@host | f64 | n=1024 | 0.102 ms | 20.58 | 82.46 | 215%\* | ok |
| accel | gemv.n2048@host | f64 | n=2048 | 0.764 ms | 10.98 | 43.95 | 115% | ok |
| accel | gemv.n4096@host | f64 | n=4096 | 3.531 ms | 9.50 | 38.03 | 99% | ok |
| accel | lu.n256@host | f64 | 256x256 | 0.343 ms | 32.61 | 3.06 | 42% | ok |
| accel | lu.n512@host | f64 | 512x512 | 2.381 ms | 37.57 | 1.76 | 48% | ok |
| accel | lu.n1024@host | f64 | 1024x1024 | 14.591 ms | 49.06 | 1.15 | 63% | ok |
| accel | lu.n2048@host | f64 | 2048x2048 | 108.401 ms | 52.83 | 0.62 | 68% | ok |
| accel | cholesky.n256@host | f64 | 256x256 | 0.137 ms | 40.96 | 7.68 | 52% | ok |
| accel | cholesky.n512@host | f64 | 512x512 | 0.982 ms | 45.54 | 4.27 | 58% | ok |
| accel | cholesky.n1024@host | f64 | 1024x1024 | 6.420 ms | 55.75 | 2.61 | 71% | ok |
| accel | cholesky.n2048@host | f64 | 2048x2048 | 44.895 ms | 63.78 | 1.49 | 82% | ok |

\* working set fits in the last-level cache: a cache rate, shown as a % of the DRAM roofline.

