# Small GEMM end to end: 128 × 1024 × 128 on the i7, the Jetson and the IQ8275

How long does one product C(128 × 128) = A(128 × 1024) · B(1024 × 128) take, and three of them back to back, on each engine of three machines? The answer is given two ways:

- **Resident:** A, B and C are already in the engine's own memory, and C stays there. This is the one-to-one comparison with a CPU, whose operands are always in its own memory.
- **End to end:** A and B start in host memory, and C must end there. This includes setting up the inputs on the device, the compute, and draining C back to host memory.

The product is `float` and costs 33.6 MFLOP, reading 1 MiB of inputs and writing 64 KiB. At this size the fixed costs of an accelerator (launch, synchronization, transfers) are as large as the arithmetic, so the time per call matters more than the peak rate. Measured on 2027-01-01, MTL5 main at f04188db.

## The answer

Medians, in µs, from three rounds of 300 calls each (ranges and every other row are in the tables below):

| | i7-12700K | Jetson Orin Nano | IQ8275 |
|---|---:|---:|---:|
| **Resident, one product** | **35** (MKL) | **229** (GPU) · 443 (CPU) | **346** (CPU) · 2,301 (GPU) |
| **Resident, three products** | **107** (MKL) | **317** (GPU, 3 streams) · 1,389 (CPU) | **1,099** (CPU) · 3,571 (GPU, 1 stream) |
| **End to end, one product** | = resident | **443** (CPU) · 470 (GPU, pinned) | **346** (CPU) · 380 (NPU, FP16) · 2,489 (GPU) |
| **End to end, three products** | = resident | **294** (GPU, pinned, 3 streams) · 1,389 (CPU) | **781** (NPU, FP16, one graph) · 1,099 (CPU) · 4,409 (GPU) |

- **The i7's CPU is faster than every engine of the two boards on every row:** 6.5 to 10 times for one product, and about 3 times for three, where the Jetson's GPU overlaps its work (107 µs against 294 and 317). MKL runs the product at 964 GFLOP/s on 8 P-cores.
- **On the Jetson, the GPU pays off once its operands are resident, or once several products overlap.** Resident, one product on the GPU is 1.9 times faster than OpenBLAS on the 6 CPU cores. From host memory, one product is a tie: 470 µs against 443. Three products on three CUDA streams with pinned host memory take 294 µs, 4.7 times faster than the CPU.
- **On the IQ8275, the CPU wins one product and the NPU wins three.** The NPU's 781 µs includes the transfers and runs in FP16, with a relative error of 4e-4. The Adreno GPU is the slowest engine here by a factor of 3 to 7, because MTL5's `sgemm` fills only 2 workgroups for this result (issue 1222).
- **The first product in a process is expensive on an accelerator:** about 159 ms on the Jetson (CUDA context and cuBLAS), 7.8 ms on the Adreno (Vulkan start-up), and 286 ms to create the NPU's session, plus 1.7 ms for its first run. Each engine's steady state assumes that cost is paid once.

## What was measured

| Machine | Engines | Settings |
|---|---|---|
| i7-12700K, Linux | CPU: MKL 2026.1, OpenBLAS, MTL5 native-fast | 8 threads pinned to the P-cores (CPUs 0, 2, …, 14); each session gated on other processes below 30% CPU |
| Jetson Orin Nano (6 × A78AE, Orin GPU), JetPack 6.2.1, CUDA 12.6 | CPU: OpenBLAS, MTL5 native-fast; GPU: MTL5's CUDA backend (cuBLAS) | 6 threads on CPUs 0–5; power mode 25 W, clocks not locked |
| Arduino Ventuno Q, IQ8275 (4 × A78C, 4 × A55, Adreno 623, Hexagon NPU), Ubuntu 24.04 | CPU: OpenBLAS, MTL5 native-fast; GPU: MTL5's Vulkan backend on Mesa Turnip 25.2.8; NPU: onnxruntime-qnn 2.5.0, HTP, burst, FP16 | 4 threads on the A78C cores (CPUs 0–3); hottest zone 38.8 °C |

- **One harness on all three machines:** `benchmarks/data/small-gemm-e2e/harness/gemm_e2e.cpp`, built against MTL5 with `MTL5_NATIVE_FAST_GEMM`, Highway and `MTL5_NATIVE_ARCH`, in Release. OpenBLAS and MKL are called through `cblas_sgemm`. MTL5 on a device runs through the backend's `mult`, `copy` and `device::stream`, as an application would.
- **Timing:** wall time (`steady_clock`) around calls that return with their work done, so launches, submissions and synchronization are included. Each row runs at least 0.3 s of untimed calls first, so that the CPU's and GPU's clocks have ramped up, then 300 timed calls. Each engine runs in a fresh process, three rounds per machine. A table's median is the median of the three rounds' medians.
- **Checked:** every result is compared with a double-precision product on the host. The largest relative error was below 1.4e-6 for every `float` engine, and 4.4e-4 for the NPU's FP16.
- **The NPU** runs through onnxruntime: one `session.run()` copies the inputs in, computes, and returns C in host memory. Its resident case was not measured: that needs onnxruntime's I/O binding to device buffers. "Three products in one graph" is one model with three independent MatMul nodes, run once.
- **The i7's integrated GPU** was not measured: the machine has no Vulkan development packages.

**The cases, for a device:**

| Case | What is timed |
|---|---|
| resident, one product | `mult(A, B, C)` on operands in device memory (or shared memory), synchronous |
| resident, three products | three `mult` calls: each synchronous, all on one stream with one `wait()`, or (CUDA) each on its own stream |
| upload | `copy` of A and B from host memory into device memory |
| drain | `copy` of C from device memory into host memory |
| end to end | upload, `mult`, drain, with the device buffers allocated once |
| end to end + allocation | the same, with A, B and C allocated and freed in the call |
| shared memory | the host copies A and B into shared (managed) memory, the GPU computes in place, and the host copies C out |
| three products end to end | each synchronous; on one stream with one `wait()`; or (CUDA) one stream each, so that the uploads of one product overlap the compute of another |

On a CPU there is nothing to upload or drain: A, B and C are in host memory from the start, so its "end to end" is its resident time. "alloc C + compute" adds allocating C in the call.

## i7-12700K

| Engine | Case | Median (µs) | Rounds' range (µs) | GFLOP/s |
|---|---|---:|---:|---:|
| MKL | one product | 34.8 | 34.7–35.1 | 964.2 |
| MKL | alloc C + one product | 36.8 | 36.5–37.0 | 911.8 |
| MKL | three products | 106.8 | 106.1–108.3 | 942.5 |
| MKL | first product in a process | 4,271.9 | 4,190.8–8,073.1 | |
| OpenBLAS | one product | 45.7 | 45.6–45.9 | 734.2 |
| OpenBLAS | alloc C + one product | 48.7 | 48.7–50.8 | 689.0 |
| OpenBLAS | three products | 139.5 | 138.2–139.7 | 721.6 |
| OpenBLAS | first product in a process | 141.7 | 141.0–158.5 | |
| MTL5 native-fast | one product | 69.0 | 66.1–71.7 | 486.3 |
| MTL5 native-fast | alloc C + one product | 76.1 | 68.1–86.6 | 440.9 |
| MTL5 native-fast | three products | 190.2 | 187.9–190.7 | 529.2 |
| MTL5 native-fast | first product in a process | 1,535.3 | 1,490.3–13,657.0 | |

- **MTL5 is at 0.50 of MKL and 0.66 of OpenBLAS** on this shape. At 1024 and 2048 in double precision it is within 5 to 6% of OpenBLAS ([i7-12700K](i7-12700k.md)), so the gap is this small shape's.
- **MKL's first product in a process costs 4 to 8 ms,** against 0.14 ms for OpenBLAS and 1.5 ms for MTL5.
- **MKL with the GNU threading layer** (`MKL_THREADING_LAYER=GNU`): the binary does not link Intel's OpenMP runtime, and `mkl_rt`'s default layer needs it. The first session's MKL processes failed to load for that reason. Its MKL rounds were re-run alone through the same CPU gate.

## Jetson Orin Nano

| Engine | Case | Median (µs) | Rounds' range (µs) | GFLOP/s |
|---|---|---:|---:|---:|
| GPU, device memory | resident, one product | 234.0 | 229.4–238.1 | 143.4 |
| GPU, device memory | resident, three products, each synchronous | 733.6 | 726.6–756.8 | 137.2 |
| GPU, device memory | resident, three products, one stream | 453.7 | 450.4–459.7 | 221.9 |
| GPU, device memory | resident, three products, three streams | 316.6 | 315.8–319.9 | 318.0 |
| GPU, shared memory | resident, one product | 228.9 | 224.5–232.5 | 146.6 |
| GPU, shared memory | resident, three products, one stream | 582.7 | 575.0–583.4 | 172.8 |
| GPU, shared memory | resident, three products, three streams | 499.5 | 488.3–507.0 | 201.5 |
| GPU, pinned host memory | upload A, B | 190.2 | 189.5–199.3 | |
| GPU, pinned host memory | compute | 242.3 | 241.7–243.5 | 138.5 |
| GPU, pinned host memory | drain C | 25.9 | 25.7–25.9 | |
| GPU, pinned host memory | end to end, one product | 469.8 | 459.4–475.4 | 71.4 |
| GPU, pinned host memory | end to end + allocation | 1,056.8 | 1,049.2–1,062.6 | 31.8 |
| GPU, pinned host memory | three products, each synchronous | 1,470.1 | 1,466.0–1,561.1 | 68.5 |
| GPU, pinned host memory | three products, one stream | 832.2 | 829.6–833.5 | 121.0 |
| GPU, pinned host memory | three products, three streams | 294.4 | 292.9–336.8 | 341.9 |
| GPU, pageable host memory | upload A, B | 313.1 | 308.0–314.2 | |
| GPU, pageable host memory | drain C | 37.6 | 36.6–37.7 | |
| GPU, pageable host memory | end to end, one product | 584.8 | 581.3–585.2 | 57.4 |
| GPU, pageable host memory | end to end + allocation | 1,189.0 | 1,180.1–1,212.5 | 28.2 |
| GPU, pageable host memory | three products, each synchronous | 1,818.3 | 1,804.1–1,869.3 | 55.4 |
| GPU, pageable host memory | three products, one stream | 1,491.9 | 1,490.2–1,500.3 | 67.5 |
| GPU, pageable host memory | three products, three streams | 1,575.9 | 1,568.0–1,579.7 | 63.9 |
| GPU, shared memory | host writes A, B | 472.5 | 468.3–476.7 | |
| GPU, shared memory | compute | 343.8 | 339.9–365.4 | 97.6 |
| GPU, shared memory | host reads C | 103.5 | 102.8–106.0 | |
| GPU, shared memory | end to end, one product | 909.5 | 908.0–911.0 | 36.9 |
| GPU, shared memory | three products, one stream | 2,507.0 | 2,471.5–2,513.2 | 40.2 |
| GPU | allocate A, B, C in device memory | 541.0 | 537.5–549.5 | |
| GPU | first product in a process | 158,592.0 | 155,731.8–165,282.9 | |
| OpenBLAS, 6 cores | one product | 442.6 | 442.2–442.9 | 75.8 |
| OpenBLAS, 6 cores | three products | 1,389.2 | 1,383.7–1,391.6 | 72.5 |
| MTL5 native-fast, 6 cores | one product | 551.6 | 551.4–552.0 | 60.8 |
| MTL5 native-fast, 6 cores | three products | 1,723.5 | 1,705.6–1,723.6 | 58.4 |

- **One synchronous product is mostly waiting.** Three resident products take 734 µs one at a time, 454 on one stream, and 317 on three streams. So a product costs well under the 234 µs of a synchronous call: most of that is the launch and the wait for the GPU, which only overlap hides. (These are wall times; the kernel's own time would need CUDA events.)
- **Pinned host memory matters for the transfers.** It makes the upload 1.6 times faster than from pageable memory, and it is the only case where copies on separate streams overlap: three products on three streams take 294 µs pinned against 1,576 pageable.
- **Three streams with pinned transfers ran slightly faster than three resident products on three streams** (294 against 317 µs) in all three rounds. This is not explained here. The GPU's clock is not locked, and the two cases keep the GPU busy in different patterns.
- **Shared (managed) memory is the slowest route from the host.** The host writes into it at about 2 GB/s (1 MiB in 473 µs), and the GPU's compute on it is slower too (344 against 242 µs). Resident, it matches device memory for one product.
- **The CPU:** MTL5 is at 0.80 of OpenBLAS on this shape.

## IQ8275 (Arduino Ventuno Q)

| Engine | Case | Median (µs) | Rounds' range (µs) | GFLOP/s |
|---|---|---:|---:|---:|
| OpenBLAS, 4 × A78C | one product | 346.4 | 344.3–347.0 | 96.9 |
| OpenBLAS, 4 × A78C | three products | 1,099.4 | 1,099.4–1,104.1 | 91.6 |
| OpenBLAS, 4 × A78C | first product in a process | 605.3 | 603.9–693.5 | |
| MTL5 native-fast, 4 × A78C | one product | 923.1 | 479.1–924.1 | 36.3 |
| MTL5 native-fast, 4 × A78C | three products | 2,833.2 | 1,509.6–2,839.3 | 35.5 |
| NPU, FP16 | end to end, one product (one `run`) | 379.5 | 378.5–385.4 | 88.4 |
| NPU, FP16 | three products, three runs | 996.1 | 995.5–996.9 | 101.1 |
| NPU, FP16 | three products in one graph, one run | 780.5 | 775.4–788.0 | 129.0 |
| NPU, FP16 | create the session, one product | 286,087.8 | 282,149.6–287,904.5 | |
| NPU, FP16 | first run | 1,706.1 | 1,699.2–1,713.9 | |
| GPU, device memory | resident, one product | 2,309.3 | 2,277.5–2,337.8 | 14.5 |
| GPU, device memory | resident, three products, each synchronous | 6,945.3 | 6,804.8–6,987.7 | 14.5 |
| GPU, device memory | resident, three products, one stream | 3,570.9 | 3,553.1–3,946.5 | 28.2 |
| GPU, shared memory | resident, one product | 2,301.1 | 2,297.2–2,303.5 | 14.6 |
| GPU, shared memory | resident, three products, one stream | 3,607.9 | 3,600.5–3,893.0 | 27.9 |
| GPU, device memory | upload A, B | 54.5 | 54.1–54.5 | |
| GPU, device memory | drain C | 36.2 | 35.1–39.0 | |
| GPU, device memory | end to end, one product | 2,489.2 | 2,452.7–2,533.0 | 13.5 |
| GPU, device memory | end to end + allocation | 6,009.3 | 5,945.6–6,344.7 | 5.6 |
| GPU, device memory | three products, each synchronous | 7,505.2 | 7,419.2–7,571.3 | 13.4 |
| GPU, device memory | three products, one stream | 17,213.4 | 16,639.9–17,301.4 | 5.8 |
| GPU, device memory | three products, one stream, drains after the wait | 9,908.8 | 9,818.8–10,074.0 | 10.2 |
| GPU, shared memory | host writes A, B | 70.2 | 64.3–72.3 | |
| GPU, shared memory | host reads C | 1.8 | 1.8–1.8 | |
| GPU, shared memory | end to end, one product | 2,494.7 | 2,490.6–2,500.0 | 13.5 |
| GPU, shared memory | three products, one stream | 4,408.5 | 4,136.6–4,452.6 | 22.8 |
| GPU | allocate A, B, C in device memory | 2,055.7 | 2,053.7–2,059.0 | |
| GPU | first product in a process | 7,797.0 | 7,723.2–7,896.1 | |

- **The transfers are cheap and the kernel is not.** The Adreno shares the CPU's memory and the backend maps it, so the upload of 1 MiB takes 55 µs and the drain 36. The compute takes 2.3 ms at 14.5 GFLOP/s, against 64 to 66 GFLOP/s for `sgemm` at n = 1024. A 128 × 128 result is 2 of `sgemm.comp`'s 64 × 128 tiles, so the product runs on 2 workgroups, each looping over all of k = 1024, and the rest of the GPU is idle: **issue 1222**.
- **Uploads on a stream cost about 1 ms each.** Three products with their uploads on one stream take 9.9 ms even with the drains after the wait, and 17.2 ms with them inside, against 7.5 ms done synchronously. Off a stream the backend copies straight into the mapped buffer. On a stream it allocates a staging buffer for every copy: **issue 1223**. With the operands resident, a stream does help: three products in 3.6 ms, against 6.9 ms synchronously.
- **Allocating is slow here:** three buffers take 2 ms, so an application should allocate its device buffers once.
- **MTL5's CPU kernel is at 0.38 of OpenBLAS on 4 A78C cores, and bimodal.** One of the three processes ran at 479 µs, the other two at 923. In ten more processes per setting it took 1,590 µs on 1 core, 815 on 2 and 832 to 931 on 4, so 4 threads are no faster than 2: **issue 1224**.
- **The NPU** is the fastest engine for three products, especially as one graph: one call instead of three. It computes in FP16, so its result differs from the `float` engines' by a relative 4e-4.

## Reproducing it

The harness, the scripts and every raw output are in `benchmarks/data/small-gemm-e2e/`. Its README explains the files.

```bash
# next to an MTL5 checkout; add -DMTL5_WITH_CUDA=ON or -DMTL5_WITH_VULKAN=ON for a device
cmake -S harness -B build -DMTL5_SRC=/path/to/mtl5 -DMTL5_NATIVE_FAST_GEMM=ON -DMTL5_WITH_HIGHWAY=ON \
      -DMTL5_NATIVE_ARCH=ON -DGEMM_E2E_CBLAS_LIB=openblas -DGEMM_E2E_CBLAS_NAME=openblas
cmake --build build -j4
MTL5_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 ./build/gemm_e2e --only device   # or host, cblas
python3 harness/tables.py <results directory>                              # the tables above
```
