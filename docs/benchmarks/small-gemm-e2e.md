# Small GEMM as an application runs it: one 128 × 1024 × 128 product, and three

An application that computes C(128 × 128) = A(128 × 1024) · B(1024 × 128) starts, does the product, and uses C. Nothing warms up first. This page measures exactly that, on every engine of three machines:

- **One process per measurement.** It builds its inputs in host memory, then the clock starts. Nothing runs before the first product.
- **One product, or three back to back.** The three are different products, each with its own A, B and C. Comparing the two shows how much of one product's cost is setup: the runtime starting, the library's first call, the kernel's preparation. It also shows how much of that setup three products share.
- **Everything is in the time.** On a GPU or the NPU:
  - the runtime's start;
  - allocating A, B and C in device memory;
  - uploading A and B;
  - the compute;
  - draining C back to host memory.

  On a CPU, the product into the application's C.
- **20 processes of each kind per engine,** interleaved, the medians below. Every result was checked against a double-precision product after the clock stopped. All 500 processes passed.

The product is `float` and 33.6 MFLOP, with 1 MiB of inputs. Measured on 2027-01-01, MTL5 main at f04188db.

## The answer

Milliseconds, median over 20 processes, everything included:

| Machine | Engine | One product | Three products | Three against one | Products 2 and 3, each |
|---|---|---:|---:|---:|---:|
| **i7-12700K** | **OpenBLAS** | **0.19** | **0.32** | 1.7× | 0.09, 0.07 |
| | MTL5 | 1.59 | 2.36 | 1.5× | 0.38, 0.39 |
| | MKL | 6.90 | 6.15 | 0.9× | 0.20, 0.18 |
| **Jetson Orin Nano** | **OpenBLAS** | **1.03** | **2.08** | 2.0× | 0.55, 0.51 |
| | MTL5 | 11.2 | 14.7 | 1.3× | 1.67, 1.66 |
| | GPU (CUDA), device memory | 160.8 | 163.7 | 1.02× | 1.45, 0.82 |
| | GPU (CUDA), shared memory | 161.2 | 166.1 | 1.03× | 2.12, 1.77 |
| **IQ8275** | **OpenBLAS** | **0.70** | **1.52** | 2.2× | 0.44, 0.42 |
| | MTL5 | 2.88 | 5.73 | 2.0× | 1.40, 1.41 |
| | GPU (Vulkan), device memory | 66.9 | 73.6 | 1.10× | 1.99, 1.97 |
| | GPU (Vulkan), shared memory | 66.3 | 71.0 | 1.07× | 1.87, 1.79 |
| | NPU (FP16), three runs | 334.4 | 337.7 | 1.01× | 0.46, 0.40 |
| | NPU (FP16), three products in one graph | | 347.1 | | |

- **With nothing warmed up, the CPU with OpenBLAS is the fastest engine on every machine,** for one product and for three.
- **An accelerator's setup is 60 to 340 ms, and the product itself is 1 to 2 ms.** So one product on the Jetson's GPU takes 161 ms where its CPU takes 1. Three products cost 2% more than one there, and 10% more on the Adreno. For this size a GPU never catches up: its later products, transfers included, take 0.8 to 1.5 ms on the Jetson and 2 ms on the Adreno, against OpenBLAS's 0.5 and 0.4.
- **On a CPU the setup is the library's first call.** Three products cost 1.3 to 2.2 times one, not 3:
  - **OpenBLAS** pays least: 0.15 ms for the i7's first product against 0.07 to 0.09 for the next.
  - **MTL5** pays about 1.2 ms on its first product on the i7, 1.5 on the IQ8275 and 10 on the Jetson. After that, its products take 0.38 ms on the i7 against OpenBLAS's 0.08.
  - **MKL** pays about 5.6 ms on its first call, so one product or three take about as long.

## What the setup is

Per product, median ms. "Start" is the runtime's start, at the first device allocation, or onnxruntime's import and the QNN provider's registration for the NPU.

**Jetson Orin Nano, GPU, device memory**

| | start | allocate A, B, C | upload A, B | compute | drain C |
|---|---:|---:|---:|---:|---:|
| product 1 | 69.6 | 0.42 | 0.79 | 89.9 | 0.13 |
| product 2 | | 0.66 | 0.41 | 0.27 | 0.10 |
| product 3 | | 0.16 | 0.39 | 0.22 | 0.05 |

- **Start, 70 ms:** the first allocation, which creates the CUDA context.
- **The first product's compute, 90 ms:** the first `mult`, which also starts cuBLAS. The product itself is the 0.22 to 0.27 ms of the later ones.
- **Shared memory** costs the same setup. Its allocation (0.8 to 1.0 ms) and its host copies are slower than device memory's.

**IQ8275, GPU (Adreno 623), device memory**

| | start | allocate A, B, C | upload A, B | compute | drain C |
|---|---:|---:|---:|---:|---:|
| product 1 | 58.0 | 0.74 | 0.10 | 6.80 | 0.05 |
| product 2 | | 0.70 | 0.10 | 1.15 | 0.04 |
| product 3 | | 0.69 | 0.10 | 1.10 | 0.05 |

- **Start, 58 ms:** the first allocation, which creates the Vulkan instance and device.
- **The first product's compute, 6.8 ms:** the first `mult`, which also prepares the shader.
- **Allocation costs 0.7 ms a product,** a third of a later product's time. An application should allocate its buffers once.
- **The later products compute in 1.1 ms.** That is faster than the 2.3 ms the same product took in a loop of repeated calls, which is not explained. Either way the shader runs this product on only 2 workgroups (issue 1222).

**IQ8275, NPU (onnxruntime-qnn, HTP, FP16)**

| | start | create the session | run 1 | run 2 | run 3 |
|---|---:|---:|---:|---:|---:|
| one MatMul, three runs | 53.6 | 280.7 | 1.74 | 0.46 | 0.40 |
| three MatMuls in one graph, one run | 52.5 | 292.4 | 2.21 | | |

- **The session is the NPU's setup:** about 281 ms to prepare the graph for the HTP. A graph of three products takes 12 ms more to prepare, and its one run takes 2.2 ms against 2.6 for three runs.
- **Precision:** it computes in FP16, with a relative error of 4e-4 against 1.3e-6 or better for the `float` engines.

## The CPUs

| Machine | Engine | Product 1 | Product 2 | Product 3 |
|---|---|---:|---:|---:|
| i7-12700K | OpenBLAS | 0.15 | 0.09 | 0.07 |
| i7-12700K | MTL5 | 1.59 | 0.38 | 0.39 |
| i7-12700K | MKL | 5.76 | 0.20 | 0.18 |
| Jetson Orin Nano | OpenBLAS | 1.02 | 0.55 | 0.51 |
| Jetson Orin Nano | MTL5 | 11.3 | 1.67 | 1.66 |
| IQ8275 | OpenBLAS | 0.65 | 0.44 | 0.42 |
| IQ8275 | MTL5 | 2.92 | 1.40 | 1.41 |

- **MTL5's first product includes starting its thread pool** and allocating its GEMM workspace.
- **Its later products are 3 to 5 times slower than OpenBLAS's** on this shape: 0.38 against 0.08 ms on the i7, 1.67 against 0.53 on the Jetson, 1.40 against 0.43 on the IQ8275. In a loop of repeated calls the i7's gap was 1.5 times, so much of the difference here comes from the process being cold: the pool's threads and the caches have just started. Issue 1224 covers the IQ8275's thread scaling.
- **MTL5's i7 processes have a long tail:** the 90th percentile of one product is 15 ms against a median of 1.6. The tail remained even though each i7 process waits until other processes use less than 30% CPU, and a disturbed run is repeated (12 were).

## What was measured

| Machine | Engines | Settings |
|---|---|---|
| i7-12700K, Linux | CPU: OpenBLAS, MKL 2026.1 (GNU threading layer), MTL5 native-fast | 8 threads on the P-cores (CPUs 0, 2, …, 14); each process gated on other processes below 30% CPU |
| Jetson Orin Nano (6 × A78AE, Orin GPU), JetPack 6.2.1, CUDA 12.6 | CPU: OpenBLAS, MTL5 native-fast; GPU: MTL5's CUDA backend (cuBLAS) | 6 threads on CPUs 0–5; power mode 25 W, clocks not locked |
| Arduino Ventuno Q, IQ8275 (4 × A78C, 4 × A55, Adreno 623, Hexagon NPU), Ubuntu 24.04 | CPU: OpenBLAS, MTL5 native-fast; GPU: MTL5's Vulkan backend on Mesa Turnip 25.2.8; NPU: onnxruntime-qnn 2.5.0, HTP, burst, FP16 | 4 threads on the A78C cores (CPUs 0–3) |

- **The harness** is `benchmarks/data/small-gemm-e2e/harness/gemm_cold.cpp`, one source for every machine. It is built against MTL5 with `MTL5_NATIVE_FAST_GEMM`, Highway and `MTL5_NATIVE_ARCH`, in Release. OpenBLAS and MKL are called through `cblas_sgemm`. On a device it uses the backend's `mult` and `copy`, synchronous, as an application would. The NPU's is `harness/npu/run_npu_cold.py`.
- **The device buffers** are allocated per product, and kept until the process ends. C is drained into the application's host buffer, which also receives the CPU engines' result.
- **Not in the time:** building the inputs, loading the program and its shared libraries, and the check after the clock stops.
- **The NPU** runs through onnxruntime: each `run()` copies the inputs in, computes, and returns C. "Three products in one graph" is one model with three independent MatMul nodes, run once.
- **The IQ8275's MTL5 build gets the baseline Arm ISA:** GCC 13's `-march=native` under-detects that CPU, and the build warns. A build with the flags the warning suggests ran the product at the same speed.
- **An earlier version of this page** timed repeated calls after a warm-up. Issues 1222, 1223 and 1224 came out of that session. Its harness and data are in this directory's history (commit 324392c9).

## Reproducing it

The harness, the session script and every raw result are in `benchmarks/data/small-gemm-e2e/`. Its README explains the files.

```bash
# next to an MTL5 checkout; add -DMTL5_WITH_CUDA=ON or -DMTL5_WITH_VULKAN=ON for a device
cmake -S harness -B build -DMTL5_SRC=/path/to/mtl5 -DMTL5_NATIVE_FAST_GEMM=ON -DMTL5_WITH_HIGHWAY=ON \
      -DMTL5_NATIVE_ARCH=ON -DGEMM_E2E_CBLAS_LIB=openblas -DGEMM_E2E_CBLAS_NAME=openblas
cmake --build build -j4
./build/gemm_cold --engine device --n 3              # one process: mtl5, cblas, device or shared
harness/run_cold.sh 6 0-5 20 "mtl5:build cblas:build device:build shared:build"   # a session
python3 harness/cold_page.py <session directory>     # the medians and ranges above
```
