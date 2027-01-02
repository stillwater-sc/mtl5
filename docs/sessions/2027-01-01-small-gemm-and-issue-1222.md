# Session: the small GEMM end to end, its metrics, and the Vulkan split along k (issue 1222)

**Date:** 2027-01-01

## Objective

Measure one small product, C(128 × 128) = A(128 × 1024) · B(1024 × 128) in `float`, end to end on the i7-12700K, the Jetson Orin Nano and the IQ8275: setup, upload, compute and the drain of C, for one product and for three different ones back to back. Then act on what the study found, starting with the Vulkan backend's `sgemm` running the product on two workgroups (issue 1222).

## What was done

| PR / issue | Merged | What |
|---|---|---|
| #1225 | as `324392c9` | The benchmark page `docs/benchmarks/small-gemm-e2e.md`, its harness and raw data (docs-only) |
| #1227 | as `a694e310` | The page re-timed as an application runs the product: a fresh process, no warm-up (docs-only) |
| #1228 | as `565d3c59` | Throughput X, utilization U and efficiency E against each engine's peak, one table for one product and one for three; `peaks.txt` and the FMA shader `harness/peak.comp` (docs-only) |
| #1229 | as `f52b1291` | The NPU's fp16 peak taken as half its 40 INT8 TOPS (docs-only) |
| #1230 | as `376da558` | The Vulkan `sgemm` splits a product of few tiles along its inner index, and every synchronous wait polls its fence before it blocks |
| issues 1222, 1223, 1224 | filed, open | The Vulkan `sgemm` on 2 workgroups; an upload on a Vulkan stream costs about 1 ms; MTL5 on 4 A78C cores no faster than on 2 |
| issue 1226, branes-ai/synapse#106 | filed, open | Test cases for a ResNet node, a ViT node and LLM prefill and decode, in MTL5 and in Synapse |

- **The small GEMM study (#1225, #1227).**
  - OpenBLAS on the CPU is the fastest engine on every machine: 0.19 ms for one product on the i7, 1.0 on the Jetson and 0.70 on the IQ8275.
  - An accelerator's setup, 60 to 340 ms, dwarfs its 1 to 2 ms per product, so three products cost only 2 to 10% more than one.
  - The first version warmed each engine up. The user asked for application timing instead: no warm-up, a fresh process per run, three different products rather than one repeated.
- **The metrics (#1228, #1229).**
  - X in GFLOP/s, U as the time over one second, E as X over the engine's peak.
  - The peaks: the i7's 8 P-cores 1,201 fp32 GFLOP/s (measured FMA); the Jetson CPU 129 and GPU 1,880 (1024 CUDA cores at the 25 W cap's 918 MHz); the IQ8275's A78C cores 132; its Adreno 623 420, measured with an FMA shader; its NPU 20,000 fp16, half its 40 INT8 TOPS, as the user chose.
- **Issue 1222 (#1230).**
  - **The premise held only in part.** Splitting k halved the product's GPU time on the Adreno 623, 0.94 to 0.51 ms, but on its own saved no wall time. Turnip's blocking `vkWaitForFences` returned about 0.8 ms after the work finished (1.76 ms of waiting for 0.94 ms of work). It was bimodal: a tiny product took 0.09 ms at the 10th percentile and 0.94 at the 90th. The GPU clock also stayed at its 479 MHz minimum through the early runs.
  - **The decision.** Offered split-k alone, the poll alone, both, or re-scoping the issue, the user chose split-k with a bounded poll, the poll as a setting.
  - **The change.** Below 4 tiles of C, `sgemm.comp` built with `SPLIT` runs slices of k, at least 64 steps each, as layers of workgroups in one dispatch. A new `sgemm_sum.comp` adds the slices in order, through a scratch block the context keeps; allocating it per call cost 0.5 to 1.4 ms, more than the split saved. Every synchronous wait polls `vkGetFenceStatus` for up to 2 ms before it blocks (`mtl5_vulkan_set_fence_poll`, 0 to turn it off).
  - **The result,** median a call, four interleaved rounds of 300 calls:

    | | whole | split |
    |---|---:|---:|
    | fence polled (the default) | 1.25-1.41 ms | 0.67-1.01 ms |
    | blocking wait only | 1.84-2.06 ms | 0.81-2.5 ms |

    Against the issue's 2.3 ms, that is 2.3 to 3.4 times faster, short of the 4 times it asks for. Two slices were best; 4, 8 and 16 were no faster.
  - **The reviews.** The local CodeRabbit review found that the sum's grid could exceed `maxComputeWorkGroupCount` where the gemm's could not; such a product now runs whole. GitHub's review found that the last slice could fall short of the minimum steps; fewer slices are now tried until it does not.
  - **Tests.** Every Vulkan test target passes on lavapipe with gcc and clang, and on the Adreno board with gcc.

## Decisions

- **Application timing for application benchmarks:** no warm-up, a fresh process per run, setup in the time.
- **The NPU's fp16 peak** is half its INT8 TOPS, 20,000 GFLOP/s.
- **Issue 1222:** split-k plus a bounded fence poll, the poll a setting, on by default at 2 ms. The issue stays open, at the user's decision, for the fence wake-up latency and the GPU clock governor.

## Still open

- Issue 1222: the fence wake-up latency and the clock governor on the Adreno 623.
- Issue 1223: an upload on a Vulkan stream costs about 1 ms.
- Issue 1224: MTL5 on 4 of the IQ8275's A78C cores is no faster than on 2.
- Issue 1226: the workload test cases, next.
- A product on a stream is not split, so the three products on one stream do not gain from #1230.
