# Session: self_attention, the bidirectional attention of vision encoders (issue 1148, part 3)

**Date:** 2026-12-26

## Objective

Issue 1148 asks for three vision-encoder operations, one PR each:
- `pixel_shuffle`, done in #1179 (see `2026-12-26-issue-1148-pixel-shuffle.md`);
- `add_rows`, done in #1181 (see `2026-12-26-issue-1148-add-rows.md`);
- bidirectional `self_attention`, this session, which resolves the issue.

The issue asked that the GPU kernels share the existing causal attention kernel rather than add a second one.

## What was done

| PR | Merged | What |
|---|---|---|
| #1183 | 2026-12-26 as `6c83cb36` | `self_attention(Q, K, V, head_dim, scale, O)` on the host and on all four GPU backends, with host and shared device tests and `mtl5_bench` entries. Issue 1148 closed with it |

- **What it computes.** `O(i, head h) = sum_j p_j V_j` with `p = softmax_j(scale · q_i · K_j)`, over every row of `K` and `V`: no causal mask and no cache. Query head `h` attends to KV head `h / (n_heads / n_kv)`, and `Q` may have other rows than `K` and `V`.
- **The numbers** follow llama.cpp's vision encoders without flash attention, as branes-ai/synapse computes them: float products, nothing rounded to binary16. On the host, the dot products, the softmax sum and the weighted sums accumulate in double for float.
- **The host op** is in `include/mtl/operation/self_attention.hpp`, included from `mtl.hpp`. It throws `std::invalid_argument` for mismatched shapes, a `head_dim` that doesn't divide the columns, an `n_kv` that doesn't divide `n_heads`, or no keys with queries present.
- **One kernel body, two entry points.** Each backend's causal attention kernel became a templated body:
  - `mtl5_attention_rows<KV>` on CUDA and HIP, with `mtl5_attention` and the new `mtl5_self_attention`;
  - `attention_rows<KV>` on Metal, with `sattention` and the new `sself_attention`;
  - `sattention.comp` built with `SELF` on Vulkan, profile kernel 21.
  - `K` and `V` are read by strides. The causal kernels read a cache's row and 1, the same elements as before. Rounding to binary16 happens only with a binary16 cache.
  - Operands are `dense2D<float>` in any orientation, with `head_dim` at most 256.
- **Aliasing.** An `O` over `Q`'s, `K`'s or `V`'s storage, an `O` that shows no storage, and an operand that shows none all go through a temporary. `O` = `Q` is also correct in place on the host, which copies each query head before writing its columns.
- **Long sums.** Each weighted sum of `V` adds a partial sum every 128 positions. The softmax's sum and the totals of the partial sums use Kahan's compensation, so causal attention's sums gained the same accuracy. A score whose products cancel remains a float dot product on the device; the header says such a score is outside the device's bound.
- **Benchmarks:** `elementwise/self_attention/{f64,f32}`, a ViT-B layer of 12 heads of 64, mapped in `coverage.txt`.

## Tests

| Where | Result |
|---|---|
| gcc and clang (x86) | `op_test_self_attention`: 30 assertions in 7 cases |
| Lavapipe | `vulkan_test_vulkan_self_attention`: 29 assertions in 4 cases. `vulkan_test_vulkan_attention` (42) and `vulkan_test_vulkan` (2128) pass |
| Apple M2 | `metal_test_metal_self_attention`: 29. `metal_test_metal_attention` (40) passes |
| Jetson Orin, CUDA 12.6 | `cuda_test_cuda_self_attention`: 29. `cuda_test_cuda_attention` (40) and `cuda_test_cuda_row_reduce` (295) pass |
| Adreno 623 (Turnip) | `vulkan_test_vulkan_self_attention`: 29. `vulkan_test_vulkan_attention` (42) passes |
| HIP | compiled in CI only; no AMD GPU ran it |

The cases cover a ViT-B layer (257 positions, 12 heads of 64), grouped heads, `head_dim` 1, 129 and 256, one key, mixed orientations, shared memory, an `O` over each operand, and the refusals. Three long-sum cases cover 65537 keys in a weighted sum, 524416 in a softmax's sum, and 2^20 + 1 across the partial sums' total.

**Mutations:**
- with the host alias guard disabled, 4 of 5 alias sections fail; `O` = `Q` passes, as it is correct in place;
- with a causal mask in the `SELF` shader, 12 of 26 device assertions fail;
- with the Vulkan alias guard removed, 3 device checks fail;
- without the partial sums, the 65537-key case fails on the host and on lavapipe (about 1 − 2^-10);
- without Kahan's compensation, the two other long-sum cases fail on lavapipe at 1 against 0.999877 and 0.999758 against 1, the values CodeRabbit predicted.

## Reviews and CI

**Moving the tests to the devices.** One test line declared two `const auto` variables whose types differ by orientation. gcc accepted it, Apple clang did not; it is now two declarations.

**Local CodeRabbit, before the first push.**
- **A long weighted sum** added one position at a time in float lost every term below half its ulp: 65537 keys gave 1 − 2^-10 for a `V` of ones. The host now sums in double and the kernels use partial sums of 128.
- **The test's error measure** let a later finite error replace a NaN. It now returns at the first NaN, tested in the first, a middle and the last output.

**GitHub CodeRabbit.**
- **The softmax's sum** kept the same loss per thread. Fixed with Kahan's compensation.
- **The total of the partial sums** lost blocks below half its ulp. Fixed with Kahan's compensation, kept by GLSL `precise`, Metal's safe math mode, and NVRTC/hipRTC without fast math.
- **Cancelling score products** on the device differ from the host's double dot product. Documented rather than fixed: compensating the score would take it off the path shared with causal attention. CodeRabbit accepted that trade-off.

The Kahan fix went out without a local CodeRabbit review first.

**The final review.** The GitHub app's allowance had dropped to one review an hour. A manual `@coderabbitai review` after the limit's wait went unanswered for an hour, so an on-demand review was bought at $1.50 once CI was green. Its summary covers the head with no actionable comments. CI was green on all four workflows.

## Still open

- **`pixel_shuffle`'s alias rule** (#1179) does not treat an output that shows no storage as possibly overlapping, as `add_rows` and `self_attention` do. No issue is filed.
- **Cancelling score products** on the device, documented as outside the bound.
- **HIP on a GPU,** as for every HIP kernel.
- **Next:** #1136, device streams, starting with CUDA and HIP on the Jetson.
