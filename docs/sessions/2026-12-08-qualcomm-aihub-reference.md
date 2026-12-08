# Session: a Qualcomm AI Hub reference for the Adreno GPU (issue 1022)

**Date**: 2026-12-08 (continues `2026-12-07-vulkan-sgemm-and-qualcomm-reference.md`)
**Duration**: One PR, from the API token to the merge: #1081.
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **The open item:** the last session set a Qualcomm reference for the board's NPU but not for its GPU.
  - QNN's GPU backend needs Qualcomm's KGSL driver.
  - The board's image runs the upstream `msm` driver with Mesa.
- **The route:** Qualcomm AI Hub. Its hosted Arduino VENTUNO Q runs Qualcomm's own stack, GPU driver included.
- **The maintainer's decisions:**
  - **What may be uploaded:**
    - the graph-only MatMul models;
    - one pair of random inputs at n = 1024, for an error check;
    - after the first results, models with B as a fixed weight at n = 1024 and 2048 (4 and 16 MB).
  - **Setup:** the API token goes on the i7 with `qai-hub configure`. It was not pasted into the session.

## What was built (PR #1081)

- **`benchmarks/qualcomm/run_aihub_matmul.py`** drives AI Hub through the `qai_hub` Python API. For each compute unit and size it runs three jobs:
  1. a compile job (`--target_runtime qnn_dlc --compute_unit gpu|npu` by default);
  2. a profiled inference job on inputs AI Hub generates. Its time is the minimum of 100 runs, with the data already on the device.
  3. for the sizes in `--check`, an inference job on uploaded inputs, whose product is compared with NumPy's.
- **Its options:**
  - `--runtime` picks the target runtime.
  - `--compile-options` and `--profile-options` pass options to AI Hub.
  - `--weight-b` runs the fixed-weight models.
  - It needs no `onnx` package.
- **`make_matmul_models.py --weight-b`** writes `matmul_weight_<n>.onnx`. B is an initializer, standard normal from seed 1, and A is the only input.
- **The README** has the commands and the results.

## What it measured

AI Hub's hosted VENTUNO Q (QCS8275), `qai-hub` 0.59, QNN DLCs:

| n | B | QNN on the GPU (FP32) | QNN on the NPU (FP16) |
|---|---|---:|---:|
| 1024 | input | 183 ms, 11.7 GFLOP/s, error 6e-7 | 1.97 ms, 1089 GFLOP/s, error 5e-4 |
| 2048 | input | 1616 ms, 10.6 GFLOP/s | 12.6 ms, 1367 GFLOP/s |
| 4096 | input | not run | 74.8 ms, 1839 GFLOP/s |
| 1024 | weight | 305 ms, 7.0 GFLOP/s, error 5e-7 | 1.49 ms, 1442 GFLOP/s, error 4e-4 |
| 2048 | weight | 2788 ms, 6.2 GFLOP/s | 9.33 ms, 1841 GFLOP/s |

- **The hosted board matches ours.**
  - Its NPU times agree with our board's within what moving the data explains, since AI Hub's times leave that out.
  - So its GPU numbers stand for our Adreno 623 as well.
- **Qualcomm's GPU path runs this product at 6 to 12 GFLOP/s,** in true FP32. MTL5's `sgemm.comp` reaches 64 to 77 under Mesa on the same GPU.
  - All of the time is in the one MatMul layer.
  - B as a weight, the shape of a neural network layer, was slower still.
- **FP16 changed little:** 150 ms at n = 1024 (14 GFLOP/s). The precision option took effect only when it was given to the inference job. AI Hub ignored it at compile time.
- **TFLite left the MatMul on the CPU,** at 110 GFLOP/s, about what onnxruntime's CPU provider reaches on our board. Its GPU delegate did not take this MatMul.
- **The GPU at n = 4096 was not run.** At about 11 s per run, the 100 profiling runs would have taken too long.

## Review

- **CodeRabbit's local review of the first commit** found that the runner imported `make_matmul_models.py`, which needs `onnx`. It now has its own NumPy-only copy of the weight generator. A check confirmed that copy matches the model's initializer exactly.
- **Its GitHub review** found that `download_profile()` returns `{}` for a failed job, not `None`. The script would then stop with a `KeyError` instead of reporting the failure. Fixed, and the reply was answered.
- **Its local review of that fix** found that the help gave the FP16 example as a compile option, where AI Hub ignores it. The example moved to the profile options, and the printed tag now includes those options.
- **The last review:**
  - The included reviews were used up, so the final one was on demand, at $0.25. It found nothing.
  - CI passed on all checks.

## Findings worth keeping

- **A vendor's stack sets no bar for every operation.** Qualcomm's software is tuned for the NPU and for neural network layers. For a large FP32 product on the Adreno 623, MTL5's shader under Mesa is already 6 to 7 times faster than it. The bar for `sgemm.comp` is the GPU's own, about 300 GFLOP/s of independent multiply-adds.
- **Cross-check a hosted device before trusting it.** Running the NPU on AI Hub too, and matching it with our board, is what made the hosted GPU numbers count for our board.
- **AI Hub's runtimes can quietly use another engine.** TFLite put the "GPU" job on the CPU. Check the layer placement in the profile (`execution_detail[].compute_unit`), not only the job's name.
- **Options for a DLC take effect at different stages.** GPU precision is an inference option. As a compile option it was silently ignored, and the error, 6e-7 against 6e-4, showed it.

## Next

- **The second phase of LU,** in the order on the backend page:
  1. a new `sgemm` with shared memory or subgroups, aiming at the GPU's own ceiling rather than Qualcomm's numbers;
  2. a two-pass, coalesced `srowperm`;
  3. a faster `strsm.comp`.
- **Issue 1022:** Windows on Snapdragon X and Android remain, deferred until devices are available.
