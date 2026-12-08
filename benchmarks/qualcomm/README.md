# Qualcomm reference runs (issue 1022)

What Qualcomm's own software reaches on the board that our Vulkan backend runs
on: an Arduino Ventuno Q, Qualcomm QCS8300 (Adreno 623 GPU, Hexagon NPU, four
Cortex-A78C and four Cortex-A55 cores). The workload is one float32 product,
C = A B with A and B n x n, the operation `sgemm.comp` computes.

## The scripts

- **`make_matmul_models.py`** writes `matmul_<n>.onnx`, a model of one
  MatMul, for each n (default 1024, 2048, 4096). It needs the `onnx` package,
  so run it anywhere and copy the files to the board.
  With `--weight-b`, it writes `matmul_weight_<n>.onnx` instead, where B is a
  weight held in the model (standard normal, seed 1) and A the only input: the
  shape of a neural network's layer.
- **`run_qnn_matmul.py`** runs them through Qualcomm's QNN, on the board,
  with onnxruntime's QNN execution provider (`onnxruntime-qnn`). It prints
  each call's time, with the inputs in and the output out, GFLOP/s, and the
  error against NumPy's float32 product: the largest absolute error over all
  entries divided by the largest magnitude of the product. That is a
  normwise measure; a single small entry can be off by more.

```bash
python3 make_matmul_models.py --out models            # on any machine with onnx
# on the board, in a venv with onnxruntime and onnxruntime-qnn:
python3 run_qnn_matmul.py --backend htp --models models
python3 run_qnn_matmul.py --backend gpu --models models
```

It takes Qualcomm's QNN libraries from `/usr/lib` (`--lib-dir`), where the
board's Ubuntu image has the QAIRT runtime, else the ones `onnxruntime-qnn`
bundles.

- **`run_aihub_matmul.py`** runs them on Qualcomm AI Hub's hosted Arduino
  VENTUNO Q, which runs Qualcomm's own software stack, GPU driver included.
  For each compute unit (`--units gpu npu`) and size, AI Hub compiles the
  model with Qualcomm's toolchain (`--runtime`, default `qnn_dlc`), then
  profiles it on the device over 100 runs, with inputs it generates. For the
  sizes in `--check` (default 1024), it also uploads one random A (and B) and
  compares the device's product with NumPy's. It needs the `qai-hub` package
  and an API token (`qai-hub configure --api_token ...`), and it uploads the
  models: the graph only, or with `--weight-b` the n x n weight too.

```bash
python3 make_matmul_models.py --out models
python3 make_matmul_models.py --out models --weight-b 1024 2048
python3 run_aihub_matmul.py --models models --units gpu npu
python3 run_aihub_matmul.py --models models --units gpu npu --weight-b -- 1024 2048
```

## Results on the board (2026-12-07)

Arduino's Ubuntu 24.04 image, kernel 6.8.0-1089-qcom, `onnxruntime` 1.31.1
with `onnxruntime-qnn` 2.5.0.

| n | QNN on the NPU (HTP, FP16, burst) | max abs error / max abs C |
|---|---:|---:|
| 1024 | 2.4 ms, 902 GFLOP/s | 5e-4 |
| 2048 | 12.4 ms, 1387 GFLOP/s | 4e-4 |
| 4096 | 84.8 ms, 1621 GFLOP/s | 4e-4 |

- **The NPU computes in FP16.** These are a ceiling for the SoC, not a float32
  `sgemm` to match: the errors are about a thousand times float32's.
- **QNN's GPU backend does not start** on this image
  (`QNN_BACKEND_ERROR_CANNOT_INITIALIZE`). It runs over Qualcomm's own Adreno
  driver, which needs the KGSL kernel driver. The image has the upstream `msm`
  driver and Mesa instead, the stack our Vulkan backend uses (Turnip). A
  Qualcomm reference for the GPU has to come from elsewhere, such as Qualcomm
  AI Hub's hosted devices.
- **For comparison,** on the same board: `sgemm.comp` through `mult` reaches
  64 to 66 GFLOP/s in float32 at n = 1024 and 2048
  (`docs/architecture/vulkan-backend.md`), and onnxruntime's CPU provider
  about 112 at n = 4096. The board's release notes give the Adreno 623 as
  "1.3 TOPS FP32"; a shader of independent multiply-adds measured about
  300 GFLOP/s on it.

## Results on Qualcomm AI Hub (2026-12-08)

AI Hub's hosted Arduino VENTUNO Q (QCS8275), `qai-hub` 0.59, models compiled
to QNN DLCs. The time is AI Hub's estimated inference time, the minimum over
100 profiling runs, with the inputs and output already in device memory; the
board's own times above include moving them.

| n | B | QNN on the GPU (FP32) | QNN on the NPU (FP16) |
|---|---|---:|---:|
| 1024 | input | 183 ms, 11.7 GFLOP/s, error 6e-7 | 1.97 ms, 1089 GFLOP/s, error 5e-4 |
| 2048 | input | 1616 ms, 10.6 GFLOP/s | 12.6 ms, 1367 GFLOP/s |
| 4096 | input | not run | 74.8 ms, 1839 GFLOP/s |
| 1024 | weight | 305 ms, 7.0 GFLOP/s, error 5e-7 | 1.49 ms, 1442 GFLOP/s, error 4e-4 |
| 2048 | weight | 2788 ms, 6.2 GFLOP/s | 9.33 ms, 1841 GFLOP/s |

The error is max |C - C_ref| / max |C_ref|, as above, checked at n = 1024.

- **The hosted board matches ours.** Its NPU times agree with the board's
  within what moving the data explains, so its GPU numbers stand for the
  board's Adreno 623 too.
- **Qualcomm's GPU path is far slower than `sgemm.comp` for this product:**
  6 to 12 GFLOP/s in FP32, against 64 to 77 for MTL5's shader on the same GPU
  under Mesa. The whole time is in the one MatMul layer. B as a weight, the
  shape of a neural network's layer, was slower still.
- **FP16 does not change that.** With `--profile-options "--qnn_options
  default_graph_gpu_precision=FLOAT16"`, n = 1024 took 150 ms (14 GFLOP/s,
  error 6e-4). As a compile option it was ignored.
- **TFLite does not put this MatMul on the GPU.** With `--runtime tflite`,
  its GPU delegate left the layer on the CPU: 19.5 ms, 110 GFLOP/s, about
  what onnxruntime's CPU provider reaches on our board.
- **So the level Qualcomm's software sets on this SoC is the NPU's,** about
  1.1 to 1.8 TFLOP/s in FP16. For an FP32 product on the GPU, Qualcomm's
  stack sets no bar above what `sgemm.comp` already reaches; the bar there is
  the GPU's own, about 300 GFLOP/s of multiply-adds.
