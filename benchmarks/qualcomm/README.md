# Qualcomm reference runs (issue 1022)

What Qualcomm's own software reaches on the board that our Vulkan backend runs
on: an Arduino Ventuno Q, Qualcomm QCS8300 (Adreno 623 GPU, Hexagon NPU, four
Cortex-A78C and four Cortex-A55 cores). The workload is one float32 product,
C = A B with A and B n x n, the operation `sgemm.comp` computes.

## The scripts

- **`make_matmul_models.py`** writes `matmul_<n>.onnx`, a model of one
  MatMul, for each n (default 1024, 2048, 4096). It needs the `onnx` package,
  so run it anywhere and copy the files to the board.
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
