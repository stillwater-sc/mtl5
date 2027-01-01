# Small GEMM end to end (2027-01-01)

The data of [Small GEMM end to end](../../../docs/benchmarks/small-gemm-e2e.md): C(128 × 128) = A(128 × 1024) · B(1024 × 128) in `float`, one product and three, on the i7-12700K, the Jetson Orin Nano and the IQ8275. MTL5 main at f04188db.

- `harness/gemm_e2e.cpp`: the benchmark, one source for every machine. Host rows run always; `cblas_sgemm` rows when built with `GEMM_E2E_CBLAS_LIB`; device rows when MTL5's CUDA or Vulkan backend is linked. `--only host|cblas|device` runs one engine.
- `harness/CMakeLists.txt`: builds it against an MTL5 source tree (`-DMTL5_SRC=`).
- `harness/run_e2e.sh THREADS CPUS ROUNDS`: the boards' sessions, each engine in a fresh process, pinned with `taskset`. It runs the NPU script when `npu/mm1.onnx` exists.
- `harness/run_i7.sh`: the i7's session, gated on other processes below 30% CPU before and during it. A disturbed session is discarded and retried. `SPECS` picks the engines.
- `harness/npu/make_models.py` writes `mm1.onnx` (one MatMul) and `mm3.onnx` (three independent MatMuls). It needs the `onnx` package, which the board's venv lacks, so the models were made on the i7. `harness/npu/run_npu.py` runs them with onnxruntime-qnn on the HTP.
- `harness/tables.py DIR` prints a directory's rows as the page's tables (median over the rounds). `harness/summarize.py DIR` prints the same as plain text.

Each machine's directory holds `env.txt` and one file per engine and round (`-r1` to `-r3`):

| Prefix | Engine |
|---|---|
| `host` (i7: `host-ob`) | MTL5 native-fast on the CPU |
| `cblas` (i7: `cblas-ob`, `cblas-mkl`) | OpenBLAS, or MKL, through `cblas_sgemm` |
| `device` | MTL5's CUDA (Jetson) or Vulkan (IQ8275) backend |
| `npu` | the IQ8275's NPU through onnxruntime-qnn, FP16 |

`others.log` on the i7 is the CPU use of other processes, sampled during the session. `others-mkl.log` is the same for the MKL re-run, whose first attempt failed to load MKL's threading layer.
