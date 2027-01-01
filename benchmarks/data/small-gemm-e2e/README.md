# Small GEMM as an application runs it (2027-01-01)

The data of [Small GEMM as an application runs it](../../../docs/benchmarks/small-gemm-e2e.md): C(128 × 128) = A(128 × 1024) · B(1024 × 128) in `float`, in a fresh process with nothing warmed up, one product and three different ones back to back, on the i7-12700K, the Jetson Orin Nano and the IQ8275. MTL5 main at f04188db.

- `harness/gemm_cold.cpp`: one process, `--engine mtl5|cblas|device|shared --n 1|3`. It builds the inputs, then times the runtime's start (device engines) and each product's allocation, upload, compute and drain. It prints one `product` line per product and one `total` line, then checks every C against a double-precision product.
- `harness/CMakeLists.txt`: builds it against an MTL5 source tree (`-DMTL5_SRC=`), with `cblas_sgemm` from `GEMM_E2E_CBLAS_LIB` and the CUDA or Vulkan backend when MTL5 is configured with one.
- `harness/run_cold.sh THREADS CPUS REPS "SPECS"`: a session. Each repetition runs every spec at n = 1 and n = 3, each a fresh process pinned with `taskset`, in rotating order. A spec is `ENGINE:BUILDDIR`, or `npu`. With `GATE=1` (the shared i7) each process waits until other processes use less than 30% CPU, and a disturbed one is run again.
- `harness/npu/make_models.py` writes `mm1.onnx` and `mm3.onnx` (three independent MatMuls). It needs the `onnx` package. `harness/npu/run_npu_cold.py` is the NPU's process: onnxruntime's import and the QNN provider's registration as the start, the session's creation, then the runs.
- `harness/cold_page.py DIR`: the page's medians with 10th to 90th percentile ranges. `harness/cold_tables.py DIR`: the same as Markdown tables.

Each machine's `cold-2027-01-01-<machine>/runs.txt` has every process's output lines, each prefixed with its repetition and spec. `env.txt` records the machine and the session's settings. On the i7, `disturbed.txt` lists the runs the gate repeated. The IQ8275's NPU lines come from a second session (its first session's NPU output was lost to a path error in the script); `env.txt` records both.

`peaks.txt` lists the peak rates the page's efficiency E divides by, and where each comes from. `harness/peak.comp` is the fp32 FMA shader that measured the Adreno 623's.
