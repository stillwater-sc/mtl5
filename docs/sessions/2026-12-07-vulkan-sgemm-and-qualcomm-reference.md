# Session: a faster Vulkan sgemm, LU's interchange split, and a Qualcomm reference (issue 1022)

**Date**: 2026-12-07 (continues `2026-12-07-vulkan-gpu-timestamps.md`)
**Duration**: Two PRs, from design to merge: #1079 (`sgemm` and the LU interchange split) and #1078 (the Qualcomm reference).
**Participants**: Theodore Omtzigt (Ravenwater), Claude Code

## Objective

- **The shorter LU first phase.** This was the first item of the plan the profile set. `srowperm.comp` was half of LU's first phase, and most of its work was in columns the host did not need yet.
- **A reference from Qualcomm's own software.** The maintainer asked for one in the middle of the session, so the backend's numbers have a level set by Qualcomm's performance engineers to be measured against.
- **The maintainer's decisions:**
  - **Keep the interchange split and do `sgemm` next.** The split alone did not make LU faster, so the second phase's `sgemm` came next, then one PR for both.
  - **Use Qualcomm AI Hub for the GPU reference.** On the board, Qualcomm's GPU stack does not run.

## What was built

### The LU interchange split (PR #1079)

- **`srowperm.comp` takes a column range,** `[col_begin, col_end)`, and still skips the panel's own columns.
- **In the first phase,** LU applies the panel's interchanges only to the next panel's columns, which the host waits for.
- **In the second phase,** it applies them to the other columns, while the host factors the next panel.
- **Columns per workgroup stay at 8.** 16 took 269 ms per factorization and 4 took 89 ms, against 65 ms with 8.

### A faster `sgemm` (PR #1079)

- **The baseline shader** used 32 vec4 registers, which left room for 4 waves. Each step of its inner loop multiplied `l * stride` in 32 bits, which ir3 emulates.
- **Base-plus-step addressing** keeps a running offset per operand. It clamps each read to the operand's last element, not to a computed row and column.
- **Gain at n = 2048:** 75 to 77 GFLOP/s, against 69 to 72.
- **The harness:** each variant was timed on the board with GPU timestamps, and Turnip's ir3 compiler output was read for register counts and waves (`IR3_SHADER_DEBUG=disasm`).

### The Qualcomm reference (PR #1078)

- **`benchmarks/qualcomm/make_matmul_models.py`** writes single-op MatMul ONNX models.
- **`benchmarks/qualcomm/run_qnn_matmul.py`** runs them through onnxruntime's QNN execution provider on the board, with CPU fallback disabled. It prints the time, GFLOP/s and the normwise error.
  - **The provider:** onnxruntime 1.31 with onnxruntime-qnn 2.5. It needs the plugin registration API (`register_execution_provider_library`, `add_provider_for_devices`). Without that API it fell back to the CPU without saying so.
- **`benchmarks/qualcomm/README.md`** has the results and the caveats.

## What it measured

LU on the Adreno 623 at n = 4096, in ms per factorization:

| | main | PR #1079 |
|---|---:|---:|
| first phases, GPU | 138 | 71 |
| the host's wait after a first phase | 191 | 131 |
| second phases' `sgemm` | 761 | 727 |
| the call | 1177–1196 | 1146–1167 |

- **About 3% faster at n = 4096.** At n = 2048 the two are within noise.
- **The first phase halved, but the call barely moved.** The second phase is the bound, and the split moved the interchanges into it.

Qualcomm's MatMul on the Hexagon NPU (QNN HTP, FP16, burst mode), with transfers included:

| n | ms | GFLOP/s | max\|err\| / max\|C\| |
|---|---:|---:|---:|
| 1024 | 2.4 | 902 | 5e-4 |
| 2048 | 12.4 | 1387 | 4e-4 |
| 4096 | 84.8 | 1621 | 4e-4 |

- **About 20 times MTL5's FP32 `sgemm` on the GPU,** but it runs on another engine and in another precision. It sets the level for the board, not for the GPU.
- **onnxruntime's CPU provider** reached about 112 GFLOP/s at n = 4096.
- **QNN's GPU backend does not start** (`QNN_BACKEND_ERROR_CANNOT_INITIALIZE`). It needs Qualcomm's KGSL driver, and the board's image runs the upstream `msm` driver with Mesa. Qualcomm's Adreno OpenCL and its OpenCL ML GEMM need KGSL too.
- **Qualcomm publishes no GEMM numbers for the Adreno 623.** The release notes give 1.3 TOPS FP32.

## The `sgemm` dead ends

All at n = 2048, in GFLOP/s, against a baseline of 69 to 72:

| variant | GFLOP/s | why |
|---|---:|---|
| texel buffers | 71 | Turnip already reads SSBOs through `isam`, the texture path |
| running offsets without the clamp change | 66 | |
| prefetching the next step's operands | 45 | 48 registers, 2 waves |
| vec4 loads of B | 64 | |
| 8×4 or 4×8 per invocation | 66–68 | 8 waves, less reuse |
| 8×12 or 12×8 per invocation | 44 | too many registers |
| other workgroup shapes | 61–74 | |

- **Without shared memory, `sgemm` plateaus at 61 to 77 GFLOP/s on Turnip.** A new design, with shared-memory tiles or subgroup operations, is what is left.

## Review

- **PR #1078:**
  - **CodeRabbit's local review** found two issues, both fixed before the push: a negative `--reps` was accepted, and the library path was not resolved.
  - **Its GitHub review** asked for the error measure to be defined. The README now defines it.
- **PR #1079:**
  - **CodeRabbit's outside-diff finding:** the test's bound on LU's submissions was too low for unmapped devices. LU now submits 6 times on its own, and the bound was 5 + 3. The test now runs LU both mapped and unmapped: 6 submissions mapped and 9 unmapped. Fixed and answered in a PR comment.
  - **A slip:** the first push went out without the local review while 2 reviews remained. The review ran before the PR was created and found nothing.
  - **Both PRs** passed CI on all platforms. CodeRabbit reviewed their head commits with no findings.
  - **On the board,** the Vulkan tests passed with gcc and clang, on the Adreno and on lavapipe.

## Findings worth keeping

- **Read the compiler's output before tuning a shader.** ir3's register count and wave count explained every result in the table. Prefetching, a textbook gain, halved the waves and lost a third of the speed.
- **Shortening a phase the host waits for helps only if that phase is the bound.** The split halved the first phase. LU gained 3%, most of it from `sgemm`.
- **Qualcomm's GPU stack needs KGSL,** so no Qualcomm GPU reference runs on this board's upstream image. The NPU reference runs locally. A GPU reference needs AI Hub's hosted devices.
- **onnxruntime's QNN provider can fall back to the CPU without saying so.** Disable CPU fallback, or the reference measures the CPU.

## Next

- **The AI Hub GPU reference:**
  - AI Hub lists the Arduino Ventuno Q and a QCS8275 proxy, with a GPU compute unit.
  - The maintainer installed `qai-hub` and is configuring the API token.
  - The MatMul models are uploaded only with the maintainer's approval.
- **The second phase,** in the order on the backend page:
  1. a new `sgemm` with shared memory or subgroups;
  2. a two-pass, coalesced `srowperm`;
  3. a faster `strsm.comp`.
- **Issue 1022:** Windows on Snapdragon X and Android remain, deferred until devices are available.
