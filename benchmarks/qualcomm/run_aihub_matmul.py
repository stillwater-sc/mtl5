#!/usr/bin/env python3
"""The one-op MatMul models through Qualcomm AI Hub, on its hosted boards.

AI Hub compiles a model for a device and compute unit with Qualcomm's own
toolchain, then runs and profiles it on a hosted copy of that device. Its
Arduino VENTUNO Q runs Qualcomm's software stack, which reaches the Adreno
GPU, unlike the upstream image on our board (see README.md).

    python3 run_aihub_matmul.py [--units gpu npu] [--check 1024] [--weight-b] [--models DIR] [n ...]

--weight-b runs matmul_weight_<n>.onnx, where B is a weight in the model
(make_matmul_models.py --weight-b), so the upload holds n^2 floats.

Needs the qai-hub package and an API token (`qai-hub configure`). It uploads
the models, which hold only the graph and its shapes. Profiling runs on inputs
AI Hub generates. For each size in --check it also uploads one pair of random
inputs and compares the device's product with NumPy's float32 product, as
max |C - C_ref| / max |C_ref|.

Prints, per compute unit and size, AI Hub's estimated inference time (the
minimum over its profiling runs, inputs and outputs in device memory),
GFLOP/s as 2 n^3 over that time, the layers' placement, and the error.
"""
import argparse
from pathlib import Path

import numpy as np
import qai_hub as hub


def weight_b(n: int) -> np.ndarray:
    """The weight of matmul_weight_<n>.onnx, as make_matmul_models.weight_b
    makes it. Kept here so the runner needs no onnx package."""
    return np.random.default_rng(1).standard_normal((n, n), dtype=np.float32)


def flops_per_s(n: int, us: float) -> float:
    return 2 * n**3 / (us * 1e-6) / 1e9


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sizes", nargs="*", type=int, default=[1024, 2048, 4096])
    ap.add_argument("--models", type=Path, default=Path("."))
    ap.add_argument("--device", default="Arduino VENTUNO Q")
    ap.add_argument("--units", nargs="+", choices=["gpu", "npu", "cpu"], default=["gpu", "npu"])
    ap.add_argument("--runtime", default="qnn_dlc", help="AI Hub's --target_runtime (qnn_dlc, tflite, onnx, ...)")
    ap.add_argument("--compile-options", default="", help="more AI Hub compile options")
    ap.add_argument("--profile-options", default="", help="more AI Hub inference options, e.g. "
                    "'--qnn_options default_graph_gpu_precision=FLOAT16' (ignored as a compile option)")
    ap.add_argument("--weight-b", action="store_true", help="B a weight in the model, A the only input")
    ap.add_argument("--check", nargs="*", type=int, default=[1024], help="sizes whose result is checked")
    args = ap.parse_args()

    device = hub.Device(args.device)
    rng = np.random.default_rng(1)
    for unit in args.units:
        for n in args.sizes:
            stem = f"matmul_weight_{n}" if args.weight_b else f"matmul_{n}"
            tag = f"{stem} {unit} {args.runtime} {args.compile_options} {args.profile_options}".rstrip()
            run_opts = f"--compute_unit {unit} {args.profile_options}".rstrip()
            compiled = hub.submit_compile_job(
                str(args.models / f"{stem}.onnx"), device, name=tag,
                options=f"--target_runtime {args.runtime} --compute_unit {unit} {args.compile_options}".rstrip())
            model = compiled.get_target_model()   # waits for the compile job
            if model is None:
                print(f"{tag}: compile failed: {compiled.get_status().message}  {compiled.url}")
                continue
            prof = hub.submit_inference_job(model, device, name=tag, options=run_opts)
            check = None
            if n in args.check:
                a = rng.standard_normal((n, n), dtype=np.float32)
                if args.weight_b:
                    b, inputs = weight_b(n), {"A": [a]}
                else:
                    b = rng.standard_normal((n, n), dtype=np.float32)
                    inputs = {"A": [a], "B": [b]}
                check = (a, b, hub.submit_inference_job(model, device, inputs=inputs,
                                                        name=tag + " check", options=run_opts,
                                                        profile=False))
            profile = prof.download_profile()   # waits for the job
            if not profile:   # a failed job returns {}
                print(f"{tag}: profile failed: {prof.get_status().message}  {prof.url}")
                continue
            summary = profile["execution_summary"]
            us = summary["estimated_inference_time"]
            units = {d.get("compute_unit") for d in profile.get("execution_detail", [])}
            line = f"{tag}: {us / 1e3:9.2f} ms  {flops_per_s(n, us):8.1f} GFLOP/s  on {sorted(units)}"
            if check is not None:
                a, b, job = check
                out = job.download_output_data()
                if out is None:
                    line += f"  check failed: {job.get_status().message}"
                else:
                    c = np.asarray(next(iter(out.values()))[0]).reshape(n, n)
                    ref = a @ b
                    line += f"  max|err|/max|C| {float(np.max(np.abs(c - ref)) / np.max(np.abs(ref))):.1e}"
            print(line + f"  {prof.url}", flush=True)


if __name__ == "__main__":
    main()
