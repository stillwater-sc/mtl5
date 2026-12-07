#!/usr/bin/env python3
"""The one-op MatMul models through Qualcomm's QNN, on the board itself.

onnxruntime's QNN execution provider (the onnxruntime-qnn package) runs a
model on one of Qualcomm's QNN backends: HTP (the Hexagon NPU) or GPU. CPU
fallback is disabled, so a backend that cannot run the model fails instead
of being timed on onnxruntime's own CPU kernels. (QNN's CPU backend is left
out: the provider refuses it unless that fallback is on, and then a run could
not tell the two apart.)

    python3 run_qnn_matmul.py --backend htp [--models DIR] [n ...]

Prints, per size, the time of one call (inputs in and outputs out included),
GFLOP/s as 2 n^3 over that time, and the result's error against NumPy's
float32 product: max |C - C_ref| / max |C_ref|, a normwise measure (a single
small entry can be off by more). HTP runs in FP16 (enable_htp_fp16_precision), as
the NPU computes floating point; expect relative errors near 1e-3.
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

BACKENDS = {"htp": "libQnnHtp.so", "gpu": "libQnnGpu.so"}


def qnn_devices():
    import onnxruntime_qnn as oq
    ort.register_execution_provider_library("QNNExecutionProvider", oq.get_library_path())
    return oq, [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sizes", nargs="*", type=int, default=[1024, 2048, 4096])
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="htp")
    ap.add_argument("--lib-dir", type=Path, default=Path("/usr/lib"),
                    help="where Qualcomm's QNN libraries are (the system QAIRT runtime); "
                         "falls back to the ones onnxruntime-qnn bundles")
    ap.add_argument("--models", type=Path, default=Path("."))
    ap.add_argument("--reps", type=int, default=0, help="timed calls per size (default: 10, or 4 from n = 4096)")
    args = ap.parse_args()
    if args.reps < 0:
        ap.error("--reps must be 0 (automatic) or more")

    oq, devices = qnn_devices()
    lib = args.lib_dir / BACKENDS[args.backend]
    if not lib.exists():
        lib = Path(oq.get_library_path()).parent / BACKENDS[args.backend]
    lib = lib.resolve()   # QNN dlopens it: a bare name would search the loader's paths instead
    os.environ.setdefault("ADSP_LIBRARY_PATH", str(lib.parent))   # where HTP's DSP-side libraries are
    opts = {"backend_path": str(lib)}
    if args.backend == "htp":
        opts.update(htp_performance_mode="burst", enable_htp_fp16_precision="1")
    print(f"backend {lib}, devices {[str(d.device.type) for d in devices]}, options {opts}")

    rng = np.random.default_rng(1)
    for n in args.sizes:
        so = ort.SessionOptions()
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        so.add_provider_for_devices(devices, opts)
        try:
            sess = ort.InferenceSession(str(args.models / f"matmul_{n}.onnx"), so)
        except Exception as e:   # noqa: BLE001 -- report and go on to the next size
            print(f"n = {n}: no session: {str(e).splitlines()[0]}")
            continue
        a = rng.standard_normal((n, n), dtype=np.float32)
        b = rng.standard_normal((n, n), dtype=np.float32)
        feed = {"A": a, "B": b}
        c = sess.run(None, feed)[0]   # also the warm-up
        ref = a @ b
        err = float(np.max(np.abs(c - ref)) / np.max(np.abs(ref)))
        reps = args.reps or (10 if n < 4096 else 4)
        t0 = time.perf_counter()
        for _ in range(reps):
            sess.run(None, feed)
        ms = (time.perf_counter() - t0) / reps * 1e3
        print(f"n = {n}: {ms:9.2f} ms  {2 * n**3 / ms / 1e6:8.1f} GFLOP/s  max|err|/max|C| {err:.1e}")


if __name__ == "__main__":
    main()
