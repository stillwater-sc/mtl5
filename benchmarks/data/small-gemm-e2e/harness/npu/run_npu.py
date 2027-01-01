# C = A*B (128x1024 * 1024x128) on the QCS8275 NPU (HTP, FP16 precision) via
# onnxruntime-qnn. session.run() wall time includes the inputs' transfer to the
# NPU, the compute, and the output's return to host memory.
import os, sys, time, statistics
import numpy as np
import onnxruntime as ort, onnxruntime_qnn as oq
d = sys.argv[1]; reps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
ort.register_execution_provider_library("QNNExecutionProvider", oq.get_library_path())
devs = [x for x in ort.get_ep_devices() if x.ep_name == "QNNExecutionProvider"]
def session(path):
    so = ort.SessionOptions()
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    so.add_provider_for_devices(devs, {"backend_path": "/usr/lib/libQnnHtp.so", "htp_performance_mode": "burst",
                                       "enable_htp_fp16_precision": "1"})
    t0 = time.perf_counter(); s = ort.InferenceSession(path, so); return s, (time.perf_counter() - t0) * 1e6
rng = np.random.default_rng(1)
A = [rng.uniform(-1, 1, (128, 1024)).astype(np.float32) for _ in range(3)]
B = [rng.uniform(-1, 1, (1024, 128)).astype(np.float32) for _ in range(3)]
ref = [a.astype(np.float64) @ b.astype(np.float64) for a, b in zip(A, B)]
F = 2 * 128 * 1024 * 128
def stats(name, t, flops):
    t = sorted(t); q = lambda f: t[min(len(t) - 1, int(f * (len(t) - 1) + 0.5))]
    print(f"{'npu htp fp16':22s} {name:28s} med {q(.5):9.1f} us  p10 {q(.1):9.1f}  p90 {q(.9):9.1f}  min {t[0]:9.1f}  | {flops / (q(.5) * 1e3):7.1f} GFLOP/s (med)")
def timeit(f, warm=20):
    w0 = time.perf_counter(); i = 0
    while i < warm or time.perf_counter() - w0 < 0.3: f(); i += 1
    out = []
    for _ in range(reps):
        t0 = time.perf_counter(); f(); out.append((time.perf_counter() - t0) * 1e6)
    return out
def err(c, r): return float(np.max(np.abs(c - r)) / np.max(np.abs(r)))
s1, c1 = session(d + "/mm1.onnx"); print(f"{'npu htp fp16':22s} {'session create (mm1)':28s} {c1:9.1f} us")
feed = {"A0": A[0], "B0": B[0]}
t0 = time.perf_counter(); C = s1.run(None, feed)[0]; print(f"{'npu htp fp16':22s} {'first run':28s} {(time.perf_counter()-t0)*1e6:9.1f} us")
print(f"npu htp fp16 check: max rel err {err(C, ref[0]):.2e}")
stats("e2e (run: in+compute+out)", timeit(lambda: s1.run(None, feed)), F)
stats("x3 serial runs", timeit(lambda: [s1.run(None, {"A0": A[i], "B0": B[i]}) for i in range(3)]), 3 * F)
s3, c3 = session(d + "/mm3.onnx"); print(f"{'npu htp fp16':22s} {'session create (mm3)':28s} {c3:9.1f} us")
feed3 = {f"{n}{i}": (A if n == "A" else B)[i] for i in range(3) for n in "AB"}
Cs = s3.run(None, feed3); print("npu htp fp16 check x3:", " ".join(f"{err(Cs[i], ref[i]):.2e}" for i in range(3)))
stats("x3 in one graph, one run", timeit(lambda: s3.run(None, feed3)), 3 * F)
