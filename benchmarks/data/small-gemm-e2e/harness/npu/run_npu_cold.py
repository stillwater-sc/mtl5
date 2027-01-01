# The NPU's cold run: one process, nothing warmed up. The inputs (numpy) are
# built before the clock; onnxruntime's import and the QNN provider's
# registration are the runtime's start-up.
#   run_npu_cold.py DIR --n 1        one session (mm1), one run
#   run_npu_cold.py DIR --n 3        one session (mm1), three runs
#   run_npu_cold.py DIR --graph3     one session (mm3: three MatMuls), one run
import sys, time
import numpy as np
d = sys.argv[1]; mode = sys.argv[2]
n = 1 if mode == "--graph3" else int(sys.argv[3])
cnt = 3 if mode == "--graph3" else n
rng = np.random.default_rng(1)
A = [rng.uniform(-1, 1, (128, 1024)).astype(np.float32) for _ in range(cnt)]
B = [rng.uniform(-1, 1, (1024, 128)).astype(np.float32) for _ in range(cnt)]
t0 = time.perf_counter()
import onnxruntime as ort, onnxruntime_qnn as oq
ort.register_execution_provider_library("QNNExecutionProvider", oq.get_library_path())
devs = [x for x in ort.get_ep_devices() if x.ep_name == "QNNExecutionProvider"]
t1 = time.perf_counter(); start = (t1 - t0) * 1e6
so = ort.SessionOptions()
so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
so.log_severity_level = 3
so.add_provider_for_devices(devs, {"backend_path": "/usr/lib/libQnnHtp.so", "htp_performance_mode": "burst",
                                   "enable_htp_fp16_precision": "1"})
s = ort.InferenceSession(d + ("/mm3.onnx" if mode == "--graph3" else "/mm1.onnx"), so)
t2 = time.perf_counter(); create = (t2 - t1) * 1e6
runs, outs = [], []
if mode == "--graph3":
    t = time.perf_counter()
    outs = s.run(None, {f"{x}{i}": (A if x == "A" else B)[i] for i in range(3) for x in "AB"})
    runs.append((time.perf_counter() - t) * 1e6)
else:
    for i in range(n):
        t = time.perf_counter()
        outs.append(s.run(None, {"A0": A[i], "B0": B[i]})[0])
        runs.append((time.perf_counter() - t) * 1e6)
total = (time.perf_counter() - t0) * 1e6
errs = [float(np.max(np.abs(c - a.astype(np.float64) @ b.astype(np.float64))) / np.max(np.abs(a.astype(np.float64) @ b.astype(np.float64))))
        for c, a, b in zip(outs, A, B)]
tag = "graph3" if mode == "--graph3" else f"n={n}"
for i, r in enumerate(runs):
    print(f"product engine=npu {tag} i={i + 1} run={r:.1f}")
print(f"total engine=npu {tag} start={start:.1f} create={create:.1f} runs={sum(runs):.1f} total={total:.1f} "
      f"check={'ok' if max(errs) < 2e-3 else 'FAILED'} err={max(errs):.2e}")
