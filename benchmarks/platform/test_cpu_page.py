#!/usr/bin/env python3
"""Tests for cpu_page.py (issue 1034). Standard library only; run directly:

    python3 benchmarks/platform/test_cpu_page.py
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cpu_page  # noqa: E402

GEMM = ("blas3", "gemm", "f64")
DOT = ("blas1", "dot", "f64")
LU = ("factor", "lu", "f64")


def write_run(data, machine, session, label, threads, rates, cls="medium", failed=(), sidecar=None,
              probes=None):
    """rates: {(area, op, dtype): gflops}; failed: {(area, op, dtype)}."""
    d = data / machine / "mtl5_bench" / session
    d.mkdir(parents=True, exist_ok=True)
    results = [{"area": a, "op": o, "dtype": t, "shape": "512x512x512", "gflops": g,
                "check": {"ok": (a, o, t) not in failed}} for (a, o, t), g in rates.items()]
    (d / f"{label}-t{threads}.json").write_text(json.dumps({
        "schema": "mtl5-bench/1", "label": label, "machine": "CPU brand", "class": cls,
        "probes": probes or {"fma_peak_f64_gflops": 10.0 * threads, "fma_peak_f32_gflops": 20.0 * threads,
                             "bandwidth_gbytes_per_s": 40.0},
        "results": results,
    }))
    sc = {"git_commit": "0123456789abcdef", "blas_vendor": "openblas", "blas_vendor_threads": str(threads),
          "clock_policy": "governor performance"}
    sc.update(sidecar or {})
    (d / f"{label}-t{threads}.json.sysinfo").write_text("".join(f"{k}={v}\n" for k, v in sc.items()))


def write_session(data, machine, session, threads, scale, **kw):
    """Every CPU variant at 1 and `threads` threads; rates scale with `scale`
    and the thread count, so ratios are easy to predict."""
    for label in cpu_page.VARIANTS:
        for t in (1, threads):
            write_run(data, machine, session, label, t, {GEMM: scale * t, LU: scale * t / 2}, **kw)


class CpuPage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name) / "data"
        self.data.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def page(self):
        return cpu_page.render(cpu_page.find_sessions(self.data))

    def test_missing_reference(self):
        write_session(self.data, "jetson-orin", "20260101T000000Z", 6, 1.0)
        self.assertIn("is missing", self.page())

    def test_ratio_to_the_reference(self):
        write_session(self.data, "i7-12700k", "20260101T000000Z", 8, 10.0)
        write_session(self.data, "jetson-orin", "20260101T000000Z", 6, 2.0)
        page = self.page()
        # 1 thread: 2 / 10 = 0.2. All cores: 2 * 6 / (10 * 8) = 0.15.
        row = next(l for l in page.splitlines() if l.startswith("| jetson-orin | 0."))
        self.assertEqual(row, "| jetson-orin | 0.20 | 0.20 | 0.20 | 0.15 | 0.15 | 0.15 |")

    def ryzen_session(self, lu_all_cores, os_name="Windows", t1_vendor_threads="1"):
        """The Ryzen 9 with a blas LU of 20 GFLOP/s at 1 thread and lu_all_cores at 8."""
        for label in cpu_page.VARIANTS:
            for t in (1, 8):
                lu = (lu_all_cores if t == 8 else 20.0) if label == "blas" else 5.0 * t
                sc = {"os_name": os_name}
                if t == 1:
                    sc["blas_vendor_threads"] = t1_vendor_threads
                write_run(self.data, "ryzen-9-8945hs", "20260101T000000Z", label, t,
                          {GEMM: 5.0 * t, LU: lu}, sidecar=sc)

    def test_op_note_where_the_data_shows_the_slowdown(self):
        write_session(self.data, "i7-12700k", "20260101T000000Z", 8, 10.0)
        write_session(self.data, "jetson-orin", "20260101T000000Z", 6, 2.0)
        self.assertNotIn("lapack-thread-scaling.md", self.page())
        self.ryzen_session(lu_all_cores=9.0)
        page = self.page()
        lu = page[page.index("## LU, f64"):]
        self.assertIn("lapack-thread-scaling.md", lu)
        # The note sits under the LU table, not under gemm's.
        gemm = page[page.index("## gemm, f64"):page.index("## LU, f64")]
        self.assertNotIn("lapack-thread-scaling.md", gemm)

    def test_no_op_note_when_the_machine_scales(self):
        write_session(self.data, "i7-12700k", "20260101T000000Z", 8, 10.0)
        self.ryzen_session(lu_all_cores=60.0)
        self.assertNotIn("lapack-thread-scaling.md", self.page())

    def test_no_op_note_when_the_1_thread_run_was_not_one_thread(self):
        write_session(self.data, "i7-12700k", "20260101T000000Z", 8, 10.0)
        self.ryzen_session(lu_all_cores=9.0, t1_vendor_threads="4")
        self.assertNotIn("lapack-thread-scaling.md", self.page())
        self.ryzen_session(lu_all_cores=9.0, t1_vendor_threads="unknown")
        self.assertNotIn("lapack-thread-scaling.md", self.page())

    def test_no_op_note_off_windows(self):
        write_session(self.data, "i7-12700k", "20260101T000000Z", 8, 10.0)
        self.ryzen_session(lu_all_cores=9.0, os_name="Linux")
        self.assertNotIn("lapack-thread-scaling.md", self.page())

    def dot_session(self, machine, threads, backend):
        for label in cpu_page.VARIANTS:
            for t in (1, threads):
                write_run(self.data, machine, "20260101T000000Z", label, t,
                          {GEMM: 5.0 * t, DOT: 1.0 * t}, sidecar={"simd_backend": backend})

    def test_scalar_blas_level1_note(self):
        """Issue 1203: a blas build with simd_backend=scalar gets a note under dot,
        naming only the machines whose blas runs were scalar."""
        self.dot_session("i7-12700k", 8, "scalar")
        self.dot_session("mac-mini-m2", 8, "highway")
        page = self.page()
        dot = page[page.index("## dot, f64"):]
        note = next(l for l in dot.splitlines() if "simd_backend=scalar" in l)
        self.assertIn("**blas on i7-12700k:**", note)
        self.assertNotIn("mac-mini-m2", note)
        gemm = page[page.index("## gemm, f64"):page.index("## dot, f64")]
        self.assertNotIn("simd_backend=scalar", gemm)

    def test_no_scalar_blas_note_with_simd(self):
        self.dot_session("i7-12700k", 8, "highway")
        self.dot_session("mac-mini-m2", 8, "highway")
        page = self.page()
        self.assertIn("## dot, f64", page)
        self.assertNotIn("simd_backend=scalar", page)

    def test_newest_medium_session_with_every_variant(self):
        write_session(self.data, "i7-12700k", "20260101T000000Z", 8, 10.0)
        write_session(self.data, "jetson-orin", "20260101T000000Z", 6, 2.0)
        # Newer, but a large-class session: its problems differ, so it is not compared.
        write_session(self.data, "jetson-orin", "20260201T000000Z", 6, 5.0, cls="large")
        # Newer still, but without the blas variant.
        for label in ("native", "native-fast"):
            for t in (1, 6):
                write_run(self.data, "jetson-orin", "20260301T000000Z", label, t, {GEMM: 9.0})
        s = cpu_page.find_sessions(self.data)
        self.assertEqual(s["jetson-orin"]["session"], "20260101T000000Z")
        self.assertEqual(s["jetson-orin"]["threads"], 6)

    def test_failed_check_and_bold(self):
        write_session(self.data, "i7-12700k", "20260101T000000Z", 8, 10.0)
        for label, g in (("native", 1.0), ("native-fast", 3.0), ("blas", 2.0)):
            for t in (1, 4):
                write_run(self.data, "arduino-ventuno-q", "20260101T000000Z", label, t, {GEMM: g * t, LU: 1.0},
                          failed={LU} if label == "blas" else ())
        page = self.page()
        gemm = page.split("## gemm, f64")[1].split("##")[0]
        self.assertIn("| arduino-ventuno-q | 1.00 | **3.00** | 2.00 | 4.00 | **12.0** | 8.00 |", gemm)
        lu = page.split("## LU, f64")[1].split("##")[0]
        self.assertIn("FAIL", lu)
        # A failed operation is left out of the mean, and counted.
        self.assertIn("(1 left out)", page)

    def test_mixed_commits_are_flagged(self):
        write_session(self.data, "i7-12700k", "20260101T000000Z", 8, 10.0)
        write_session(self.data, "jetson-orin", "20260101T000000Z", 6, 2.0, sidecar={"git_commit": "fedcba"})
        self.assertIn("different commits", self.page())

    def test_unpinned_clocks_are_preliminary(self):
        write_session(self.data, "i7-12700k", "20260101T000000Z", 8, 10.0)
        write_session(self.data, "mac-mini-m2", "20260101T000000Z", 8, 5.0,
                      sidecar={"clock_policy": "not applied (macOS)", "blas_vendor": "", "os_name": "macOS"})
        row = next(l for l in self.page().splitlines() if l.startswith("| mac-mini-m2 | Apple"))
        self.assertIn("not pinned (preliminary)", row)
        # blas_vendor is empty for Accelerate; the page names it.
        self.assertIn("| Accelerate |", row)

    def test_uncapped_blas_is_flagged(self):
        write_session(self.data, "i7-12700k", "20260101T000000Z", 8, 10.0)
        write_session(self.data, "jetson-orin", "20260101T000000Z", 6, 2.0)
        self.assertNotIn("not single-threaded", self.page())
        write_session(self.data, "mac-mini-m2", "20260101T000000Z", 8, 5.0, sidecar={"blas_vendor_threads": "0"})
        self.assertIn("**mac-mini-m2: the blas build's 1-thread runs are not single-threaded.**", self.page())

    def test_missing_blas_thread_record_is_not_called_uncapped(self):
        write_session(self.data, "i7-12700k", "20260101T000000Z", 8, 10.0)
        write_session(self.data, "jetson-orin", "20260101T000000Z", 6, 2.0)
        for f in (self.data / "jetson-orin").rglob("*.sysinfo"):
            f.unlink()   # a session published without its sidecars
        page = self.page()
        self.assertNotIn("not single-threaded.**", page)
        self.assertIn("**jetson-orin: the blas build's thread count is not known**", page)

    def test_unknown_or_uncapped_blas_thread_counts(self):
        write_session(self.data, "i7-12700k", "20260101T000000Z", 8, 10.0)
        write_session(self.data, "jetson-orin", "20260101T000000Z", 6, 2.0, sidecar={"blas_vendor_threads": "unknown"})
        write_session(self.data, "arduino-ventuno-q", "20260101T000000Z", 4, 2.0, sidecar={"blas_vendor_threads": "4"})
        page = self.page()
        self.assertIn("**jetson-orin: the blas build's thread count is not known**", page)
        self.assertIn("**arduino-ventuno-q: the blas build's 1-thread runs used 4 library threads**", page)
        self.assertNotIn("i7-12700k: the blas build", page)

    def test_every_operation_left_out_keeps_the_count(self):
        write_session(self.data, "i7-12700k", "20260101T000000Z", 8, 10.0)
        for label in cpu_page.VARIANTS:
            for t in (1, 6):
                write_run(self.data, "jetson-orin", "20260101T000000Z", label, t, {GEMM: 1.0, LU: 1.0},
                          failed={GEMM, LU})
        row = next(l for l in self.page().splitlines() if l.startswith("| jetson-orin | —"))
        self.assertEqual(row.count("— (2 left out)"), 6)

    def test_check_mode(self):
        out = Path(self.tmp.name) / "page.md"
        write_session(self.data, "i7-12700k", "20260101T000000Z", 8, 10.0)
        write_session(self.data, "jetson-orin", "20260101T000000Z", 6, 2.0)
        args = ["--data", str(self.data), "--out", str(out)]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cpu_page.main(args + ["--check"]), 1)
            self.assertEqual(cpu_page.main(args), 0)
            self.assertEqual(cpu_page.main(args + ["--check"]), 0)
            write_session(self.data, "jetson-orin", "20260301T000000Z", 6, 3.0)
            self.assertEqual(cpu_page.main(args + ["--check"]), 1)


if __name__ == "__main__":
    unittest.main()
