#!/usr/bin/env python3
"""Tests for backends_page.py (#1034). Standard library only; run directly:

    python3 benchmarks/platform/test_backends_page.py
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backends_page  # noqa: E402


def write_run(data, machine, session, run, rates, skipped=(), failed=(), sidecar=None):
    """rates: {(op, dtype): gflops}; skipped: [(op, dtype, reason)]; failed: {(op, dtype)}."""
    d = data / machine / "mtl5_bench" / session
    d.mkdir(parents=True, exist_ok=True)
    results = [{"area": "accel", "op": op, "dtype": dt, "shape": "x", "gflops": g,
                "check": {"ok": (op, dt) not in failed}} for (op, dt), g in rates.items()]
    results.append({"area": "blas1", "op": "dot", "dtype": "f64", "gflops": 1.0, "check": {"ok": True}})
    (d / f"{run}.json").write_text(json.dumps({
        "schema": "mtl5-bench/1", "label": run.split("-t")[0], "machine": "CPU brand", "class": "medium",
        "results": results,
        "skipped": [{"area": "accel", "op": op, "dtype": dt, "reason": why} for op, dt, why in skipped],
    }))
    sc = {"git_commit": "0123456789abcdef", "accel_device": "Orin", "accel_toolkit": "CUDA 12.6",
          "blas_vendor": "openblas"}
    sc.update(sidecar or {})
    (d / f"{run}.json.sysinfo").write_text("".join(f"{k}={v}\n" for k, v in sc.items()))


def gemm(host, device, copy, sizes=(256, 1024)):
    out = {}
    for n, h, d, c in zip(sizes, host, device, copy):
        out[(f"gemm.n{n}@host", "f32")] = h
        out[(f"gemm.n{n}@device", "f32")] = d
        out[(f"gemm.n{n}@copy", "f32")] = c
    return out


class BackendsPage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name) / "data"
        self.data.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def page(self):
        return backends_page.render(backends_page.find_runs(self.data))

    def test_no_sessions(self):
        self.assertIn("No device sessions are published yet.", self.page())

    def test_cpu_variants_are_ignored(self):
        write_run(self.data, "m1", "20260101T000000Z", "blas-t1", gemm([1, 2], [3, 4], [1, 1]))
        self.assertIn("No device sessions are published yet.", self.page())

    def test_newest_session_and_most_threads(self):
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6", gemm([1, 1], [111, 111], [1, 1]))
        write_run(self.data, "m1", "20260201T000000Z", "cuda-t1", gemm([1, 1], [222, 222], [1, 1]))
        write_run(self.data, "m1", "20260201T000000Z", "cuda-t6", gemm([1, 1], [333, 333], [1, 1]))
        runs = backends_page.find_runs(self.data)
        self.assertEqual(list(runs), [("m1", "cuda")])
        self.assertEqual((runs[("m1", "cuda")]["session"], runs[("m1", "cuda")]["threads"]), ("20260201T000000Z", 6))
        page = self.page()
        self.assertIn("333", page)
        self.assertNotIn("222", page)
        self.assertNotIn("111", page)

    def test_newer_run_without_accel_does_not_hide_older(self):
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6", gemm([1, 1], [444, 444], [1, 1]))
        # A newer cuda run with no accel entries (built outside platform.sh).
        write_run(self.data, "m1", "20260201T000000Z", "cuda-t6", {})
        runs = backends_page.find_runs(self.data)
        self.assertEqual(runs[("m1", "cuda")]["session"], "20260101T000000Z")
        self.assertIn("444", self.page())

    def test_table_rows_bold_and_machine_slug(self):
        write_run(self.data, "jetson-orin", "20260101T000000Z", "cuda-t6", gemm([50, 60], [40, 170], [10, 90]))
        page = self.page()
        self.assertIn("## gemm (`mult`, C = A B), f32", page)
        self.assertIn("| machine | runtime | space | n = 256 | n = 1024 |", page)
        self.assertIn("| jetson-orin | cuda | host | **50.0** | 60.0 |", page)
        self.assertIn("| jetson-orin | cuda | device | 40.0 | **170** |", page)
        self.assertNotIn("CPU brand", page)
        self.assertNotIn("| jetson-orin | cuda | shared |", page)   # not measured: no row

    def test_crossover(self):
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6",
                  gemm([50, 60, 70], [60, 50, 80], [10, 10, 90], sizes=(128, 256, 512)))
        page = self.page()
        # device wins at 128, loses at 256, wins at 512: the crossover is 512.
        self.assertIn("**m1, cuda:** the GPU beats the host in device memory from n = 512 on; "
                      "with the copies from n = 512 on.", page)

    def test_failed_size_settles_no_crossover(self):
        # The device wins at 128 and 512 but fails its check at 256: the
        # crossover cannot reach back past 256.
        rates = gemm([50, 60, 70], [60, 999, 80], [1, 1, 1], sizes=(128, 256, 512))
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6", rates, failed={("gemm.n256@device", "f32")})
        self.assertIn("the GPU beats the host in device memory from n = 512 on;", self.page())
        # Failing at the largest size: wins at 128, but no crossover holds.
        write_run(self.data, "m1", "20260201T000000Z", "cuda-t6", rates, failed={("gemm.n512@device", "f32")})
        page = self.page()
        self.assertIn("in device memory at some sizes, with no crossover that holds to the largest size;", page)
        self.assertNotIn("in device memory at no size measured", page)

    def test_null_rate_is_unmeasured_not_zero(self):
        rates = gemm([50, 60, 70], [60, 70, 80], [1, 1, 1], sizes=(128, 256, 512))
        rates[("gemm.n256@device", "f32")] = None   # passed its check, no rate
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6", rates)
        page = self.page()
        self.assertIn("| m1 | cuda | device | **60.0** | — | **80.0** |", page)
        self.assertNotIn("0.00", page)
        # The unmeasured size is no loss, but settles nothing: the crossover is 512.
        self.assertIn("the GPU beats the host in device memory from n = 512 on;", page)
        # A null host rate is no win for the device either.
        rates = gemm([50, 60], [5, 6], [1, 1])
        rates[("gemm.n1024@host", "f32")] = None
        write_run(self.data, "m1", "20260201T000000Z", "cuda-t6", rates)
        self.assertIn("in device memory at no size measured;", self.page())

    def test_threads_not_claimed_as_all_cores(self):
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t1", gemm([1, 1], [2, 2], [1, 1]))
        page = self.page()
        self.assertNotIn("all its cores", page)
        self.assertIn("at the highest thread\n  count published in it", page)

    def test_never_faster(self):
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6", gemm([50, 60], [5, 6], [1, 2]))
        self.assertIn("in device memory at no size measured; with the copies at no size measured.", self.page())

    def test_skipped_and_failed(self):
        rates = {("gemm.n256@host", "f64"): 9.0, ("gemm.n256@device", "f32"): 5.0, ("gemm.n256@host", "f32"): 4.0}
        write_run(self.data, "mac", "20260101T000000Z", "metal-t8", rates,
                  skipped=[("gemm.n256@device", "f64", "metal does not compute in f64")],
                  failed={("gemm.n256@device", "f32")}, sidecar={"blas_vendor": ""})
        page = self.page()
        self.assertIn("| mac | metal | device | FAIL |", page)
        # A space with nothing measured is one note, not a row of n/a.
        self.assertIn("**mac, metal:** device not measured (metal does not compute in f64).", page)
        self.assertEqual(page.count("| mac | metal | device |"), 1)
        self.assertIn("| MTL5 generic |", page)   # no BLAS vendor in the sidecar

    def test_skipped_spaces_collapse_into_one_note(self):
        rates = {("gemm.n256@host", "f64"): 9.0}
        why = "metal does not compute in f64"
        write_run(self.data, "mac", "20260101T000000Z", "metal-t8", rates,
                  skipped=[("gemm.n256@device", "f64", why), ("gemm.n256@shared", "f64", why),
                           ("gemm.n256@copy", "f64", why)])
        self.assertIn(f"**mac, metal:** device, shared and copy not measured ({why}).", self.page())

    def test_host_library_named_when_vendor_is_not(self):
        write_run(self.data, "mac", "20260101T000000Z", "metal-t8", gemm([1, 1], [2, 2], [1, 1]),
                  sidecar={"blas_vendor": "", "accel_host_library": "Accelerate"})
        self.assertIn("| Accelerate |", self.page())

    def test_provenance_links_session(self):
        write_run(self.data, "m1", "20260101T000000Z", "hip-t4", gemm([1, 1], [2, 2], [1, 1]))
        page = self.page()
        self.assertIn("`0123456789ab`", page)
        self.assertIn(f"]({backends_page.REPO_TREE}/m1/mtl5_bench/20260101T000000Z)", page)

    def test_check_mode(self):
        out = Path(self.tmp.name) / "backends.md"
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6", gemm([1, 1], [2, 2], [1, 1]))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(backends_page.main(["--data", str(self.data), "--out", str(out), "--check"]), 1)
            self.assertEqual(backends_page.main(["--data", str(self.data), "--out", str(out)]), 0)
            self.assertEqual(backends_page.main(["--data", str(self.data), "--out", str(out), "--check"]), 0)
            write_run(self.data, "m1", "20260301T000000Z", "cuda-t6", gemm([1, 1], [3, 3], [1, 1]))
            self.assertEqual(backends_page.main(["--data", str(self.data), "--out", str(out), "--check"]), 1)


if __name__ == "__main__":
    unittest.main()
