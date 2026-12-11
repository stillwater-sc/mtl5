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


def write_run(data, machine, session, run, rates, skipped=(), failed=(), sidecar=None, cls="medium"):
    """rates: {(op, dtype): gflops}; skipped: [(op, dtype, reason)]; failed: {(op, dtype)}."""
    d = data / machine / "mtl5_bench" / session
    d.mkdir(parents=True, exist_ok=True)
    results = [{"area": "accel", "op": op, "dtype": dt, "shape": "x", "gflops": g,
                "check": {"ok": (op, dt) not in failed}} for (op, dt), g in rates.items()]
    results.append({"area": "blas1", "op": "dot", "dtype": "f64", "gflops": 1.0, "check": {"ok": True}})
    (d / f"{run}.json").write_text(json.dumps({
        "schema": "mtl5-bench/1", "label": run.split("-t")[0], "machine": "CPU brand", "class": cls,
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
        return backends_page.render(backends_page.find_runs(self.data))[0]

    def charts(self):
        return backends_page.render(backends_page.find_runs(self.data))[1]

    def test_no_sessions(self):
        self.assertIn("No device sessions are published yet.", self.page())

    def test_cpu_variants_are_ignored(self):
        write_run(self.data, "m1", "20260101T000000Z", "blas-t1", gemm([1, 2], [3, 4], [1, 1]))
        self.assertIn("No device sessions are published yet.", self.page())

    def test_newest_session_and_most_threads(self):
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6", gemm([1, 1], [111, 111], [1, 1]))
        write_run(self.data, "m1", "20260201T000000Z", "cuda-t1", gemm([1, 1], [222, 222], [1, 1]))
        write_run(self.data, "m1", "20260201T000000Z", "cuda-t6", gemm([1, 1], [333, 333], [1, 1]))
        runs = backends_page.find_runs(self.data)["medium"]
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
        runs = backends_page.find_runs(self.data)["medium"]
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
        self.assertIn("**m1, cuda:** against its own CPU, the GPU is faster from n = 512 up, "
                      "both with the data already in GPU memory and counting the copies to and from the GPU.", page)

    def test_failed_size_settles_no_crossover(self):
        # The device wins at 128 and 512 but fails its check at 256: the
        # crossover cannot reach back past 256.
        rates = gemm([50, 60, 70], [60, 999, 80], [1, 1, 1], sizes=(128, 256, 512))
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6", rates, failed={("gemm.n256@device", "f32")})
        self.assertIn("the GPU is faster from n = 512 up with the data already in GPU memory, but", self.page())
        # Failing at the largest size: wins at 128, but no crossover holds.
        write_run(self.data, "m1", "20260201T000000Z", "cuda-t6", rates, failed={("gemm.n512@device", "f32")})
        page = self.page()
        # The sizes named are the wins (256 passes here); the failed 512 is no win.
        self.assertIn("the GPU is faster only at n = 128 and 256 (n = 512 not compared) with the data already "
                      "in GPU memory, but "
                      "slower at every size compared (n = 128, 256 and 512) counting the copies to and from the GPU.", page)
        self.assertNotIn("the GPU is faster from", page)

    def test_null_rate_is_unmeasured_not_zero(self):
        rates = gemm([50, 60, 70], [60, 70, 80], [1, 1, 1], sizes=(128, 256, 512))
        rates[("gemm.n256@device", "f32")] = None   # passed its check, no rate
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6", rates)
        page = self.page()
        self.assertIn("| m1 | cuda | device | **60.0** | — | **80.0** |", page)
        self.assertNotIn("0.00", page)
        # The unmeasured size is no loss, but settles nothing: the crossover is 512.
        self.assertIn("the GPU is faster from n = 512 up with the data already in GPU memory, but", page)
        # A null host rate is no win for the device either.
        rates = gemm([50, 60], [5, 6], [1, 1])
        rates[("gemm.n1024@host", "f32")] = None
        write_run(self.data, "m1", "20260201T000000Z", "cuda-t6", rates)
        # n = 1024 has no host rate, so only n = 256 was compared.
        self.assertIn("the GPU is slower at n = 256, the only size compared, both with the data already in GPU memory and counting the copies to and from the GPU.", self.page())

    def test_threads_not_claimed_as_all_cores(self):
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t1", gemm([1, 1], [2, 2], [1, 1]))
        page = self.page()
        self.assertNotIn("all its cores", page)
        self.assertIn("each session is shown at the highest thread count published in it", " ".join(page.split()))

    def test_never_faster(self):
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6", gemm([50, 60], [5, 6], [1, 2]))
        self.assertIn("**m1, cuda:** against its own CPU, the GPU is slower at every size compared "
                      "(n = 256 and 1024), both with the data already in GPU memory and counting the copies to and from the GPU.", self.page())

    def test_sizes_compared_are_only_those_with_both_rates(self):
        # The run lacks n = 256 and the reference lacks n = 4096: the never-
        # faster note against the reference names n = 1024 and 2048 only.
        write_run(self.data, "i7-12700k", "20260101T000000Z", "cpu-t8",
                  self.host_only([900, 1000, 1100], sizes=(256, 1024, 2048)),
                  sidecar={"accel_device": "", "accel_toolkit": ""})
        write_run(self.data, "evk", "20260101T000000Z", "vulkan-t4",
                  gemm([120, 122, 123], [68, 72, 64], [40, 50, 55], sizes=(1024, 2048, 4096)))
        page = self.page()
        self.assertIn("**evk, vulkan:** against its own CPU, the GPU is slower at every size compared "
                      "(n = 1024, 2048 and 4096), both with the data already in GPU memory and counting the copies to and from the GPU.", page)
        self.assertIn("**evk, vulkan:** against the i7-12700k's CPU, the GPU is slower at every size compared "
                      "(n = 1024 and 2048), both with the data already in GPU memory and counting the copies to and from the GPU.", page)
        self.assertNotIn("no size measured", page)
        # The intro says what "from n up" covers, and what a size compared on
        # one side only does to it (issue 1105).
        flat = " ".join(page.split())
        self.assertIn("**faster from n = 1024 up:** faster at n = 1024 and at every larger size either side ran (a column only other machines have does not count)", flat)
        self.assertIn("A larger size that only one side ran, or where a result failed its check, shows nothing "
                      "either way, so it also ends a \"from n up\"", flat)

    def test_wins_that_do_not_hold(self):
        # Device: faster at 128 and 512, slower at the largest size, so no
        # "from ... up". Copy: faster from 512 on.
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6",
                  gemm([50, 60, 70, 80], [60, 50, 80, 70], [60, 50, 80, 90], sizes=(128, 256, 512, 1024)))
        page = self.page()
        self.assertIn("the GPU is faster only at n = 128 and 512 with the data already in GPU memory, and "
                      "faster from n = 512 up counting the copies to and from the GPU.", page)

    def test_equal_rate_is_not_faster_not_slower(self):
        # The device ties at 256 and loses at 1024: no win, but not "slower".
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6", gemm([50, 60], [50, 55], [1, 2]))
        page = self.page()
        self.assertIn("the GPU is not faster at every size compared (n = 256 and 1024) "
                      "with the data already in GPU memory, and slower at every size compared "
                      "(n = 256 and 1024) counting the copies to and from the GPU.", page)
        write_run(self.data, "m1", "20260201T000000Z", "cuda-t6", gemm([50], [50], [50], sizes=(256,)))
        self.assertIn("the GPU is not faster at n = 256, the only size compared, both", self.page())

    def test_nothing_comparable(self):
        # The device has rates, the host none: no size can be compared.
        rates = gemm([None, None], [5, 6], [1, 2])
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6", rates)
        self.assertIn("the GPU is not comparable at any size (no size has a rate on both), "
                      "both with the data already in GPU memory and counting the copies to and from the GPU.", self.page())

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

    def test_vulkan_session_with_its_factorizations_skipped(self):
        # A Vulkan session is read as a device session, and its factorizations,
        # which the backend does not run on the device (#1022), are a note.
        rates = dict(gemm([10, 20], [30, 40], [5, 6]))
        rates[("lu.n256@host", "f32")] = 7.0
        why = "vulkan has no device factorizations yet"
        write_run(self.data, "ventuno", "20260101T000000Z", "vulkan-t8", rates,
                  skipped=[("lu.n256@device", "f32", why), ("lu.n256@shared", "f32", why),
                           ("lu.n256@copy", "f32", why)])
        page = self.page()
        self.assertIn("| ventuno | vulkan | device | **30.0** | **40.0** |", page)
        self.assertIn(f"**ventuno, vulkan:** device, shared and copy not measured ({why}).", page)

    def test_host_library_named_when_vendor_is_not(self):
        write_run(self.data, "mac", "20260101T000000Z", "metal-t8", gemm([1, 1], [2, 2], [1, 1]),
                  sidecar={"blas_vendor": "", "accel_host_library": "Accelerate"})
        self.assertIn("| Accelerate |", self.page())

    def test_provenance_links_session(self):
        write_run(self.data, "m1", "20260101T000000Z", "hip-t4", gemm([1, 1], [2, 2], [1, 1]))
        page = self.page()
        self.assertIn("`0123456789ab`", page)
        self.assertIn(f"]({backends_page.REPO_TREE}/m1/mtl5_bench/20260101T000000Z)", page)

    def test_chart_per_table_linked_from_the_page(self):
        write_run(self.data, "jetson-orin", "20260101T000000Z", "cuda-t6", gemm([50, 60], [40, 170], [10, 90]))
        write_run(self.data, "mac", "20260101T000000Z", "metal-t8", gemm([500, 600], [100, 900], [20, 300]))
        charts = self.charts()
        self.assertEqual(list(charts), ["medium-gemm-f32.svg"])
        self.assertIn("](../img/benchmarks/backends/medium-gemm-f32.svg)", self.page())
        svg = charts["medium-gemm-f32.svg"]
        self.assertTrue(svg.startswith("<svg "))
        # One colour per machine, in a fixed order; every line labelled.
        self.assertIn(backends_page.CHART_COLORS[0], svg)
        self.assertIn(backends_page.CHART_COLORS[1], svg)
        for label in ("jetson-orin · host", "jetson-orin · device", "jetson-orin · copy", "mac · device"):
            self.assertIn(label, svg)
        self.assertIn("<title>jetson-orin, device, n = 1024: 170 GFLOP/s</title>", svg)

    def test_chart_leaves_out_shared_and_breaks_at_a_missing_rate(self):
        rates = gemm([50, 60, 70], [60, 70, 80], [1, 1, 1], sizes=(128, 256, 512))
        rates[("gemm.n256@shared", "f32")] = 75.0
        rates[("gemm.n256@device", "f32")] = None   # passed, no rate
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6", rates)
        svg = self.charts()["medium-gemm-f32.svg"]
        self.assertNotIn("m1 · shared", svg)
        self.assertNotIn("n = 256: 75", svg)
        # The device line is broken at 256: its two markers stand alone, and no
        # dashed polyline joins 128 to 512 across the gap.
        self.assertNotIn("m1, device, n = 256", svg)
        self.assertIn("m1, device, n = 128", svg)
        self.assertIn("m1, device, n = 512", svg)
        polylines = [ln for ln in svg.splitlines() if ln.startswith("<polyline")]
        self.assertEqual(len(polylines), 2)                       # host and copy
        self.assertFalse(any('stroke-dasharray="8 5"' in ln for ln in polylines))

    def test_chart_spaces_sizes_by_their_logarithm(self):
        # Two machines' sizes combine to 128, 256, 1024:
        # 256 to 1024 is twice as wide as 128 to 256.
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6", gemm([1, 1], [2, 2], [1, 1], sizes=(128, 256)))
        write_run(self.data, "m2", "20260101T000000Z", "hip-t4", gemm([1], [2], [1], sizes=(1024,)))
        svg = self.charts()["medium-gemm-f32.svg"]
        xs = {}
        for n in (128, 256, 1024):
            line = next(ln for ln in svg.splitlines() if f"device, n = {n}:" in ln)
            xs[n] = float(line.split('cx="')[1].split('"')[0])
        self.assertAlmostEqual(xs[1024] - xs[256], 2 * (xs[256] - xs[128]), delta=0.2)

    def test_chart_colour_follows_the_machine_not_the_runtime(self):
        write_run(self.data, "box", "20260101T000000Z", "cuda-t6", gemm([1, 1], [2, 2], [1, 1]))
        write_run(self.data, "box", "20260101T000000Z", "hip-t6", gemm([1, 1], [3, 3], [1, 1]))
        svg = self.charts()["medium-gemm-f32.svg"]
        self.assertNotIn(backends_page.CHART_COLORS[1], svg)       # one machine, one colour
        self.assertIn("box (cuda) · device", svg)                   # the runtime in the label
        self.assertIn("box (hip) · device", svg)
        self.assertIn("box (cuda, hip)", svg)                       # one legend entry

    def test_chart_labels_stay_inside_and_apart(self):
        # One line far above five crowded at the bottom (review of #1041): the
        # crowded labels move up, the lone one keeps its place, all stay in
        # the plot's height, 15 apart.
        write_run(self.data, "a", "20260101T000000Z", "cuda-t6", gemm([1000, 1000], [1, 1], [1, 1]))
        write_run(self.data, "b", "20260101T000000Z", "metal-t8", gemm([1, 1], [1, 1], [1, 1]))
        svg = self.charts()["medium-gemm-f32.svg"]
        ys = sorted(float(ln.split('y="')[1].split('"')[0]) - 4 for ln in svg.splitlines()
                    if ln.startswith("<text") and " · " in ln)
        self.assertEqual(len(ys), 6)
        top = 48
        bottom = 430 - 104
        self.assertTrue(all(top <= y <= bottom for y in ys), ys)
        self.assertTrue(all(b - a >= 15 - 1e-6 for a, b in zip(ys, ys[1:])), ys)
        self.assertAlmostEqual(ys[0], top, delta=0.2)    # the 1000 line's label, at its line

    def test_no_chart_when_nothing_has_a_rate(self):
        rates = {("gemm.n256@host", "f32"): None}
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6", rates)
        self.assertEqual(self.charts(), {})
        self.assertNotIn("img/benchmarks/backends", self.page())

    def test_check_mode_covers_the_charts(self):
        out = Path(self.tmp.name) / "docs" / "benchmarks" / "backends.md"
        out.parent.mkdir(parents=True)
        write_run(self.data, "m1", "20260101T000000Z", "cuda-t6", gemm([1, 1], [2, 2], [1, 1]))
        args = ["--data", str(self.data), "--out", str(out)]
        chart = out.parent.parent / "img" / "benchmarks" / "backends" / "medium-gemm-f32.svg"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(backends_page.main(args), 0)
            self.assertTrue(chart.is_file())
            self.assertEqual(backends_page.main(args + ["--check"]), 0)
            chart.write_text("edited", encoding="utf-8")           # a chart edited by hand
            self.assertEqual(backends_page.main(args + ["--check"]), 1)
            self.assertEqual(backends_page.main(args), 0)
            extra = chart.with_name("old-f32.svg")                 # a chart no table wants
            extra.write_text("<svg/>", encoding="utf-8")
            self.assertEqual(backends_page.main(args + ["--check"]), 1)
            self.assertEqual(backends_page.main(args), 0)
            self.assertFalse(extra.exists())

    def host_only(self, host, sizes=(256, 1024)):
        return {(f"gemm.n{n}@host", "f32"): h for n, h in zip(sizes, host)}

    def test_reference_cpu_row_and_crossover(self):
        # The i7's host-only run is a reference row, first in the table, and each
        # GPU gets a second crossover note against it (issue 1034).
        write_run(self.data, "i7-12700k", "20260101T000000Z", "cpu-t8", self.host_only([100, 200]),
                  sidecar={"accel_device": "", "accel_toolkit": ""})
        write_run(self.data, "jetson-orin", "20260101T000000Z", "cuda-t6", gemm([50, 60], [40, 300], [10, 90]))
        page = self.page()
        table = page.split("## gemm")[1]
        rows = [l for l in table.splitlines() if l.startswith("| i7") or l.startswith("| jetson")]
        self.assertTrue(rows[0].startswith("| i7-12700k (reference) | cpu | host | 100 | 200 |"), rows[0])
        self.assertIn("**jetson-orin, cuda:** against its own CPU, the GPU is faster from n = 1024 up, "
                      "both with the data already in GPU memory and counting the copies to and from the GPU.", page)
        self.assertIn("**jetson-orin, cuda:** against the i7-12700k's CPU, the GPU is faster from n = 1024 up "
                      "with the data already in GPU memory, but slower at every size compared (n = 256 and 1024) counting the copies to and from the GPU.", page)
        self.assertIn("| i7-12700k (reference) | cpu | — | — | openblas |", page)

    def test_reference_is_grey_and_keeps_the_colours(self):
        write_run(self.data, "jetson-orin", "20260101T000000Z", "cuda-t6", gemm([50, 60], [40, 300], [10, 90]))
        before = self.charts()["medium-gemm-f32.svg"]
        write_run(self.data, "i7-12700k", "20260101T000000Z", "cpu-t8", self.host_only([100, 200]))
        after = self.charts()["medium-gemm-f32.svg"]
        self.assertIn(backends_page.REFERENCE_COLOR, after)
        self.assertIn("i7-12700k (cpu, reference)", after)
        # The GPU machine keeps its colour slot.
        self.assertIn(backends_page.CHART_COLORS[0], before)
        self.assertIn(backends_page.CHART_COLORS[0], after)
        self.assertNotIn(backends_page.CHART_COLORS[1], after)

    def test_cpu_run_of_another_machine_is_ignored(self):
        write_run(self.data, "jetson-orin", "20260101T000000Z", "cpu-t6", self.host_only([1, 2]))
        self.assertEqual(backends_page.find_runs(self.data), {})

    def test_legend_wraps_within_the_width(self):
        # The reference and four GPU machines overflow one legend row (review of
        # the reference change): every entry must start and end inside the SVG.
        import re
        write_run(self.data, "i7-12700k", "20260101T000000Z", "cpu-t8", self.host_only([100, 200]))
        for m, rt in (("arduino-ventuno-q", "vulkan"), ("jetson-orin", "cuda"), ("mac-mini-m2", "metal"),
                      ("ryzen-9-8945hs", "hip")):
            write_run(self.data, m, "20260101T000000Z", f"{rt}-t8", gemm([50, 60], [40, 300], [10, 90]))
        svg = self.charts()["medium-gemm-f32.svg"]
        width, height = (int(v) for v in re.search(r'viewBox="0 0 (\d+) (\d+)"', svg).groups())
        rects = [(float(x), float(y)) for x, y in re.findall(r'<rect x="([\d.]+)" y="([\d.]+)" width="12"', svg)]
        texts = {t: (float(x), float(y)) for x, y, t in re.findall(
            r'<text x="([\d.]+)" y="([\d.]+)" font-size="12" fill="#191919">([^<]*\))</text>', svg)}
        self.assertEqual(len(rects), 5)
        self.assertGreater(len({y for _, y in rects}), 1)   # more than one row
        for label, (x, y) in texts.items():
            self.assertLessEqual(x + 7 * len(label), width, label)
            self.assertLess(y, height, label)

    def test_reference_machine_with_a_gpu_has_two_legend_entries(self):
        write_run(self.data, "i7-12700k", "20260101T000000Z", "cpu-t8", self.host_only([100, 200]))
        write_run(self.data, "i7-12700k", "20260101T000000Z", "cuda-t8", gemm([90, 95], [40, 300], [10, 90]))
        svg = self.charts()["medium-gemm-f32.svg"]
        self.assertIn(">i7-12700k (cpu, reference)</text>", svg)
        self.assertIn(">i7-12700k (cuda)</text>", svg)
        self.assertEqual(svg.count('width="12" height="12"'), 2)
        self.assertIn(f'fill="{backends_page.CHART_COLORS[0]}"/>', svg)

    def test_one_class_per_section(self):
        # A newer large session sits beside an older medium one (the Ventuno's,
        # issue 1105): each class has its own section, sessions table, tables
        # and charts, and the medium table keeps the medium session.
        write_run(self.data, "i7-12700k", "20260101T000000Z", "cpu-t8",
                  self.host_only([900, 1000], sizes=(256, 1024)), sidecar={"accel_device": "", "accel_toolkit": ""})
        write_run(self.data, "ventuno", "20260101T000000Z", "vulkan-t4",
                  gemm([100, 110], [11, 17], [10, 16], sizes=(256, 1024)))
        write_run(self.data, "ventuno", "20260301T000000Z", "vulkan-t4",
                  gemm([120, 123], [68, 63], [63, 60], sizes=(1024, 4096)), cls="large")
        runs = backends_page.find_runs(self.data)
        self.assertEqual(list(runs), ["medium", "large"])
        self.assertEqual(runs["medium"][("ventuno", "vulkan")]["session"], "20260101T000000Z")
        self.assertEqual(runs["large"][("ventuno", "vulkan")]["session"], "20260301T000000Z")
        self.assertNotIn(("i7-12700k", "cpu"), runs["large"])
        page = self.page()
        medium, large = page.split("## Medium class")[1].split("## Large class")
        self.assertIn("| ventuno | vulkan | device | 11.0 | 17.0 |", medium)
        self.assertNotIn("68.0", medium)
        self.assertIn("| ventuno | vulkan | device | 68.0 | 63.0 |", large)
        self.assertNotIn("n = 256", large)
        # No reference in the large class, so no note against it there.
        self.assertIn("against the i7-12700k's CPU", medium)
        self.assertNotIn("against the i7-12700k's CPU", large)
        self.assertEqual(sorted(self.charts()), ["large-gemm-f32.svg", "medium-gemm-f32.svg"])

    def test_a_size_one_side_did_not_run_is_named(self):
        # Faster at both shared sizes, and the GPU also ran n = 4096, which the
        # reference did not: the rule keeps "faster only at", and the note
        # names 4096 as not compared (issue 1105).
        write_run(self.data, "i7-12700k", "20260101T000000Z", "cpu-t8",
                  self.host_only([100, 100], sizes=(1024, 2048)), sidecar={"accel_device": "", "accel_toolkit": ""})
        write_run(self.data, "gpu", "20260101T000000Z", "cuda-t6",
                  gemm([1, 1, 1], [200, 300, 400], [1, 1, 1], sizes=(1024, 2048, 4096)))
        self.assertIn("**gpu, cuda:** against the i7-12700k's CPU, the GPU is faster only at n = 1024 and 2048 "
                      "(n = 4096 not compared) with the data already in GPU memory", self.page())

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
