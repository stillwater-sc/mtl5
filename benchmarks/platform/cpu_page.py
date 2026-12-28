#!/usr/bin/env python3
"""Write docs/benchmarks/unified-memory-cpus.md from the published CPU sessions.

The page compares the CPUs of the machines whose GPU shares the CPU's memory
(the machines that run MTL5's device backends) with one reference machine,
the i7-12700K. For each machine it reads the newest `mtl5_bench` session that
holds all three CPU variants (native, native-fast, blas), and writes:

- the sessions, with the commit each ran at;
- each machine's measured peaks (vector FMA and DRAM bandwidth);
- the geometric mean, over a fixed set of operations, of each machine's rate
  as a multiple of the reference's;
- one table per operation, with every variant at 1 thread and at all the
  cores the session used.

The page is never edited by hand: rerun this script after a new session, and
`--check` fails when the committed page differs from what the data gives
(issue 1034).
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "benchmarks" / "data"
DEFAULT_OUT = ROOT / "docs" / "benchmarks" / "unified-memory-cpus.md"
REPO_TREE = "https://github.com/stillwater-sc/mtl5/tree/main/benchmarks/data"

REFERENCE = "i7-12700k"
# The machines compared with the reference, and the GPU that shares each one's
# memory. The order is the page's row order, after the reference.
MACHINES = (
    ("ryzen-9-8945hs", "AMD Radeon 780M"),
    ("mac-mini-m2", "Apple M2, 10-core GPU"),
    ("jetson-orin", "NVIDIA Orin (Ampere)"),
    ("arduino-ventuno-q", "Qualcomm Adreno 623"),
)
# Each machine's CPU, named here: an Arm sidecar's cpu_brand is often a part
# number ("0xd4b") or a generic "ARMv8 Processor".
CPUS = {
    "i7-12700k": "Intel Core i7-12700K (Alder Lake), 8 P-cores",
    "ryzen-9-8945hs": "AMD Ryzen 9 8945HS (Zen 4), 8 cores",
    "mac-mini-m2": "Apple M2, 4 performance + 4 efficiency cores",
    "jetson-orin": "NVIDIA Orin, 6 Cortex-A78AE",
    "arduino-ventuno-q": "Qualcomm QCS8300, 4 Cortex-A78C (+ 4 A55, not used)",
}
# The standard card's class (issue 885): its problems are the same size on
# every machine, so the rates compare.
CLASS = "medium"
VARIANTS = ("native", "native-fast", "blas")
RUN_RE = re.compile(r"^(?P<label>[a-z][a-z-]*)-t(?P<t>\d+)\.json$")

# The operations compared: (area, op, dtype, title). They span the kinds of
# work the card measures: compute-bound dense kernels, bandwidth-bound ones, the
# dense factorizations and eigensolvers, and the sparse kernels.
OPS = (
    ("blas3", "gemm", "f64", "gemm, f64"),
    ("blas3", "gemm", "f32", "gemm, f32"),
    ("blas3", "trsm", "f64", "trsm, f64"),
    ("blas2", "gemv", "f64", "gemv, f64"),
    ("blas1", "dot", "f64", "dot, f64"),
    ("factor", "lu", "f64", "LU, f64"),
    ("factor", "cholesky", "f64", "Cholesky, f64"),
    ("factor", "qr", "f64", "QR, f64"),
    ("eigen", "eigenvalue_symmetric", "f64", "symmetric eigenvalues, f64"),
    ("eigen", "svd", "f64", "SVD, f64"),
    ("sparse", "spmv", "f64", "spmv, f64"),
    ("direct", "supernodal_ldlt", "f64", "supernodal LDLᵀ, f64"),
)

# Measured explanations of a machine's numbers, printed under an operation's
# table: {(area, op, dtype): [(machine, condition, text)]}. A note is printed
# only when its machine is on the page and condition(session, key) holds for
# that machine's session, so it cannot outlive the numbers it explains.
#
# Issue 1063: the Ryzen 9's OpenBLAS (the official Windows binary) runs its
# factorizations slower on 8 threads than on 1 at the medium card's sizes.
def blas_slower_on_all_cores_windows_openblas(session, key):
    """The blas build's all-core rate is below its 1-thread rate, that 1-thread
    run used one library thread (blas_vendor_threads=1, not unknown), and the
    build is OpenBLAS on Windows."""
    one, full = rate(session, "blas", 1, key), rate(session, "blas", session["threads"], key)
    sc = session["runs"][("blas", session["threads"])]["sidecar"]
    base = session["runs"][("blas", 1)]["sidecar"]
    return (one is not None and full is not None and full < one
            and base.get("blas_vendor_threads") == "1"
            and sc.get("blas_vendor") == "openblas" and sc.get("os_name") == "Windows")


_OPENBLAS_WINDOWS = (
    "ryzen-9-8945hs",
    blas_slower_on_all_cores_windows_openblas,
    "**ryzen-9-8945hs, blas, all cores:** slower than its own 1-thread rate. The official "
    "OpenBLAS Windows binary's factorizations take milliseconds longer per call at 8 threads "
    "than at 1, more than the card's sizes can amortize; MKL on the same machine scales from "
    "n = 256, and OpenBLAS on the i7 does not slow down at the card's sizes. See [LAPACK thread scaling on Windows](lapack-thread-scaling.md) (issue 1063).",
)
OP_NOTES = {
    ("factor", "lu", "f64"): [_OPENBLAS_WINDOWS],
    ("factor", "cholesky", "f64"): [_OPENBLAS_WINDOWS],
    ("factor", "qr", "f64"): [_OPENBLAS_WINDOWS],
    ("eigen", "eigenvalue_symmetric", "f64"): [_OPENBLAS_WINDOWS],
    ("eigen", "svd", "f64"): [_OPENBLAS_WINDOWS],
}


# Issue 1203: a BLAS build runs level 1 through MTL5's own loops (issue 773), so
# its blas1 rows time MTL5's SIMD backend, not the library. platform.sh built
# the blas variant without Highway until issue 1203; those sessions' sidecars
# say simd_backend=scalar, and their blas1 rows are MTL5's scalar loop.
def scalar_blas_machines(present):
    """The machines whose blas runs on the page recorded simd_backend=scalar."""
    return [s["machine"] for s in present
            if any(s["runs"][("blas", t)]["sidecar"].get("simd_backend") == "scalar"
                   for t in (1, s["threads"]))]


def scalar_blas_note(machines):
    return (f"**blas on {', '.join(machines)}:** MTL5's own scalar loop, not the BLAS library. "
            "A BLAS build runs level 1 through MTL5's loops (issue 773), and these sessions' "
            "blas builds had no SIMD backend (`simd_backend=scalar`). platform.sh builds the "
            "blas variant with Highway since issue 1203.")


def read_sidecar(path):
    out = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                out.setdefault(k.strip(), v.strip())
    return out


def load_run(json_path):
    """One variant at one thread count: {probes, sidecar, shapes, results},
    where results maps (area, op, dtype) to {"gflops": x}, {"fail": True} or
    {"unmeasured": True}. None if the file cannot be read."""
    try:
        doc = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    results, shapes = {}, {}
    for r in doc.get("results", []):
        key = (r.get("area"), r.get("op"), r.get("dtype"))
        ok = bool((r.get("check") or {}).get("ok")) and not r.get("error")
        g = r.get("gflops")
        if not ok:
            results[key] = {"fail": True}
        elif isinstance(g, (int, float)) and math.isfinite(g) and g > 0:
            results[key] = {"gflops": float(g)}
        else:
            results[key] = {"unmeasured": True}
        shapes[key] = r.get("shape", "")
    return {
        "probes": doc.get("probes") or {},
        "cls": doc.get("class", ""),
        "sidecar": read_sidecar(json_path.with_name(json_path.name + ".sysinfo")),
        "results": results,
        "shapes": shapes,
    }


def find_sessions(data):
    """{machine: session} for the reference and each compared machine: the
    newest session of the standard class that holds every CPU variant at 1
    thread and at one more thread count. A session is {machine, session, threads, runs}, where runs
    maps (variant, threads) to load_run's dict."""
    out = {}
    for machine in (REFERENCE,) + tuple(m for m, _ in MACHINES):
        base = Path(data) / machine / "mtl5_bench"
        if not base.is_dir():
            continue
        for sdir in sorted((p for p in base.iterdir() if p.is_dir()), reverse=True):
            files = {}
            for f in sdir.glob("*.json"):
                m = RUN_RE.match(f.name)
                if m and m["label"] in VARIANTS:
                    files[(m["label"], int(m["t"]))] = f
            counts = {t for (_, t) in files}
            # The highest thread count above 1 that every variant ran at.
            full = sorted(t for t in counts if t > 1 and all((v, t) in files for v in VARIANTS))
            if not full or not all((v, 1) in files for v in VARIANTS):
                continue
            threads = full[-1]
            runs = {(v, t): load_run(files[(v, t)]) for v in VARIANTS for t in (1, threads)}
            if any(r is None or r["cls"] != CLASS for r in runs.values()):
                continue
            out[machine] = {"machine": machine, "session": sdir.name, "threads": threads, "runs": runs}
            break
    return out


def fmt(v):
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def rate(session, variant, threads, key):
    cell = session["runs"][(variant, threads)]["results"].get(key)
    return cell["gflops"] if cell and "gflops" in cell else None


def cell_text(session, variant, threads, key, bold=False):
    cell = session["runs"][(variant, threads)]["results"].get(key)
    if cell is None:
        return "n/a"
    if "fail" in cell:
        return "FAIL"
    if "unmeasured" in cell:
        return "—"
    t = fmt(cell["gflops"])
    return f"**{t}**" if bold else t


def ordered(sessions):
    return [sessions[m] for m in (REFERENCE,) + tuple(m for m, _ in MACHINES) if m in sessions]


def gpu_of(machine):
    return dict(MACHINES).get(machine, "— (reference)")


def clocks(sidecar):
    """The clock policy in a word: the sidecar has the whole description."""
    policy = sidecar.get("clock_policy", "")
    return "not pinned (preliminary)" if not policy or "not applied" in policy else "pinned"


def blas_threads(session):
    """The blas build's library thread count in the 1-thread run, as the
    sidecar records it: an int (0 for a library MTL5 does not identify, such
    as Accelerate, which runs on as many cores, or units, as it likes), or
    None when the sidecar does not say or says "unknown"."""
    v = session["runs"][("blas", 1)]["sidecar"].get("blas_vendor_threads", "")
    return int(v) if v.isdigit() else None


def blas_of(sidecar):
    """The blas build's library. blas_vendor names only the vendors whose
    thread count MTL5 caps, so it is empty for Accelerate, the BLAS CMake
    finds on macOS."""
    if sidecar.get("blas_vendor"):
        return sidecar["blas_vendor"]
    return "Accelerate" if sidecar.get("os_name") == "macOS" else "system BLAS"


def sessions_table(sessions):
    lines = ["| machine | CPU | GPU sharing its memory | threads | clocks | BLAS | commit | session |",
             "|---|---|---|---:|---|---|---|---|"]
    for s in ordered(sessions):
        sc = s["runs"][("blas", s["threads"])]["sidecar"]
        url = f"{REPO_TREE}/{s['machine']}/mtl5_bench/{s['session']}"
        lines.append("| " + " | ".join([
            s["machine"], CPUS.get(s["machine"], sc.get("cpu_brand", "?")), gpu_of(s["machine"]),
            f"1, {s['threads']}", clocks(sc), blas_of(sc),
            f"`{sc.get('git_commit', '?')[:12]}`", f"[{s['session']}]({url})",
        ]) + " |")
    commits = {s["runs"][("blas", s["threads"])]["sidecar"].get("git_commit", "?")[:12] for s in sessions.values()}
    out = lines + [""]
    for s in ordered(sessions):
        n = blas_threads(s)
        if n is None:
            out += [f"- **{s['machine']}: the blas build's thread count is not known** (the sidecar's "
                    f"`blas_vendor_threads` is missing or `unknown`), so its 1-thread blas column may not be "
                    f"single-threaded.", ""]
        elif n == 0:
            out += [f"- **{s['machine']}: the blas build's 1-thread runs are not single-threaded.** MTL5 cannot "
                    f"set its BLAS library's thread count (`blas_vendor_threads=0` in the sidecar), so the "
                    f"library uses what it chooses at every thread count. Its 1-thread blas column, and its "
                    f"1-thread blas ratio to the i7, measure the library, not one core.", ""]
        elif n != 1:
            out += [f"- **{s['machine']}: the blas build's 1-thread runs used {n} library threads** "
                    f"(`blas_vendor_threads={n}` in the sidecar), so its 1-thread blas column is not "
                    f"single-threaded.", ""]
    if len(commits) > 1:
        out += ["- **The sessions ran at different commits**, so a difference between two machines may be a "
                "change in MTL5, not in the hardware.", ""]
    return out


def ceilings_table(sessions):
    ref = sessions.get(REFERENCE)
    lines = ["| machine | threads | FMA peak f64 | FMA peak f32 | DRAM bandwidth (GB/s) | f64 peak × i7 | bandwidth × i7 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for s in ordered(sessions):
        for t in (1, s["threads"]):
            p = s["runs"][("blas", t)]["probes"]
            f64, f32, bw = (p.get("fma_peak_f64_gflops"), p.get("fma_peak_f32_gflops"),
                            p.get("bandwidth_gbytes_per_s"))
            rp = rb = "—"
            if ref is not None:
                rt = 1 if t == 1 else ref["threads"]
                q = ref["runs"][("blas", rt)]["probes"]
                if f64 and q.get("fma_peak_f64_gflops"):
                    rp = f"{f64 / q['fma_peak_f64_gflops']:.2f}"
                if bw and q.get("bandwidth_gbytes_per_s"):
                    rb = f"{bw / q['bandwidth_gbytes_per_s']:.2f}"
            lines.append("| " + " | ".join([
                s["machine"], str(t), fmt(f64) if f64 else "—", fmt(f32) if f32 else "—",
                fmt(bw) if bw else "—", rp, rb]) + " |")
    return lines + [""]


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def ratio_table(sessions):
    """Per machine, variant and thread mode: the geometric mean over OPS of the
    machine's rate divided by the reference's, in the same variant and mode
    (1 thread, or each machine's full thread count). An operation that either
    side ran but one failed or did not measure is left out of that mean, and
    counted; one neither ran is not counted."""
    ref = sessions.get(REFERENCE)
    if ref is None:
        return []
    head = ["machine"] + [f"{v}, 1 thread" for v in VARIANTS] + [f"{v}, all cores" for v in VARIANTS]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for s in ordered(sessions):
        if s["machine"] == REFERENCE:
            continue
        cells = []
        for mode in ("one", "all"):
            for v in VARIANTS:
                t, rt = (1, 1) if mode == "one" else (s["threads"], ref["threads"])
                xs, miss = [], 0
                for area, op, dt, _ in OPS:
                    key = (area, op, dt)
                    a, b = rate(s, v, t, key), rate(ref, v, rt, key)
                    if a and b:
                        xs.append(a / b)
                    elif key in s["runs"][(v, t)]["results"] or key in ref["runs"][(v, rt)]["results"]:
                        miss += 1   # run on one side, but failed or unmeasured on one
                g = geomean(xs)
                # The count is kept when nothing is left to average, so a row of
                # failures reads differently from operations neither side ran.
                cells.append(("—" if g is None else f"{g:.2f}") + (f" ({miss} left out)" if miss else ""))
        lines.append(f"| {s['machine']} | " + " | ".join(cells) + " |")
    return lines + [""]


def op_table(sessions, key):
    present = [s for s in ordered(sessions)
               if any(key in s["runs"][(v, t)]["results"] for v in VARIANTS for t in (1, s["threads"]))]
    if not present:
        return []
    head = ["machine"] + [f"{v}, 1 thread" for v in VARIANTS] + [f"{v}, all cores" for v in VARIANTS]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for s in present:
        cells = []
        for t in (1, s["threads"]):
            rates = {v: rate(s, v, t, key) for v in VARIANTS}
            best = max((r, v) for v, r in rates.items() if r) if any(rates.values()) else (None, None)
            cells += [cell_text(s, v, t, key, bold=(v == best[1])) for v in VARIANTS]
        lines.append(f"| {s['machine']} | " + " | ".join(cells) + " |")
    shapes = sorted({s["runs"][(v, t)]["shapes"].get(key, "") for s in present for v in VARIANTS
                     for t in (1, s["threads"])} - {""})
    out = lines + [""]
    if shapes:
        out += ["Problem: " + ", ".join(f"`{x}`" for x in shapes) + ".", ""]
    by_machine = {s["machine"]: s for s in present}
    out += [f"- {text}" for m, holds, text in OP_NOTES.get(key, ())
            if m in by_machine and holds(by_machine[m], key)]
    if key[0] == "blas1":
        scalar = scalar_blas_machines(present)
        if scalar:
            out.append(f"- {scalar_blas_note(scalar)}")
    if out[-1] != "":
        out.append("")
    return out


HEADER = """\
# Unified-memory CPUs against the i7-12700K

<!-- Generated by benchmarks/platform/cpu_page.py from benchmarks/data (issue 1034). Do not edit by hand. -->

The machines that run MTL5's device backends have a GPU that shares the CPU's
memory: the Ryzen 9 8945HS (Radeon 780M), the Mac mini M2, the Jetson Orin and
the Arduino Ventuno Q (Adreno 623). This page compares their CPUs with the
i7-12700K, the reference machine. [Device backends against the
host](backends.md) compares their GPUs.

Every number comes from the machine's newest `mtl5_bench` session that holds
the three CPU builds, in GFLOP/s, and every result was checked against a
long-double reference. The machine cards ([Benchmark Systems](systems.md)) have
every operation; this page takes a fixed set of them.

| build | what it measures |
|---|---|
| native | MTL5's generic code, built for the machine (`-march=native` where safe) |
| native-fast | MTL5 with its SIMD kernels (Highway) |
| blas | the system BLAS and LAPACK (OpenBLAS, or Accelerate on macOS) where MTL5 dispatches to them |

- **1 thread** and **all cores**: each session ran at 1 thread and at the cores
  its machine profile uses (the Sessions table gives the count). On the
  hybrid parts that is the performance cores only, except on the Mac mini,
  where macOS allows no pinning and the count is all 8 cores.
- **× i7** is the machine's rate divided by the i7's, in the same build at
  1 thread, or at each machine's full count.
- **Clock policy:** a session whose clocks were not pinned (no root on the
  machine, or macOS) is preliminary; its numbers can move with the governor.
- **n/a** marks an operation the session did not run; **FAIL** a result that
  failed its check; **—** a result that passed its check but has no rate. The
  fastest build at each thread count is in bold.
"""


def render(sessions):
    out = [HEADER]
    if REFERENCE not in sessions or len(sessions) < 2:
        out.append("The reference session or every compared machine's session is missing.\n")
        return "\n".join(out)
    out += ["## Sessions", ""] + sessions_table(sessions)
    out += ["## Measured peaks", "",
            "The session's probes (the blas build's): the cores' vector FMA throughput in GFLOP/s, and the "
            "DRAM read bandwidth. They bound MTL5's own builds, not every library: one that runs on other "
            "units can pass the FMA peak, as Accelerate's gemm does on the Mac mini, on the M2's matrix "
            "units.", ""] + ceilings_table(sessions)
    out += ["## Against the i7, in one number", "",
            "The geometric mean over the operations below of each machine's rate as a multiple of the "
            "i7's, per build. Above 1 is faster than the i7.", ""] + ratio_table(sessions)
    for area, op, dt, title in OPS:
        t = op_table(sessions, (area, op, dt))
        if t:
            out += [f"## {title}", ""] + t
    return "\n".join(out).rstrip() + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(DEFAULT_DATA), help="benchmarks/data (default: the repository's)")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="the page (default: docs/benchmarks/unified-memory-cpus.md)")
    ap.add_argument("--check", action="store_true", help="exit 1 if the page differs from what the data gives")
    args = ap.parse_args(argv)
    sessions = find_sessions(args.data)
    text = render(sessions)
    out = Path(args.out)
    if args.check:
        if (out.read_text(encoding="utf-8") if out.is_file() else None) != text:
            print(f"{out} is stale: run python3 benchmarks/platform/cpu_page.py", file=sys.stderr)
            return 1
        print(f"{out} is up to date")
        return 0
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(sessions)} machine(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
