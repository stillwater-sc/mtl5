#!/usr/bin/env python3
"""Generate docs/benchmarks/backends.md from the device sessions in benchmarks/data (#1034).

A device session is an mtl5_bench run of a device variant (cuda, metal, hip:
benchmarks/platform.sh --variants ...), whose `accel` entries time each operation
at several sizes in four memory spaces: host, device, shared and copy. For every
machine and device variant this script takes the newest session, and in it the
run at the most threads, and writes one table per operation and element type:
rows are machine, runtime and memory space, columns are sizes, cells are GFLOP/s.

    python3 benchmarks/platform/backends_page.py            # rewrite the page
    python3 benchmarks/platform/backends_page.py --check    # exit 1 if it is stale

The page is generated: edit this script, never the page. Standard library only.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "benchmarks" / "data"
DEFAULT_OUT = ROOT / "docs" / "benchmarks" / "backends.md"
REPO_TREE = "https://github.com/stillwater-sc/mtl5/tree/main/benchmarks/data"

DEVICE_LABELS = ("cuda", "metal", "hip")
KERNELS = (("gemm", "gemm (`mult`, C = A B)"), ("gemv", "gemv (`mult`, y = A x)"),
           ("lu", "LU factorization (`lu_factor`)"), ("cholesky", "Cholesky factorization (`cholesky_factor`)"))
DTYPES = ("f32", "f64")
SPACES = ("host", "device", "shared", "copy")
OP_RE = re.compile(r"^(?P<kernel>[a-z_]+)\.n(?P<n>\d+)@(?P<space>[a-z]+)$")
RUN_RE = re.compile(r"^(?P<label>[a-z][a-z-]*)-t(?P<t>\d+)\.json$")


def read_sidecar(path):
    out = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                out.setdefault(k.strip(), v.strip())
    return out


def find_runs(data):
    """{(machine_dir, label): run} for the newest session of each device variant.

    A run is a dict: machine (display name), machine_dir, label, session, threads,
    sidecar, and results {(kernel, dtype, n, space): cell}, where a cell is
    {"gflops": float} or {"fail": True} or {"skipped": reason}."""
    candidates = {}
    for json_path in sorted(Path(data).glob("*/mtl5_bench/*/*.json")):
        m = RUN_RE.match(json_path.name)
        if not m or m["label"] not in DEVICE_LABELS:
            continue
        key = (json_path.parents[2].name, m["label"])
        candidates.setdefault(key, []).append(((json_path.parent.name, int(m["t"])), json_path))
    # The newest run that has accel results: a newer file without any (a run
    # made outside platform.sh) does not hide an older one that has them.
    runs = {}
    for key, cands in candidates.items():
        for _, json_path in sorted(cands, reverse=True):
            run = load_run(json_path)
            if run is not None:
                runs[key] = run
                break
    return runs


def load_run(json_path):
    try:
        doc = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    results = {}
    for r in doc.get("results", []):
        if r.get("area") != "accel":
            continue
        m = OP_RE.match(r.get("op", ""))
        if not m:
            continue
        key = (m["kernel"], r.get("dtype"), int(m["n"]), m["space"])
        ok = bool((r.get("check") or {}).get("ok")) and not r.get("error")
        g = r.get("gflops")
        if not ok:
            results[key] = {"fail": True}
        elif isinstance(g, (int, float)) and math.isfinite(g) and g > 0:
            results[key] = {"gflops": float(g)}
        else:
            # mtl5_bench writes null for a rate it could not compute: a passed
            # check without a measurement, never a rate of zero.
            results[key] = {"unmeasured": True}
    for s in doc.get("skipped", []):
        if s.get("area") != "accel":
            continue
        m = OP_RE.match(s.get("op", ""))
        if m:
            results[(m["kernel"], s.get("dtype"), int(m["n"]), m["space"])] = {"skipped": s.get("reason", "")}
    if not results:
        return None
    m = RUN_RE.match(json_path.name)
    return {
        # The data directory's name: the slug the machine's other pages use
        # (a run without --machine records the CPU brand in the JSON).
        "machine": json_path.parents[2].name,
        "machine_dir": json_path.parents[2].name,
        "label": m["label"],
        "session": json_path.parent.name,
        "threads": int(m["t"]),
        "cls": doc.get("class", ""),
        "sidecar": read_sidecar(json_path.with_name(json_path.name + ".sysinfo")),
        "results": results,
    }


def fmt(v):
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def cell_text(cell, bold):
    if cell is None:
        return ""
    if "fail" in cell:
        return "FAIL"
    if "skipped" in cell:
        return "n/a"
    if "unmeasured" in cell:
        return "—"
    t = fmt(cell["gflops"])
    return f"**{t}**" if bold else t


def crossover(run, kernel, dtype, space, sizes):
    """The smallest measured n from which `space` beats host at every larger
    size, or None. A size where either side failed its check, or was not
    measured, settles nothing, so no crossover is claimed across it."""
    first = None
    for n in sizes:
        h = run["results"].get((kernel, dtype, n, "host"))
        d = run["results"].get((kernel, dtype, n, space))
        if h is None and d is None:
            continue   # a size this run does not have (another machine's column)
        won = bool(h and d and "gflops" in h and "gflops" in d and d["gflops"] > h["gflops"])
        if won and first is None:
            first = n
        elif not won:
            first = None
    return first


def any_win(run, kernel, dtype, space, sizes):
    """Whether `space` beats host, both checked, at any measured size."""
    for n in sizes:
        h = run["results"].get((kernel, dtype, n, "host"), {})
        d = run["results"].get((kernel, dtype, n, space), {})
        if "gflops" in h and "gflops" in d and d["gflops"] > h["gflops"]:
            return True
    return False


def table(runs, kernel, dtype):
    keys = [k for k in sorted(runs) if any(kk[0] == kernel and kk[1] == dtype for kk in runs[k]["results"])]
    if not keys:
        return []
    sizes = sorted({kk[2] for k in keys for kk in runs[k]["results"] if kk[0] == kernel and kk[1] == dtype})
    lines = ["| machine | runtime | space | " + " | ".join(f"n = {n}" for n in sizes) + " |",
             "|---|---|---|" + "---:|" * len(sizes)]
    notes = []
    for k in keys:
        unmeasured = {}   # reason -> spaces whose every size was skipped
        run = runs[k]
        res = run["results"]
        # Bold the fastest space at each size, per machine.
        fastest = {}
        for n in sizes:
            rates = [(res[(kernel, dtype, n, s)]["gflops"], s) for s in SPACES
                     if "gflops" in res.get((kernel, dtype, n, s), {})]
            if rates:
                fastest[n] = max(rates)[1]
        for s in SPACES:
            row = [res.get((kernel, dtype, n, s)) for n in sizes]
            if all(c is None for c in row):
                continue
            if all(c is None or "skipped" in c for c in row):
                # A space with nothing measured is a note, not a row of n/a.
                unmeasured.setdefault(next(c["skipped"] for c in row if c is not None), []).append(s)
                continue
            cells = [cell_text(c, fastest.get(n) == s) for c, n in zip(row, sizes)]
            lines.append(f"| {run['machine']} | {run['label']} | {s} | " + " | ".join(cells) + " |")
        for reason, spaces in unmeasured.items():
            names = spaces[0] if len(spaces) == 1 else ", ".join(spaces[:-1]) + " and " + spaces[-1]
            notes.append(f"**{run['machine']}, {run['label']}:** {names} not measured ({reason}).")
        parts = []
        for s, what in (("device", "in device memory"), ("copy", "with the copies")):
            if not any("gflops" in res.get((kernel, dtype, n, s), {}) for n in sizes):
                continue
            n0 = crossover(run, kernel, dtype, s, sizes)
            if n0:
                parts.append(f"{what} from n = {n0} on")
            elif any_win(run, kernel, dtype, s, sizes):
                # A win that a larger size does not keep (or cannot confirm).
                parts.append(f"{what} at some sizes, with no crossover that holds to the largest size")
            else:
                parts.append(f"{what} at no size measured")
        if parts:
            notes.append(f"**{run['machine']}, {run['label']}:** the GPU beats the host " + "; ".join(parts) + ".")
    out = lines + [""]
    if notes:
        out += [f"- {n}" for n in notes] + [""]
    return out


def provenance(runs):
    lines = ["| machine | runtime | device | toolkit | host library | threads | class | commit | session |",
             "|---|---|---|---|---|---:|---|---|---|"]
    for k in sorted(runs):
        r = runs[k]
        sc = r["sidecar"]
        # accel_host_library names the library even where MTL5 cannot name the
        # vendor (Accelerate); older sidecars have only blas_vendor.
        host_lib = sc.get("accel_host_library") or sc.get("blas_vendor") or "MTL5 generic"
        url = f"{REPO_TREE}/{r['machine_dir']}/mtl5_bench/{r['session']}"
        lines.append("| " + " | ".join([
            r["machine"], r["label"], sc.get("accel_device", "?"), sc.get("accel_toolkit", "?"), host_lib,
            str(r["threads"]), r["cls"], f"`{sc.get('git_commit', '?')[:12]}`", f"[{r['session']}]({url})",
        ]) + " |")
    return lines + [""]


HEADER = """\
# Device backends against the host

<!-- Generated by benchmarks/platform/backends_page.py from benchmarks/data (#1034). Do not edit by hand. -->

Each table compares one operation on a machine's GPU with the same operation on
its CPU. Every number comes from an `mtl5_bench` session of a device build
(`benchmarks/platform.sh --variants cuda`, `metal` or `hip`), in GFLOP/s, and
every result was checked against a long-double reference. The fastest memory
space at each size is in bold.

| space | operands | what is timed |
|---|---|---|
| host | host memory | the host path in the same binary: the system BLAS/LAPACK where the build found one, else MTL5's generic code |
| device | device memory | the GPU operation only |
| shared | shared (managed) memory | the GPU operation, including any page migration |
| copy | host memory | copy to the device, the operation, copy the result back |

- **Threads:** each machine's newest session is shown, at the highest thread
  count published in it; the Sessions table gives the count.
- **A factorization's GPU time includes MTL5's checks:** the copy of the input
  it keeps, and reading the diagonal back to decide whether the host must
  finish it (see the backend pages under Architecture).
- **n/a** marks a size the runtime was not run at (a space with no size run,
  such as Metal's `f64`, is a note under its table); **FAIL** a result that failed its check; **—** a result that passed its
  check but has no rate. A size with any of these settles no crossover.

To add a machine, run a device variant there and publish the session
(`benchmarks/README.md`), then rerun this script.
"""


def render(runs):
    out = [HEADER]
    if not runs:
        out.append("No device sessions are published yet.\n")
        return "\n".join(out)
    out += ["## Sessions", ""] + provenance(runs)
    for kernel, title in KERNELS:
        for dtype in DTYPES:
            t = table(runs, kernel, dtype)
            if t:
                out += [f"## {title}, {dtype}", ""] + t
    return "\n".join(out).rstrip() + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(DEFAULT_DATA), help="benchmarks/data (default: the repository's)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="the page (default: docs/benchmarks/backends.md)")
    ap.add_argument("--check", action="store_true", help="exit 1 if the page differs from what the data gives")
    args = ap.parse_args(argv)
    text = render(find_runs(args.data))
    out = Path(args.out)
    if args.check:
        current = out.read_text(encoding="utf-8") if out.is_file() else ""
        if current != text:
            print(f"{out} is stale: run python3 benchmarks/platform/backends_page.py", file=sys.stderr)
            return 1
        print(f"{out} is up to date")
        return 0
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(find_runs(args.data))} device run(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
