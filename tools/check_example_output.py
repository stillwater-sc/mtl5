#!/usr/bin/env python3
"""Check the examples' published output against what they print now (issue 1105).

Two things are written once and never re-run in CI otherwise:

  * the JSON traces the docs site animates (docs-site/src/data/traces/, from
    tools/regen_example_traces.sh, #933). docs-site's `npm test` checks each
    caption against its committed trace; this checks the committed trace
    against the example's output, so a library change that moves an example's
    numbers cannot leave a stale trace behind;
  * the conclusions of the UKF examples (#957) and of the multigrid example
    (#948): sentences fixed in the code or in the docs that must stay true of
    the numbers the example prints.

    python3 tools/check_example_output.py [build-dir]     (default: build)

The build directory must have the examples built (MTL5_BUILD_EXAMPLES=ON, the
default). Numbers in a trace are compared with a relative tolerance of 1e-6
and an absolute one of 1e-10, so that a residual at rounding level may differ
in its digits; everything else (keys, strings, integers, lengths) must match.
The claims are checked on the values the example prints. Values that rounding
magnifies (the bearing-only UKF's float32 filters) differ between compilers, so
only the pattern the docs draw from them is checked. CI runs this on one Linux
GCC build.

Exit: 0 when everything matches, 1 when something does not, 2 on bad usage.
"""
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "docs-site" / "src" / "data" / "traces"
REGEN = ROOT / "tools" / "regen_example_traces.sh"
REL, ABS = 1e-6, 1e-10


def traced_examples():
    """(target, trace name) pairs, from regen_example_traces.sh: one list."""
    return re.findall(r'^\s*"(example_[a-z0-9_]+):([a-z0-9_]+)"', REGEN.read_text(), re.M)


def find_exe(build, target):
    for d in (build / "examples" / "Release", build / "examples"):
        for c in (d / target, d / (target + ".exe")):
            if c.is_file():
                return c
    return None


def diff_json(a, b, path="$"):
    """The first difference between two parsed JSON values, or None."""
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str):
        # type() as well: True == 1 in Python, but a bool turned number is a change.
        return None if type(a) is type(b) and a == b else f"{path}: {b!r} in the trace, {a!r} now"
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            return None if a == b else f"{path}: {b} in the trace, {a} now"
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return None
        if math.isinf(fa) or math.isinf(fb):   # the tolerance below would accept inf against a finite value
            return None if fa == fb else f"{path}: {b!r} in the trace, {a!r} now"
        if abs(fa - fb) <= REL * max(abs(fa), abs(fb)) + ABS:
            return None
        return f"{path}: {b!r} in the trace, {a!r} now"
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: {len(b)} entries in the trace, {len(a)} now"
        for i, (x, y) in enumerate(zip(a, b)):
            d = diff_json(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return f"{path}: keys {sorted(set(b) ^ set(a))} differ"
        for k in a:
            d = diff_json(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    return f"{path}: {type(b).__name__} in the trace, {type(a).__name__} now"


def run(exe, *args):
    p = subprocess.run([str(exe), *args], capture_output=True, text=True, timeout=1800)
    if p.returncode != 0:
        raise RuntimeError(f"{exe.name} exited {p.returncode}: {p.stderr.strip()[-400:]}")
    return p.stdout


def check_traces(build):
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        for target, name in traced_examples():
            exe = find_exe(build, target)
            if exe is None:
                problems.append(f"{target}: not built in {build}")
                continue
            out = Path(tmp) / f"{name}.json"
            try:
                run(exe, "--trace", str(out))
            except RuntimeError as e:
                problems.append(str(e))
                continue
            d = diff_json(json.loads(out.read_text()), json.loads((TRACES / f"{name}.json").read_text()))
            if d:
                problems.append(f"{name}.json is stale ({d}): run tools/regen_example_traces.sh")
    return problems


# -- the claims ---------------------------------------------------------------
# Each takes the example's output and returns the claims that do not hold.

def multigrid_sizes():
    """The sizes multigrid_poisson.cpp sweeps: its `for (std::size_t n : {...})`."""
    src = (ROOT / "examples" / "phase13_krylov_multigrid" / "multigrid_poisson.cpp").read_text()
    m = re.search(r"for \(std::size_t n : \{([0-9, ]+)\}\)", src)
    return [int(v) for v in m.group(1).split(",")] if m else []


def multigrid_claims(out, sizes=None):
    bad = []
    # "Only the symmetric smoother with the exact coarse solve gives a symmetric
    # B (to rounding)": that row's asymmetry at rounding level, the others not.
    rows = re.findall(r"^\s*(gauss_seidel|symmetric_gauss_seidel)\s+(100 GS sweeps|exact \(LU\))\s+(\S+)\s+\d+",
                      out, re.M)
    if len(rows) != 4:
        return [f"expected the 4-row symmetry table, found {len(rows)} rows"]
    for sm, cs, asym in rows:
        sym = sm == "symmetric_gauss_seidel" and cs == "exact (LU)"
        if sym != (float(asym) < 1e-12):
            bad.append(f"{sm} with {cs}: ||B - B^T||/||B|| = {asym}, but the text says it is "
                       f"{'' if sym else 'not '}symmetric to rounding")
    # "CG finishes in (n + 1) / 2 = 32 steps" for f = 1, and f = x "takes up to n".
    m = re.search(r"f = 1:\s+(\d+) iterations.*\n.*f = x:\s+(\d+) iterations", out)
    n = re.search(r"Measured at\s+n = (\d+)", out)
    if not (m and n):
        return bad + ["the CG lines are missing"]
    n0, f1, fx = int(n.group(1)), int(m.group(1)), int(m.group(2))
    if f1 != (n0 + 1) // 2:
        bad.append(f"CG on f = 1 took {f1} iterations; the text says (n + 1) / 2 = {(n0 + 1) // 2}")
    if fx > n0:
        bad.append(f"CG on f = x took {fx} iterations; the text says up to n = {n0}")
    # "Recursing to 3 points keeps ... the cycle count flat."
    # Every row of the sweep, a solve that did not converge included ("not in
    # 100"): the full hierarchy must converge at every size, in a flat count.
    # Each line of the table, from its header to the sentence after it, must
    # parse: "not in 500" fills its column, so it can touch the value before.
    m = re.search(r"^\s*n\s+3 levels: coarse.*\n((?:.*\n)*?)With 3 fixed levels", out, re.M)
    if not m:
        return bad + ["the multigrid sweep table is missing"]
    row_re = re.compile(r"^\s*(\d+)\s+\d+\s+(\d+|not in 100)\s*(\d+|not in 500)\s+\d+"
                        r"\s+(\d+|not in 100)\s*(\d+|not in 500)\s*$")
    lines = [ln for ln in m.group(1).splitlines() if ln.strip()]
    rows = [row_re.match(ln) for ln in lines]
    if not lines or not all(rows):
        unread = [ln.strip() for ln, r in zip(lines, rows) if not r]
        return bad + [f"cannot read the multigrid sweep rows {unread or '(none)'}"]
    rows = [r.groups() for r in rows]
    # Every size the example sweeps, in order: a missing row hides its result.
    want = multigrid_sizes() if sizes is None else sizes
    got = [int(r[0]) for r in rows]
    if not want or got != want:
        return bad + [f"the multigrid sweep has the sizes {got}; the example sweeps {want}"]
    failed = [n for n, _, _, v, p in rows if not v.isdigit() or not p.isdigit()]
    if failed:
        bad.append(f"the full hierarchy did not converge at n = {', '.join(failed)}: the text says it does")
    # "the cycle count flat", and "MG-PCG's above does not" grow with n.
    for col, what in ((3, "V-cycle"), (4, "MG-PCG iteration")):
        counts = [int(r[col]) for r in rows if r[col].isdigit()]
        if len(counts) >= 2 and max(counts) - min(counts) > 1:
            bad.append(f"the full hierarchy's {what} counts are {counts}: the text says they do not grow with n")
    return bad


def bearing_claims(out):
    # docs/examples/ukf-cholesky-vs-ldlt.md and examples/ukf_bearing_only/README.md
    # quote these values from the output. W_0, the step-0 bias and the float64
    # gap are the same on every compiler; the float32 filters magnify each
    # rounding about 1e6 times, so their digits are not (GCC 13 and GCC 15
    # differ), and only the pattern the docs draw from them is checked.
    bad = []
    quoted = {
        "W_0 = -986894 at alpha = 1e-3": r"^\s*0\.001\s+-986894\s",
        "the float32 step-0 bias 2.2e-2": r"step-0 bias is already 2\.2e-02",
        "the float64 filters agree to 7.8e-8 at alpha = 1e-3": r"agree to 7\.8e-08 at alpha = 1e-3",
    }
    bad += [f"the docs say {k}; the output does not" for k, rx in quoted.items() if not re.search(rx, out, re.M)]
    m = re.search(r"from ([0-9.e+-]+) to ([0-9.e+-]+)\. With alpha = 1 both float32", out)
    if not m:
        return bad + ["the float32 gap sentence is missing"]
    small_alpha, alpha_one = float(m.group(1)), float(m.group(2))
    if small_alpha < 0.1:
        bad.append(f"the float32 gap at alpha = 1e-3 is {small_alpha}: the docs say it is of order 1")
    if alpha_one * 1000 > small_alpha:
        bad.append(f"the float32 gap falls from {small_alpha} to {alpha_one} at alpha = 1: "
                   "the docs say by more than 1000 times")
    return bad


def comparison_claims(out):
    # The conclusion is computed from the runs; check that it says both filters
    # complete in every scenario, as the docs page does.
    return [] if re.search(r"In all \d+ scenarios both filters complete", out) else [
        "the conclusion no longer says both filters complete in every scenario"]


CLAIMS = (("example_multigrid_poisson", multigrid_claims),
          ("example_bearing_only_ukf", bearing_claims),
          ("example_ukf_comparison", comparison_claims))


def check_claims(build):
    problems = []
    for target, check in CLAIMS:
        exe = find_exe(build, target)
        if exe is None:
            problems.append(f"{target}: not built in {build}")
            continue
        try:
            problems += [f"{target}: {p}" for p in check(run(exe))]
        except RuntimeError as e:
            problems.append(str(e))
    return problems


def main(argv):
    if len(argv) > 2 or (len(argv) == 2 and argv[1].startswith("-")):
        print(__doc__, file=sys.stderr)
        return 2
    build = Path(argv[1] if len(argv) == 2 else "build")
    if not build.is_absolute():
        build = Path.cwd() / build
    if not (build / "CMakeCache.txt").is_file():
        print(f"check_example_output: {build} is not a configured build directory", file=sys.stderr)
        return 2
    problems = check_traces(build) + check_claims(build)
    for p in problems:
        print(f"FAIL: {p}")
    if problems:
        return 1
    print(f"OK: {len(traced_examples())} traces and {len(CLAIMS)} examples' claims match their output")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
