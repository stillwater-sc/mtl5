#!/usr/bin/env python3
"""Generate docs/benchmarks/backends.md from the device sessions in benchmarks/data (#1034).

A device session is an mtl5_bench run of a device variant (cuda, metal, hip:
benchmarks/platform.sh --variants ...), whose `accel` entries time each operation
at several sizes in four memory spaces: host, device, shared and copy. For every
mtl5_bench class (the problem sizes a session runs), machine and device
variant this script takes the newest session of that class, and in it the run
at the most threads. The page has one section per class, so that a table never
compares sessions of different classes (issue 1105), and in it one table per
operation and element type: rows are machine, runtime and memory space,
columns are sizes, cells are GFLOP/s. Above each table is a chart of the same
numbers (an SVG in docs/img/benchmarks/backends/), GFLOP/s against n on log
scales.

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
# The charts live beside the other benchmark figures; the page links them as
# ../img/benchmarks/backends/<kernel>-<dtype>.svg, which the docs site rewrites.
CHART_DIR = "img/benchmarks/backends"
REPO_TREE = "https://github.com/stillwater-sc/mtl5/tree/main/benchmarks/data"

DEVICE_LABELS = ("cuda", "metal", "hip", "vulkan")
# The host-only accel build (platform.sh --variants cpu): a machine with no GPU
# runtime, measured on the same problems as the reference for every GPU.
REFERENCE_LABEL = "cpu"
REFERENCE_MACHINE = "i7-12700k"
KERNELS = (("gemm", "gemm (`mult`, C = A B)"), ("gemv", "gemv (`mult`, y = A x)"),
           ("gemm_col", "gemm with one column (`mult`, C = A B, B and C n x 1)"),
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


# The classes in the order the page shows them: mtl5_bench's, smallest first.
# A class it does not know follows, by name.
CLASS_ORDER = ("small", "medium", "large")


def class_key(cls):
    return (CLASS_ORDER.index(cls), "") if cls in CLASS_ORDER else (len(CLASS_ORDER), cls)


def find_runs(data):
    """{class: {(machine_dir, label): run}}: for each class, the newest session
    of each device variant in that class.

    A run is a dict: machine (display name), machine_dir, label, session, threads,
    cls, sidecar, and results {(kernel, dtype, n, space): cell}, where a cell is
    {"gflops": float} or {"fail": True} or {"skipped": reason}."""
    candidates = {}
    for json_path in sorted(Path(data).glob("*/mtl5_bench/*/*.json")):
        m = RUN_RE.match(json_path.name)
        if not m or m["label"] not in DEVICE_LABELS + (REFERENCE_LABEL,):
            continue
        # Only the reference machine's host-only runs: another machine's cpu
        # run would be a second CPU among the GPUs.
        if m["label"] == REFERENCE_LABEL and json_path.parents[2].name != REFERENCE_MACHINE:
            continue
        key = (json_path.parents[2].name, m["label"])
        candidates.setdefault(key, []).append(((json_path.parent.name, int(m["t"])), json_path))
    # Per class, the newest run that has accel results: a newer file without
    # any (a run made outside platform.sh) does not hide an older one that has
    # them, and a newer session of another class does not hide one of this.
    by_class = {}
    for key, cands in candidates.items():
        for _, json_path in sorted(cands, reverse=True):
            run = load_run(json_path)
            if run is not None:
                by_class.setdefault(run["cls"], {}).setdefault(key, run)
    return {c: by_class[c] for c in sorted(by_class, key=class_key)}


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


def is_reference(run):
    return run["label"] == REFERENCE_LABEL


def crossover(run, kernel, dtype, space, sizes, host=None):
    """The smallest measured n from which `space` beats host at every larger
    size, or None. `host` is the results whose host rows to beat: the run's
    own by default, or the reference machine's. A size where either side
    failed its check, or was not measured, settles nothing, so no crossover is
    claimed across it."""
    host = run["results"] if host is None else host
    first = None
    for n in sizes:
        h = host.get((kernel, dtype, n, "host"))
        d = run["results"].get((kernel, dtype, n, space))
        if h is None and d is None:
            continue   # a size this run does not have (another machine's column)
        won = bool(h and d and "gflops" in h and "gflops" in d and d["gflops"] > h["gflops"])
        if won and first is None:
            first = n
        elif not won:
            first = None
    return first


def ordered_keys(runs):
    """The reference first, then the device runs by machine and runtime."""
    return sorted(runs, key=lambda k: (not is_reference(runs[k]), k))


def sizes_text(ns):
    """'n = 256', 'n = 256 and 512', 'n = 256, 512 and 1024'."""
    ns = [str(n) for n in ns]
    return "n = " + (ns[0] if len(ns) == 1 else ", ".join(ns[:-1]) + " and " + ns[-1])


def compared(run, kernel, dtype, space, sizes, host=None):
    """The sizes where both `space` and host have a rate from a passed check:
    (n, space rate, host rate)."""
    host = run["results"] if host is None else host
    out = []
    for n in sizes:
        h = host.get((kernel, dtype, n, "host"), {})
        d = run["results"].get((kernel, dtype, n, space), {})
        if "gflops" in h and "gflops" in d:
            out.append((n, d["gflops"], h["gflops"]))
    return out


# What each space's clause says the data did; the table's `space` column.
SPACE_TEXT = {"device": "with the data already in GPU memory",
              "copy": "counting the copies to and from the GPU"}


def outcome(run, kernel, dtype, space, sizes, host=None):
    """How `space` did against host: (faster?, text). faster is True, False
    (faster at no size compared) or None (some wins, or nothing to compare)."""
    n0 = crossover(run, kernel, dtype, space, sizes, host)
    if n0:
        return True, f"faster from n = {n0} up"
    pairs = compared(run, kernel, dtype, space, sizes, host)
    wins = [n for n, d, h in pairs if d > h]
    if wins:
        # A win that a larger size does not keep, or cannot confirm: a larger
        # size that one side did not run, or that failed its check, is named,
        # since it is what stops the "from n up" (crossover()).
        host_res = run["results"] if host is None else host
        done = {n for n, _, _ in pairs}
        open_ = [n for n in sizes if n > wins[0] and n not in done and
                 (host_res.get((kernel, dtype, n, "host")) is not None or
                  run["results"].get((kernel, dtype, n, space)) is not None)]
        text = f"faster only at {sizes_text(wins)}"
        return None, text + (f" ({sizes_text(open_)} not compared)" if open_ else "")
    if pairs:
        # 'slower' only when every size is a strict loss: an equal rate is no win
        # and no loss.
        verb = "slower" if all(d < h for _, d, h in pairs) else "not faster"
        if len(pairs) == 1:
            return False, f"{verb} at n = {pairs[0][0]}, the only size compared"
        return False, f"{verb} at every size compared ({sizes_text([n for n, _, _ in pairs])})"
    return None, "not comparable at any size (no size has a rate on both)"


def win_text(run, kernel, dtype, sizes, host=None):
    """'faster from n = 512 up with the data already in GPU memory, but slower
    at every size compared (n = 256 and 512) counting the copies to and from
    the GPU', or '' when the run has no device or copy rate."""
    res = run["results"]
    found = [(s, *outcome(run, kernel, dtype, s, sizes, host)) for s in ("device", "copy")
             if any("gflops" in res.get((kernel, dtype, n, s), {}) for n in sizes)]
    if not found:
        return ""
    if len(found) == 2 and found[0][2] == found[1][2]:
        return f"{found[0][2]}, both {SPACE_TEXT['device']} and {SPACE_TEXT['copy']}"
    clauses = [f"{text} {SPACE_TEXT[s]}" for s, _, text in found]
    if len(clauses) == 1:
        return clauses[0]
    # 'but' when one is faster somewhere and the other never is.
    joint = ", but " if (found[0][1] is False) != (found[1][1] is False) else ", and "
    return joint.join(clauses)


def table(runs, kernel, dtype):
    keys = [k for k in ordered_keys(runs) if any(kk[0] == kernel and kk[1] == dtype for kk in runs[k]["results"])]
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
            # The reference has one space, so bolding its fastest says nothing.
            cells = [cell_text(c, fastest.get(n) == s and not is_reference(run)) for c, n in zip(row, sizes)]
            who = f"{run['machine']} (reference)" if is_reference(run) else run["machine"]
            lines.append(f"| {who} | {run['label']} | {s} | " + " | ".join(cells) + " |")
        for reason, spaces in unmeasured.items():
            names = spaces[0] if len(spaces) == 1 else ", ".join(spaces[:-1]) + " and " + spaces[-1]
            notes.append(f"**{run['machine']}, {run['label']}:** {names} not measured ({reason}).")
        own = win_text(run, kernel, dtype, sizes)
        if own:
            notes.append(f"**{run['machine']}, {run['label']}:** against its own CPU, the GPU is {own}.")
        ref = next((runs[r] for r in keys if is_reference(runs[r])), None)
        vs_ref = win_text(run, kernel, dtype, sizes, ref["results"]) if ref and ref is not run else ""
        if vs_ref:
            notes.append(f"**{run['machine']}, {run['label']}:** against the {ref['machine']}'s CPU, the GPU is {vs_ref}.")
    out = lines + [""]
    if notes:
        out += [f"- {n}" for n in notes] + [""]
    return out


# -- charts --------------------------------------------------------------------
#
# One SVG line chart per table: GFLOP/s against n, both axes logarithmic, so a
# GPU's climb with n and the host's plateau read as slopes. Colour names the
# machine and stays with it (the first three slots of the reference
# categorical palette, which stay distinguishable under colour-vision
# deficiency); line style names the memory space. Shared memory is left out
# to keep each chart to three lines a machine; the table has it. Every line is labelled at its right end and in the legend, so
# identity never rests on colour alone, and the table is the chart's data view.
# The SVG carries a white surface, so it reads the same in the site's light and
# dark themes. Output is deterministic, so --check can compare it.

CHART_COLORS = ("#257de0", "#f47230", "#00b894")   # blue, orange, aqua
CHART_SPACES = (("host", "", "CPU (host memory)"),
                ("device", "8 5", "GPU, device memory"),
                ("copy", "2 4", "GPU, with the copies"))
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
REFERENCE_COLOR = "#4d4d4d"   # the reference CPU: a neutral, not a series hue


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def chart_name(kernel, dtype, cls):
    return f"{cls}-{kernel}-{dtype}.svg"


def chart(runs, kernel, dtype, title):
    """The SVG for one table, or None when nothing in it has a rate."""
    keys = [k for k in sorted(runs) if any(kk[0] == kernel and kk[1] == dtype for kk in runs[k]["results"])]
    sizes = sorted({kk[2] for k in keys for kk in runs[k]["results"] if kk[0] == kernel and kk[1] == dtype})
    # One colour per machine, however many runtimes it ran; a machine with
    # more than one names the runtime in its labels.
    # The reference machine is drawn in the neutral ink, outside the
    # categorical slots, so adding it repaints no GPU machine.
    machines = sorted({runs[k]["machine"] for k in runs if not is_reference(runs[k])})
    colors = {k: REFERENCE_COLOR if is_reference(runs[k])
              else CHART_COLORS[machines.index(runs[k]["machine"]) % len(CHART_COLORS)] for k in runs}
    several = {m for m in machines if sum(runs[k]["machine"] == m and not is_reference(runs[k]) for k in runs) > 1}
    # Legend groups, one per colour: the reference runs first, then each GPU
    # machine's device runs. A machine with both (a reference machine that
    # also has a GPU) gets two entries, each with its own colour.
    groups = [[k for k in keys if is_reference(runs[k])]]
    groups += [[k for k in keys if runs[k]["machine"] == m and not is_reference(runs[k])] for m in machines]
    groups = [g for g in groups if g]

    def who(k):
        r = runs[k]
        if is_reference(r):
            return f'{r["machine"]} (reference)'
        return f'{r["machine"]} ({r["label"]})' if r["machine"] in several else r["machine"]
    series = []   # (key, space, dash, label, [(n, gflops) or None per size])
    for k in ordered_keys({k: runs[k] for k in keys}):
        res = runs[k]["results"]
        for space, dash, _ in CHART_SPACES:
            pts = [res.get((kernel, dtype, n, space), {}).get("gflops") for n in sizes]
            if any(v is not None for v in pts):
                series.append((k, space, dash, pts))
    if not series:
        return None
    rates = [v for *_, pts in series for v in pts if v is not None]
    lo, hi = math.floor(math.log10(min(rates))), math.ceil(math.log10(max(rates)))
    if hi == lo:
        hi += 1
    W, L, R, T = 760, 70, 190, 48         # room for direct labels right
    # The machine legend, wrapped into rows that fit the width; the space
    # legend is one more row below it. The plot keeps its height, and the
    # chart grows by a row for each extra legend row.
    legend, row, lx = [], 0, L
    for mine in groups:
        m = runs[mine[0]]["machine"]
        label = f'{m} (' + ", ".join(runs[k]["label"] for k in mine) + (", reference" if is_reference(
            runs[mine[0]]) else "") + ")"
        width = 26 + 7 * len(label)
        if lx > L and lx + width - 8 > W:
            row, lx = row + 1, L
        legend.append((row, lx, colors[mine[0]], label))
        lx += width
    rows = (legend[-1][0] + 1) if legend else 1
    ph = 430 - 48 - 104
    B = 104 + 24 * (rows - 1)
    H = T + ph + B
    pw = W - L - R

    # n on a log scale: equal ratios, equal distances, whatever sizes the
    # machines' size classes combine to.
    span = math.log(sizes[-1] / sizes[0])

    def x(i):
        return L + (pw * math.log(sizes[i] / sizes[0]) / span if span > 0 else pw / 2)

    def y(v):
        return T + ph * (hi - math.log10(v)) / (hi - lo)

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
         f'aria-label="{esc(title)}: GFLOP/s against n, log scales">',
         f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
         f'<text x="{L}" y="26" font-size="15" font-weight="600" fill="{INK}">{esc(title)}</text>']
    # y grid: decades labelled, 2 and 5 as lighter lines labelled when the range is short
    for d in range(lo, hi + 1):
        for m in (1, 2, 5):
            v = m * 10 ** d
            if not (10 ** lo <= v <= 10 ** hi) or (m != 1 and hi - lo > 3):
                continue
            yy = y(v)
            o.append(f'<line x1="{L}" y1="{yy:.1f}" x2="{L + pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
            lab = f"{v:g}" if v < 1 else f"{int(v)}"
            o.append(f'<text x="{L - 8}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" fill="{INK2}">{lab}</text>')
    for i, n in enumerate(sizes):
        o.append(f'<line x1="{x(i):.1f}" y1="{T}" x2="{x(i):.1f}" y2="{T + ph}" stroke="{GRID}" stroke-width="1"/>')
        o.append(f'<text x="{x(i):.1f}" y="{T + ph + 18}" font-size="11" text-anchor="middle" fill="{INK2}">{n}</text>')
    o.append(f'<line x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}" stroke="{INK2}" stroke-width="1"/>')
    o.append(f'<text x="{L + pw / 2:.1f}" y="{T + ph + 38}" font-size="12" text-anchor="middle" fill="{INK2}">'
             f'matrix order n</text>')
    o.append(f'<text transform="translate(18 {T + ph / 2:.1f}) rotate(-90)" font-size="12" text-anchor="middle" '
             f'fill="{INK2}">GFLOP/s (log scale)</text>')
    # lines, broken at a size with no rate, and markers with a hover title
    ends = []
    for k, space, dash, pts in series:
        run, c = runs[k], colors[k]
        segs, cur = [], []
        for i, v in enumerate(pts):
            if v is None:
                if cur:
                    segs.append(cur)
                cur = []
            else:
                cur.append((x(i), y(v)))
        if cur:
            segs.append(cur)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        for seg in segs:
            if len(seg) > 1:
                path = " ".join(f"{px:.1f},{py:.1f}" for px, py in seg)
                o.append(f'<polyline points="{path}" fill="none" stroke="{c}" stroke-width="2"{da} '
                         f'stroke-linejoin="round" stroke-linecap="round"/>')
        for i, v in enumerate(pts):
            if v is not None:
                o.append(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="4" fill="{c}" stroke="{SURFACE}" stroke-width="2">'
                         f'<title>{esc(who(k))}, {space}, n = {sizes[i]}: {fmt(v)} GFLOP/s</title></circle>')
        last = max(i for i, v in enumerate(pts) if v is not None)
        ends.append([y(pts[last]), x(last), c, dash, f'{who(k)} · {space}'])
    # direct labels at the right edge, nudged apart so none overlap and all
    # stay within the plot's height: push crowded labels down, then pull back
    # up those past the bottom. A label with room keeps its line's height. The
    # gap shrinks only if the labels could not otherwise fit.
    ends.sort(key=lambda e: e[0])
    top, bottom = T, T + ph
    gap = min(15.0, (bottom - top) / (len(ends) - 1)) if len(ends) > 1 else 0.0
    for i, e in enumerate(ends):
        e[0] = max(e[0], top if i == 0 else ends[i - 1][0] + gap)
    for i in range(len(ends) - 1, -1, -1):
        ends[i][0] = min(ends[i][0], bottom if i == len(ends) - 1 else ends[i + 1][0] - gap)
    for ly, lx, c, dash, text in ends:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        o.append(f'<line x1="{L + pw + 10}" y1="{ly:.1f}" x2="{L + pw + 30}" y2="{ly:.1f}" stroke="{c}" '
                 f'stroke-width="2"{da}/>')
        o.append(f'<text x="{L + pw + 36}" y="{ly + 4:.1f}" font-size="11" fill="{INK}">{esc(text)}</text>')
    # legend: machines by colour (wrapped as laid out above), spaces by line style
    for r, lx, c, label in legend:
        ly = T + ph + 60 + 24 * r
        o.append(f'<rect x="{lx}" y="{ly - 9}" width="12" height="12" rx="2" fill="{c}"/>')
        o.append(f'<text x="{lx + 18}" y="{ly + 1}" font-size="12" fill="{INK}">{esc(label)}</text>')
    ly, lx = H - 20, L
    for space, dash, label in CHART_SPACES:
        if not any(sp == space for _, sp, _, _ in series):
            continue
        da = f' stroke-dasharray="{dash}"' if dash else ""
        o.append(f'<line x1="{lx}" y1="{ly - 3}" x2="{lx + 26}" y2="{ly - 3}" stroke="{INK2}" stroke-width="2"{da}/>')
        o.append(f'<text x="{lx + 32}" y="{ly + 1}" font-size="12" fill="{INK}">{esc(label)}</text>')
        lx += 44 + 6.5 * len(label)
    o.append("</svg>")
    return "\n".join(o) + "\n"


def provenance(runs):
    lines = ["| machine | runtime | device | toolkit | host library | threads | commit | session |",
             "|---|---|---|---|---|---:|---|---|"]
    for k in ordered_keys(runs):
        r = runs[k]
        sc = r["sidecar"]
        # accel_host_library names the library even where MTL5 cannot name the
        # vendor (Accelerate); older sidecars have only blas_vendor.
        host_lib = sc.get("accel_host_library") or sc.get("blas_vendor") or "MTL5 generic"
        url = f"{REPO_TREE}/{r['machine_dir']}/mtl5_bench/{r['session']}"
        lines.append("| " + " | ".join([
            f"{r['machine']} (reference)" if is_reference(r) else r["machine"], r["label"],
            sc.get("accel_device") or ("—" if is_reference(r) else "?"),
            sc.get("accel_toolkit") or ("—" if is_reference(r) else "?"), host_lib,
            str(r["threads"]), f"`{sc.get('git_commit', '?')[:12]}`", f"[{r['session']}]({url})",
        ]) + " |")
    return lines + [""]


HEADER = """\
# Device backends against the host

<!-- Generated by benchmarks/platform/backends_page.py from benchmarks/data (#1034). Do not edit by hand. -->

Each table compares one operation on a machine's GPU with the same operation on
its CPU. Every number comes from an `mtl5_bench` session of a device build
(`benchmarks/platform.sh --variants cuda`, `metal`, `hip` or `vulkan`), in GFLOP/s, and
every result was checked against a long-double reference. The fastest memory
space at each size is in bold.

Above each table, a chart shows the same numbers: GFLOP/s against the matrix
order n, both on log scales. Colour names the machine; the line style names
where the operation runs: solid for the CPU, dashed for the GPU on device
memory, dotted for the GPU including the copies to and from it. Shared memory
is in the tables only, to keep each chart to three lines a machine. Hovering a
point in a chart opened on its own shows its value.

| space | operands | what is timed |
|---|---|---|
| host | host memory | the host path in the same binary: the system BLAS/LAPACK where the build found one, else MTL5's generic code |
| device | device memory | the GPU operation only |
| shared | shared (managed) memory | the GPU operation, including any page migration |
| copy | host memory | copy to the device, the operation, copy the result back |

- **Classes:** the page has a section per `mtl5_bench` class (`medium`,
  `large`: the problem sizes a session runs), and each shows, for every
  machine, its newest session of that class. A table never compares sessions
  of different classes.
- **Threads:** each session is shown at the highest thread count published in
  it; the section's Sessions table gives the count.
- **A factorization's GPU time includes MTL5's checks:** the copy of the input
  it keeps, and reading the diagonal back to decide whether the host must
  finish it (see the backend pages under Architecture).
- **n/a** marks a size the runtime was not run at (a space with no size run,
  such as Metal's `f64`, is a note under its table); **FAIL** a result that failed its check; **—** a result that passed its
  check but has no rate.

The **reference** row is the i7-12700K's CPU on the same problems
(`benchmarks/platform.sh --variants cpu`, the host rows alone: the machine has
no GPU runtime), in each class it has a session of. Under each table, one note
says how each GPU did against its own CPU, and a second against the reference.
Each note covers both GPU spaces: the data already in GPU memory (`device`)
and counting the copies to and from the GPU (`copy`). It says one of:

- **faster from n = 1024 up:** faster at n = 1024 and at every larger size
  either side ran (a column only other machines have does not count);
- **faster only at** the sizes named: faster there, but not at a larger size.
  A larger size that only one side ran, or where a result failed its check,
  shows nothing either way, so it also ends a "from n up"; the note names such
  sizes as "not compared";
- **slower at every size compared**, or **not faster** where a size ties.

A size is compared only when both sides ran it and passed their checks.
[Unified-memory CPUs against the i7-12700K](unified-memory-cpus.md) compares
the CPUs.

To add a machine, run a device variant there and publish the session
(`benchmarks/README.md`), then rerun this script.
"""


def render(by_class):
    """The page, from find_runs()'s {class: runs}, and the charts it links as
    {file name: SVG text}."""
    out = [HEADER]
    charts = {}
    if not by_class:
        out.append("No device sessions are published yet.\n")
        return "\n".join(out), charts
    for cls, runs in by_class.items():
        name_cls = cls or "unnamed"
        out += [f"## {name_cls.capitalize()} class", "", "### Sessions", ""] + provenance(runs)
        for kernel, title in KERNELS:
            for dtype in DTYPES:
                t = table(runs, kernel, dtype)
                if not t:
                    continue
                out += [f"### {title}, {dtype}, {name_cls}", ""]
                svg = chart(runs, kernel, dtype, f"{title.split(' (')[0]}, {dtype}, {name_cls} class")
                if svg:
                    name = chart_name(kernel, dtype, name_cls)
                    charts[name] = svg
                    out += [f"![{title}, {dtype}, {name_cls} class: GFLOP/s against n on each machine's CPU "
                            f"and GPU, log scales](../{CHART_DIR}/{name})", ""]
                out += t
    return "\n".join(out).rstrip() + "\n", charts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(DEFAULT_DATA), help="benchmarks/data (default: the repository's)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="the page (default: docs/benchmarks/backends.md)")
    ap.add_argument("--check", action="store_true",
                    help="exit 1 if the page or its charts differ from what the data gives")
    args = ap.parse_args(argv)
    runs = find_runs(args.data)
    text, charts = render(runs)
    out = Path(args.out)
    # The charts go to docs/img/benchmarks/backends/, relative to the page's
    # docs/ root (its parent's parent: docs/benchmarks/backends.md).
    chart_dir = out.parent.parent / CHART_DIR
    wanted = {out: text} | {chart_dir / name: svg for name, svg in charts.items()}
    stale_charts = sorted(p for p in chart_dir.glob("*.svg") if p not in wanted) if chart_dir.is_dir() else []
    if args.check:
        stale = [p for p, t in wanted.items() if (p.read_text(encoding="utf-8") if p.is_file() else None) != t]
        stale += stale_charts
        if stale:
            for p in stale:
                print(f"{p} is stale: run python3 benchmarks/platform/backends_page.py", file=sys.stderr)
            return 1
        print(f"{out} and its {len(charts)} chart(s) are up to date")
        return 0
    chart_dir.mkdir(parents=True, exist_ok=True)
    for p, t in wanted.items():
        p.write_text(t, encoding="utf-8")
    for p in stale_charts:
        p.unlink()
    print(f"wrote {out} and {len(charts)} chart(s) ({sum(len(r) for r in runs.values())} device run(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
