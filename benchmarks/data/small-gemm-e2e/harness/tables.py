# tables.py DIR: a Markdown table of every row, median over the rounds.
import re, sys, glob, collections, statistics
F = 2 * 128 * 1024 * 128
rows = collections.OrderedDict()
pat = re.compile(r"^(.{22}) (.+?)\s+med\s+([\d.]+) us")
one = re.compile(r"^(.{22}) (first product in process|first run|session create \(mm\d\))\s+([\d.]+) us")
order = ["host mkl", "host openblas", "host mtl5", "resident (device mem)", "resident (shared mem)", "device, pinned host",
         "device, pageable host", "shared (zero-copy)", "npu htp fp16", "device"]
for f in sorted(glob.glob(sys.argv[1] + "/*-r[0-9].txt")):
    for line in open(f):
        m = pat.match(line) or one.match(line)
        if m: rows.setdefault((m.group(1).strip(), m.group(2).strip()), []).append(float(m.group(3)))
print("| Engine | Case | Median (µs) | Rounds' range (µs) | GFLOP/s |\n|---|---|---:|---:|---:|")
for eng in order:
    for (e, what), v in rows.items():
        if e != eng: continue
        med = statistics.median(v)
        x3 = what.startswith("x3") or what.startswith("3 ")
        nofl = what.startswith(("alloc A", "upload", "drain C", "drain:", "setup", "first", "session"))
        g = "" if nofl else f"{(3 if x3 else 1) * F / (med * 1e3):.1f}"
        print(f"| {e} | {what} | {med:,.1f} | {min(v):,.1f}–{max(v):,.1f} | {g} |")
