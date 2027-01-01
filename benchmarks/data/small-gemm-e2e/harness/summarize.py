# summarize.py DIR: each row's median over the rounds, with the rounds' range.
import re, sys, glob, collections, statistics
rows = collections.OrderedDict()
pat = re.compile(r"^(.{22}) (.+?)\s+med\s+([\d.]+) us.*\|\s+([\d.]+) GFLOP/s")
one = re.compile(r"^(.{22}) (first product in process|first run|session create \(mm\d\))\s+([\d.]+) us")
for f in sorted(glob.glob(sys.argv[1] + "/*-r[0-9].txt")):
    for line in open(f):
        m = pat.match(line) or one.match(line)
        if not m: continue
        key = (m.group(1).strip(), m.group(2).strip())
        rows.setdefault(key, []).append(float(m.group(3)))
for (eng, what), v in rows.items():
    med = statistics.median(v)
    print(f"{eng:24s} | {what:40s} | {med:10.1f} | {min(v):10.1f}-{max(v):.1f} | n={len(v)}")
