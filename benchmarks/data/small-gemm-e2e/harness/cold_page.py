# cold_page.py DIR: the page's rows. Medians over the processes, with the
# 10th-90th percentile range across them.
import re, sys, statistics, collections
kv = lambda line: dict(re.findall(r"(\w+)=(\S+)", line))
P = collections.defaultdict(list); T = collections.defaultdict(list)
for line in open(sys.argv[1] + "/runs.txt"):
    d = kv(line); w = line.split()
    if len(w) < 3 or "engine" not in d: continue
    n = d.get("n", "graph3")
    (P if w[2] == "product" else T)[(d["spec"], n) + ((d["i"],) if w[2] == "product" else ())].append(d)
def q(v, f): v = sorted(v); return v[min(len(v) - 1, int(f * (len(v) - 1) + 0.5))]
def s(v): return f"{statistics.median(v) / 1000:,.2f} ({q(v, .1) / 1000:,.2f}–{q(v, .9) / 1000:,.2f})"
print("ms: median (p10-p90)")
for (spec, n), ts in T.items():
    f = lambda k: [float(t[k]) for t in ts if k in t]
    prods = f("products") or f("runs")
    per = []
    for i in "123":
        ps = P.get((spec, n, i))
        if ps: per.append(s([float(p.get("sum", p.get("run"))) for p in ps]))
    extra = f" create {s(f('create'))}" if f("create") else ""
    print(f"{spec:16s} n={n:6s} start {s(f('start'))}{extra} | products {s(prods)} | total {s(f('total'))} | per product: {' ; '.join(per)}")
for (spec, n, i), ps in P.items():
    if "alloc" in ps[0] and "device" in spec or "shared" in spec:
        g = lambda k: statistics.median([float(p[k]) for p in ps]) / 1000
        print(f"  phases {spec} n={n} i={i}: alloc {g('alloc'):.2f} upload {g('upload'):.2f} compute {g('compute'):.2f} drain {g('drain'):.2f}")
