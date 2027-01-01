# cold_tables.py DIR: medians over the repetitions (fresh processes) of runs.txt.
import re, sys, statistics, collections
kv = lambda line: dict(re.findall(r"(\w+)=(\S+)", line))
prod = collections.defaultdict(list); tot = collections.defaultdict(list); fails = 0
for line in open(sys.argv[1] + "/runs.txt"):
    d = kv(line)
    if "check" in d and d["check"] != "ok": fails += 1
    n = d.get("n", "graph3" if "graph3" in line else "?")
    key = (d["spec"], n)
    if line.split()[2] == "product": prod[key + (d["i"],)].append(d)
    elif line.split()[2] == "total": tot[key].append(d)
med = lambda xs: statistics.median(xs)
rng = lambda xs: f"{min(xs):,.0f}–{max(xs):,.0f}"
print(f"failed checks: {fails}")
print("| Engine | Products | Runtime start | Session | Product 1 | Product 2 | Product 3 | Products total | Total | Processes |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for key, ts in tot.items():
    spec, n = key
    f = lambda k: [float(t[k]) for t in ts if k in t]
    start = f("start"); total = f("total"); create = f("create")
    prods = f("products") or f("runs")
    cells = []
    for i in "123":
        ps = prod.get(key + (i,), [])
        v = [float(p.get("sum", p.get("run"))) for p in ps]
        cells.append(f"{med(v):,.1f}" if v else "")
    print(f"| {spec} | {n} | {med(start):,.1f} | {med(create):,.1f} | " + " | ".join(cells) +
          f" | {med(prods):,.1f} | {med(total):,.1f} | {len(ts)} |" if create else
          f"| {spec} | {n} | {med(start):,.1f} | | " + " | ".join(cells) + f" | {med(prods):,.1f} | {med(total):,.1f} | {len(ts)} |")
print()
print("Phases of each product (device engines), medians:")
print("| Engine | Products | Product | alloc | upload | compute | drain |\n|---|---|---|---:|---:|---:|---:|")
for (spec, n, i), ps in prod.items():
    if "alloc" not in ps[0]: continue
    g = lambda k: med([float(p[k]) for p in ps])
    print(f"| {spec} | {n} | {i} | {g('alloc'):,.1f} | {g('upload'):,.1f} | {g('compute'):,.1f} | {g('drain'):,.1f} |")
