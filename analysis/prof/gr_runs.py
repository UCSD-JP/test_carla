"""gr_runs.py SQLITE... : per sample class (graphics only / compute only / both / idle): mean SMs Active, and lengths of
consecutive same-class runs (time-slice shape). Assumes one GPU in GPU_METRICS (one --gpu-metrics-devices) and no sample gaps."""
import sqlite3, sys, collections, statistics as st
K = {"Pixel Warps in Flight [Throughput %]": "px", "Vertex/Tess/Geometry Warps in Flight [Throughput %]": "vx",
     "Compute Warps in Flight [Throughput %]": "cw", "SMs Active [Throughput %]": "sm"}
for fn in sys.argv[1:]:
    c = sqlite3.connect(fn)
    ids = {i: K[n] for i, n in c.execute("select metricId, metricName from TARGET_INFO_GPU_METRICS") if n in K}
    s = collections.defaultdict(dict)
    for ts, mid, v in c.execute("select timestamp, metricId, value from GPU_METRICS where metricId in (%s)" % ",".join(map(str, ids))):
        s[ts][ids[mid]] = v
    ts = sorted(s); dt = st.median(b - a for a, b in zip(ts, ts[1:])) / 1e3
    cls = []; sm = collections.defaultdict(list)
    for t in ts:
        d = s[t]; g = d.get("px", 0) + d.get("vx", 0) > 0; k = d.get("cw", 0) > 0
        x = "both" if g and k else "gfx" if g else "cuda" if k else "idle"; cls.append(x); sm[x].append(d.get("sm", 0))
    runs = collections.defaultdict(list); cur, n = cls[0], 0
    for x in cls:
        if x == cur: n += 1
        else: runs[cur].append(n); cur, n = x, 1
    runs[cur].append(n)  # last run
    print(fn.split("2026-12-20q/")[-1], "sample %.0f us" % dt)
    for x in ("gfx", "cuda", "both", "idle"):
        r = runs[x]
        if r: print("   %-5s SMs Active mean %5.1f %%  runs %6d  median %.2f ms  p90 %.2f ms" % (x, st.mean(sm[x]), len(r), st.median(r) * dt / 1e3, sorted(r)[int(.9 * len(r))] * dt / 1e3))
