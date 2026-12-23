"""gr_split.py SQLITE... : per GPU-metrics sample, classify the GR engine as graphics only / compute only / both / idle
(graphics = pixel or vertex warps in flight > 0, compute = compute warps in flight > 0). Device-wide counters at ~100 us:
sequential work inside one sample counts as "both", short overlap can be missed, CARLA compute shaders count as compute.
Assumes one GPU in GPU_METRICS."""
import sqlite3, sys, collections
for fn in sys.argv[1:]:
    c = sqlite3.connect(fn)
    ids = {n: i for i, n in c.execute("select metricId, metricName from TARGET_INFO_GPU_METRICS")}
    want = {ids[k]: k for k in ids if k in ("Pixel Warps in Flight [Throughput %]", "Vertex/Tess/Geometry Warps in Flight [Throughput %]", "Compute Warps in Flight [Throughput %]", "GR Active [Throughput %]")}
    s = collections.defaultdict(dict)
    for ts, mid, v in c.execute("select timestamp, metricId, value from GPU_METRICS where metricId in (%s)" % ",".join(map(str, want))):
        s[ts][want[mid]] = v
    cnt = collections.Counter()
    for d in s.values():
        g = d.get("Pixel Warps in Flight [Throughput %]", 0) + d.get("Vertex/Tess/Geometry Warps in Flight [Throughput %]", 0) > 0
        k = d.get("Compute Warps in Flight [Throughput %]", 0) > 0
        cnt[("both" if g and k else "graphics only" if g else "compute only" if k else "neither")] += 1
    n = sum(cnt.values())
    print(fn.split("2026-12-20q/")[-1], n, "samples:", ", ".join("%s %.1f %%" % (k, 100 * cnt[k] / n) for k in ("graphics only", "compute only", "both", "neither")))
