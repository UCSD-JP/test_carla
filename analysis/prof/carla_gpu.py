"""carla_gpu.py SQLITE... : GPU metrics (whole device) averages + this CARLA's Vulkan GPU workload share and per-workload length."""
import sqlite3, sys, collections, statistics as st
for fn in sys.argv[1:]:
    c = sqlite3.connect(fn)
    names = dict(c.execute("select metricId, metricName from TARGET_INFO_GPU_METRICS"))
    agg = collections.defaultdict(list)
    for mid, v in c.execute("select metricId, value from GPU_METRICS"): agg[names.get(mid, mid)].append(v)
    print("##", fn.split("2026-12-20q/")[-1])
    for k in sorted(agg):
        if any(s in k for s in ("GR Active", "SMs Active", "Graphics", "Compute", "DRAM", "Sync Compute", "Async", "Vertex", "Pixel", "SM Issue", "Tensor", "PCIe", "Unallocated")):
            print("   %-45s mean %6.1f" % (k, st.mean(agg[k])))
    w = sorted(c.execute("select start, end from VULKAN_WORKLOAD where end > start"))
    if not w: print("   no workload"); continue
    t0, t1 = w[0][0], w[-1][1]; busy = 0; cs, ce = w[0]
    for s, e in w[1:]:
        if s > ce: busy += ce - cs; cs, ce = s, e
        else: ce = max(ce, e)
    busy += ce - cs
    d = [(e - s) / 1e6 for s, e in w]
    print("   this CARLA Vulkan GPU work: %.1f %% of %.1f s, %d workloads, median %.2f ms, p90 %.2f ms" % (100 * busy / (t1 - t0), (t1 - t0) / 1e9, len(w), st.median(d), sorted(d)[int(.9 * len(d))]))
