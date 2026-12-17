"""fr_sum.py LAUNCH_DIR... : table of one or more fr_drive.py launches. Standard library + numpy; reads only the launch
directories. Per launch, phase and GPU: CARLA count, server variant, total ticks/s (ticks of all CARLA on that GPU in the clean
interval = phase without its first 10 s and last 2 s), median world.tick() and camera-frame wait per tick, and the dmon mean
over the same interval (busy %, memory-controller %, W, clocks, PCIe rx/tx MB/s). Then the busiest thread names of the first
CARLA on each GPU (threads.tsv, 10-s sample inside the phase) and the image sharpness (variance of the Laplacian)."""
import sys, os, json, csv, glob, re, time, collections, statistics
import numpy as np
os.environ["TZ"] = "America/Los_Angeles"; time.tzset()

def dmon(path):
    cols = None; rows = []
    for ln in open(path):
        f = ln.split()
        if not f: continue
        if f[0] == "#Time": cols = f; continue
        if f[0].startswith("#") or cols is None or len(f) != len(cols): continue
        rows.append(f)
    return cols, rows

def lap_var(a):
    g = a.astype(np.float32).mean(axis=2)
    return float((g[1:-1, 2:] + g[1:-1, :-2] + g[2:, 1:-1] + g[:-2, 1:-1] - 4 * g[1:-1, 1:-1]).var())

for L in sys.argv[1:]:
    if not os.path.exists(L + "/launch.json"): print(L, ": no launch.json"); continue
    m = json.load(open(L + "/launch.json")); T0 = m["T0"]; print("\n== %s  %s  assign(gpu, k, variant)=%s" % (m["name"], m["town"], m["assign"]))
    cols, drows = dmon(L + "/dmon.txt") if os.path.exists(L + "/dmon.txt") else (None, [])
    ticks = {}
    for s in m["slots"]:
        p = "%s/%s/ticks.csv" % (L, s["dir"])
        ticks[(s["gpu"], s["slot"])] = list(csv.DictReader(open(p))) if os.path.exists(p) else []
    print("phase gpu k var | ticks/s total  per CARLA | world tick ms  frame wait ms (median; p90) | busy%  memctl%  W  pclk  mclk  fbMiB  rx/tx MB/s")
    for nm, w, h, think, start, dur in m["phases"]:
        lo, hi = T0 + start + min(10, dur * 0.4), T0 + start + dur - 2
        slo, shi = time.strftime("%H:%M:%S", time.localtime(lo)), time.strftime("%H:%M:%S", time.localtime(hi))
        for g, k, var in m["assign"]:
            n = 0; wt = []; sw = []; alive = 0
            for (gg, i), rows in ticks.items():
                if gg != g: continue
                r = [x for x in rows if x["phase"] == nm and lo <= float(x["t_end"]) <= hi]
                if r: alive += 1
                n += len(r); wt += [float(x["world_tick_ms"]) for x in r]; sw += [float(x["sensor_wait_ms"]) for x in r]
            dm = {}
            if cols:
                sel = [r for r in drows if r[cols.index("gpu")] == str(g) and slo <= r[0] <= shi]
                for c in ("sm", "mem", "pwr", "pclk", "mclk", "fb", "rxpci", "txpci"):
                    if c in cols:
                        v = [float(r[cols.index(c)]) for r in sel if r[cols.index(c)] not in ("-", "N/A")]
                        dm[c] = sum(v) / len(v) if v else float("nan")
            if not wt: print("%-2s %d %d(%d) %-7s | no ticks" % (nm, g, k, alive, var)); continue
            print("%-2s %d %d(%d) %-7s | %6.2f  %5.2f | %6.1f  %7.1f; %7.1f | %5.1f %5.1f %5.0f %5.0f %5.0f %6.0f  %s/%s" % (
                nm, g, k, alive, var, n / (hi - lo), n / (hi - lo) / max(alive, 1), statistics.median(wt), statistics.median(sw), sorted(sw)[int(len(sw) * 0.9)],
                dm.get("sm", float("nan")), dm.get("mem", float("nan")), dm.get("pwr", float("nan")), dm.get("pclk", float("nan")), dm.get("mclk", float("nan")), dm.get("fb", float("nan")),
                "%.0f" % dm["rxpci"] if "rxpci" in dm else "-", "%.0f" % dm["txpci"] if "txpci" in dm else "-"))
    if os.path.exists(L + "/threads.tsv"):
        th = collections.defaultdict(lambda: collections.defaultdict(float))
        for ln in open(L + "/threads.tsv"):
            ph, g, i, tid, comm, pct, cpu = ln.rstrip("\n").split("\t")
            th[(ph, g, i)][re.sub(r"[ #]*\d+$", "", comm)] += float(pct)
        print("threads of the first CARLA per GPU (CPU % of one core, summed over threads of the same name; process total first):")
        for (ph, g, i), d in sorted(th.items()):
            if i != "0": continue
            print("  %-2s gpu %s: total %.0f | %s" % (ph, g, sum(d.values()), "  ".join("%s %.0f" % kv for kv in sorted(d.items(), key=lambda kv: -kv[1])[:9])))
    if os.path.exists(L + "/freq.tsv"): print("core frequency kHz p10 / median / p90 / max per phase:", " | ".join(ln.strip().replace("\t", " ") for ln in open(L + "/freq.tsv")))
    for s in m["slots"]:
        d = "%s/%s" % (L, s["dir"])
        if s["slot"] != 0: continue
        st = lap_var(np.load(d + "/still.npy")) if os.path.exists(d + "/still.npy") else float("nan")
        fr = [lap_var(np.load(f)) for f in sorted(glob.glob(d + "/img_A_*.npy"))]
        mean = float(np.load(d + "/still.npy").mean()) if os.path.exists(d + "/still.npy") else float("nan")
        rows = ticks.get((s["gpu"], 0), []); got = sum(int(x["has_img"]) for x in rows if x["phase"] == "A"); na = sum(1 for x in rows if x["phase"] == "A")
        print("  sharpness gpu %d %-7s: still %.1f (pixel mean %.1f); phase A frames n=%d mean %.1f; phase A ticks with a camera frame %d / %d" % (s["gpu"], s["var"], st, mean, len(fr), sum(fr) / len(fr) if fr else float("nan"), got, na))
