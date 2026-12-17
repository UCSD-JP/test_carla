"""cut_sum.py RUN_DIR... : ticks/s of cbat_w3.sh queue runs in the interval where every worker ticks
[latest first tick of any worker, earliest last tick of any worker]; per-tick medians (ticks after 20 of a route)."""
import sys, csv, glob, os, statistics, time
os.environ["TZ"] = "America/Los_Angeles"; time.tzset()
med = lambda v: statistics.median(v) if v else float("nan")
for D in sys.argv[1:]:
    T = {}
    for p in glob.glob(D + "/*/*/ticks.csv"):
        r = [x for x in csv.DictReader(open(p)) if x.get("total")]
        if r: T[p.split("/")[-2]] = r
    if not T: print(D, "no ticks"); continue
    lo = max(float(v[0]["t_end"]) for v in T.values()); hi = min(float(v[-1]["t_end"]) for v in T.values())
    allr = [x for v in T.values() for x in v]; n = sum(1 for x in allr if lo <= float(x["t_end"]) <= hi)
    c = [x for x in allr if lo <= float(x["t_end"]) <= hi and int(x["tick"]) > 20]
    f = lambda k: med([float(x[k]) for x in c])
    print("%s: workers %d, ticks %d, common %s-%s (%.0f s): %.2f ticks/s | median ms: world_tick %.1f sensor_wait %.1f run_step %.1f tree_tick %.1f total %.1f" % (
        os.path.basename(D), len(T), len(allr), time.strftime("%H:%M:%S", time.localtime(lo)), time.strftime("%H:%M:%S", time.localtime(hi)), hi - lo, n / (hi - lo), f("world_tick"), f("sensor_wait"), f("run_step"), f("tree_tick"), f("total")))
