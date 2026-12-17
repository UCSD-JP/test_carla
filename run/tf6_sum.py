"""tf6_sum.py RUN_DIR... : table of tf6_multi.sh runs (results/2026-12-17/tf6/NAME). Standard library only; reads the run directory.
Common interval = [latest first-tick time of any worker, earliest last-tick time of any worker]: every worker has ticked before
it and ticks after it (route loads between a worker's routes are inside). Ticks/s is the sum over workers in that interval; the
per-tick medians (ms) are over all ticks of all workers in it; dmon means per GPU are over the same interval."""
import sys, os, csv, glob, json, time, statistics, collections
os.environ["TZ"] = "America/Los_Angeles"; time.tzset()
med = lambda v: statistics.median(v) if v else float("nan")
for D in sys.argv[1:]:
    ws = sorted(glob.glob(D + "/w[0-9]*")); T = {}
    for w in ws:
        p = w + "/ticks.csv"
        if os.path.exists(p): T[os.path.basename(w)] = [r for r in csv.DictReader(open(p)) if r.get("total")]
    T = {k: v for k, v in T.items() if v}
    print("\n== %s  %s" % (D, open(D + "/run.txt").read().strip().replace("\n", " | ") if os.path.exists(D + "/run.txt") else ""))
    if not T: print("no ticks"); continue
    out = collections.Counter(open(w + "/outcome.txt").read().strip() if os.path.exists(w + "/outcome.txt") else "none" for w in ws)
    lo = max(float(v[0]["t_end"]) for v in T.values()); hi = min(float(v[-1]["t_end"]) for v in T.values())
    t0 = min(float(v[0]["t_end"]) for v in T.values()); t1 = max(float(v[-1]["t_end"]) for v in T.values())
    allr = [r for v in T.values() for r in v]; routes = len(set((k, r["route"]) for k, v in T.items() for r in v))
    print("workers with ticks %d of %d; outcomes %s; routes ticked %d; ticks %d; first tick -> last tick %.0f s" % (len(T), len(ws), dict(out), routes, len(allr), t1 - t0))
    c = [r for r in allr if lo <= float(r["t_end"]) <= hi and int(r["tick"]) > 20]
    if hi - lo < 30 or not c: print("no common interval (%.0f s)" % (hi - lo)); continue
    n_all = sum(1 for r in allr if lo <= float(r["t_end"]) <= hi)
    f = lambda k: med([float(r[k]) for r in c])
    p = lambda k, q: sorted(float(r[k]) for r in c)[int(len(c) * q)]
    print("common interval %.0f s (%s - %s): %.2f ticks/s total, %.2f per worker" % (hi - lo, time.strftime("%H:%M:%S", time.localtime(lo)), time.strftime("%H:%M:%S", time.localtime(hi)), n_all / (hi - lo), n_all / (hi - lo) / len(T)))
    print("per tick, median ms (ticks after 20 of a route): world_tick %.1f  sensor_wait %.1f  run_step %.1f (p10 %.1f, p90 %.1f)  tree_tick %.1f  total %.1f" % (f("world_tick"), f("sensor_wait"), f("run_step"), p("run_step", 0.1), p("run_step", 0.9), f("tree_tick"), f("total")))
    if os.path.exists(D + "/dmon.txt"):
        slo, shi = time.strftime("%H:%M:%S", time.localtime(lo)), time.strftime("%H:%M:%S", time.localtime(hi)); g = collections.defaultdict(list)
        for ln in open(D + "/dmon.txt"):
            x = ln.split()
            if len(x) < 14 or x[0].startswith("#") or not (slo <= x[0] <= shi): continue
            try: g[x[1]].append((float(x[5]), float(x[2]), float(x[13])))
            except ValueError: pass
        print("GPU busy % / W / memory MiB in the common interval: " + "  ".join("gpu%s %.1f / %.0f / %.0f" % (k, *(sum(a[i] for a in v) / len(v) for i in range(3))) for k, v in sorted(g.items())))
    ph = collections.defaultdict(list)
    for w in ws:
        if not os.path.exists(w + "/phases.jsonl"): continue
        for ln in open(w + "/phases.jsonl"):
            try: j = json.loads(ln)
            except ValueError: continue
            if "dt" in j: ph[j["phase"]].append(j["dt"])
    print("phase seconds, median (n): " + "  ".join("%s %.1f (%d)" % (k, med(v), len(v)) for k, v in ph.items() if k in ("load_world", "agent_setup", "sensors_setup", "route_scenario_built", "cleanup", "town_loaded", "route_end")))
    sc = []
    for w in ws:
        try: sc += [(x["route_id"], x["status"], x["scores"]["score_composed"]) for x in json.load(open(w + "/results.json"))["_checkpoint"]["records"]]
        except Exception: pass
    if sc: print("route records %d: status %s; mean composed score %.1f (routes cut at the tick cap: not a Driving Score)" % (len(sc), dict(collections.Counter(s[1] for s in sc)), sum(s[2] for s in sc) / len(sc)))
