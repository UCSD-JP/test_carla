"""q_scores_1216.py RUN [RUN_REF] : scores of a natural-end queue run (cbat_w3.sh, QDIR). Standard library; reads only the run
directories. For RUN: every record of every worker's results.json (crash directories included), one record per route (a route
with a finished record keeps it; a route without any record counts 0 = crash rule). Prints the mean Driving Score, route
completion, the status counts and infraction counts. With RUN_REF: per-route comparison (score, game time, ticks from q_routes.tsv)."""
import sys, json, glob, os, csv, collections

def load(run):
    rec = {}
    for f in sorted(glob.glob(os.path.join(run, "*", "results.json"))):
        try: d = json.load(open(f))
        except Exception: continue
        for r in d.get("_checkpoint", {}).get("records", []):
            rid = r["route_id"].split("_rep")[0]
            if rid not in rec or r.get("status") in ("Completed", "Perfect"): rec[rid] = r
    ticks = {}
    p = os.path.join(run, "q_routes.tsv")
    if os.path.exists(p):
        for row in csv.DictReader(open(p), delimiter="\t"):
            if row["end"] == "done" and row["ticks"]: ticks[row["route"]] = (int(row["ticks"]), row["town"], float(row["t_drive_end"]) - float(row["t_sensors_setup"]))
    routes = [l.split("\t") for l in open(os.path.join(run, "queue", "queue.tsv")).read().splitlines()]
    ids = ["RouteScenario_" + l[1] for l in routes[1:] if len(l) > 1]
    return rec, ticks, ids

def show(name, rec, ticks, ids):
    n = len(ids); ds = [rec[i]["scores"]["score_composed"] if i in rec else 0.0 for i in ids]
    rc = [rec[i]["scores"]["score_route"] if i in rec else 0.0 for i in ids]
    st = collections.Counter(rec[i]["status"] if i in rec else "no record" for i in ids)
    inf = collections.Counter()
    for i in ids:
        if i in rec:
            for k, v in rec[i]["infractions"].items():
                if v: inf[k] += len(v)
    gt = sum(rec[i]["meta"].get("duration_game", 0) for i in ids if i in rec)
    print(f"{name}: routes {n}, records {sum(i in rec for i in ids)}, Driving Score mean {sum(ds)/n:.2f}, route completion mean {sum(rc)/n:.2f}, "
          f"success (score 100) {sum(x == 100 for x in ds)}, game time total {gt:.0f} s, ticks (done routes) {sum(ticks[i][0] for i in ids if i in ticks)}")
    print("  status:", dict(st)); print("  infractions:", dict(inf))

a = load(sys.argv[1]); show(os.path.basename(sys.argv[1].rstrip("/")) + " [" + sys.argv[1].split("/results/")[-1].split("/")[0] + "]", *a)
if len(sys.argv) > 2:
    b = load(sys.argv[2]); show(os.path.basename(sys.argv[2].rstrip("/")) + " [" + sys.argv[2].split("/results/")[-1].split("/")[0] + "]", *b)
    both = [i for i in a[2] if i in a[0] and i in b[0]]
    d = [(a[0][i]["scores"]["score_composed"] - b[0][i]["scores"]["score_composed"], i) for i in both]
    print(f"routes with a record in both: {len(both)}; score higher in the first {sum(x > 0.5 for x, _ in d)}, lower {sum(x < -0.5 for x, _ in d)}, same (within 0.5) {sum(abs(x) <= 0.5 for x, _ in d)}; "
          f"mean difference {sum(x for x, _ in d)/len(d):+.2f}")
    tb = [i for i in both if i in a[1] and i in b[1]]
    ta = sum(a[1][i][0] for i in tb); tr = sum(b[1][i][0] for i in tb); da = sum(a[1][i][2] for i in tb); dr = sum(b[1][i][2] for i in tb)
    print(f"routes done in both: {len(tb)}; ticks {ta} vs {tr} ({(ta/tr-1)*100:+.1f} %); drive wall time summed {da:.0f} s vs {dr:.0f} s ({(da/dr-1)*100:+.1f} %); "
          f"s per tick {da/ta:.3f} vs {dr/tr:.3f} ({(da/ta/(dr/tr)-1)*100:+.1f} %)")
    big = sorted(((a[1][i][0] - b[1][i][0], i) for i in tb), key=lambda x: x[0])
    for dt, i in big[:6] + big[-4:]:
        print(f"  {i} {a[1][i][1]}: ticks {a[1][i][0]} vs {b[1][i][0]}; score {a[0][i]['scores']['score_composed']:.1f} vs {b[0][i]['scores']['score_composed']:.1f}; "
              f"route {a[0][i]['scores']['score_route']:.0f} vs {b[0][i]['scores']['score_route']:.0f}; status {a[0][i]['status']} | {b[0][i]['status']}")
