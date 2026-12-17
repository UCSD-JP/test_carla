"""Summary of a natural-end queue run of cbat_w3.sh (QDIR set; task #22). Standard library; reads only the run directory.
  q_summary.py --inflight <worker dir> : queue index of the route this worker was driving when its CARLA died (last queue_claim
                                         without a later route_cleanup whose crash_message is empty), or nothing
  q_summary.py --missing <run dir>     : number of queue indices without a terminal outcome (done, route_failed, or listed in
                                         <run>/queue/failed.txt after the second CARLA death on that route / the restart limit)
  q_summary.py <run dir>               : <run>/q_routes.tsv (one line per claim, restarts included: qi, route, town, worker, how,
                                         claim / town_loaded / sensors_setup / drive_end / cleanup times after the first launch,
                                         ticks, end), <run>/q_run.json, and one summary line on stdout.
end = done (route_cleanup with an empty crash_message: the route ended by itself, any score) | route_failed (route_cleanup with
another crash_message than "Simulation crashed", e.g. an agent error: the evaluator went on to its next route) | carla_died
(no cleanup, or "Simulation crashed": the CARLA died in this route) | open (process still running at the summary). Times in s after launch_start.txt."""
import sys, os, json, glob, csv


def phases(d):
    try: return [json.loads(x) for x in open(os.path.join(d, "phases.jsonl")) if x.strip()]
    except OSError: return []


def claims(P):
    """per queue_claim of one process: dict with its later phases up to the next claim"""
    out = []; cur = None
    for p in P:
        if p.get("phase") == "queue_claim":
            cur = dict(qi=p["qi"], route=p["route"], how=p.get("how", ""), t_claim=p["t"]); out.append(cur)
        elif cur is not None:
            ph = p.get("phase")
            if ph in ("town_loaded", "sensors_setup") and ("t_" + ph) not in cur: cur["t_" + ph] = p["t"]
            elif ph == "drive_end": cur["t_drive_end"] = p["t"]; cur["ticks"] = p.get("ticks", "")
            elif ph == "route_cleanup": cur["t_cleanup"] = p["t"]; cur["crash_message"] = p.get("crash_message", "")
    return out


def inflight(d):
    c = claims(phases(d))
    if c and not ("t_cleanup" in c[-1] and c[-1].get("crash_message", "") == ""): print(c[-1]["qi"])


def summary(O):
    t0 = float(open(os.path.join(O, "launch_start.txt")).read())
    town = {}
    qt = os.path.join(O, "queue", "queue.tsv")
    if os.path.exists(qt):
        for r in csv.DictReader(open(qt), delimiter="\t"): town[int(r["qi"])] = r["town"]
    nq = len(town)
    rows = []
    for d in sorted(glob.glob(os.path.join(O, "*"))):
        if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "phases.jsonl")): continue
        w = os.path.basename(d); alive = not os.path.exists(os.path.join(O, "mk_end.txt"))
        for c in claims(phases(d)):
            cm = c.get("crash_message", "")
            if "t_cleanup" in c and cm == "": end = "done"
            elif "t_cleanup" in c and cm != "Simulation crashed": end = "route_failed"
            elif alive and "_crash" not in w and "t_cleanup" not in c: end = "open"
            else: end = "carla_died"
            r = dict(qi=c["qi"], route=c["route"], town=town.get(c["qi"], ""), worker=w, how=c["how"], end=end, ticks=c.get("ticks", ""), crash_message=cm)
            for k in ("t_claim", "t_town_loaded", "t_sensors_setup", "t_drive_end", "t_cleanup"):
                r[k] = round(c[k] - t0, 1) if k in c else ""
            rows.append(r)
    rows.sort(key=lambda r: (r["qi"], r["t_claim"]))
    cols = ["qi", "route", "town", "worker", "how", "end", "ticks", "t_claim", "t_town_loaded", "t_sensors_setup", "t_drive_end", "t_cleanup", "crash_message"]
    with open(os.path.join(O, "q_routes.tsv"), "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows: f.write("\t".join(str(r[c]) for c in cols) + "\n")
    done = {r["qi"] for r in rows if r["end"] == "done"}; rfail = {r["qi"] for r in rows if r["end"] == "route_failed"} - done
    ff = os.path.join(O, "queue", "failed.txt"); cfail = {int(x.split()[0]) for x in open(ff) if x.strip()} - done - rfail if os.path.exists(ff) else set()
    ends = sorted(r["t_cleanup"] for r in rows if r["end"] == "done")
    ticks = sum(int(r["ticks"]) for r in rows if r["end"] == "done" and str(r["ticks"]).isdigit())
    mk = ends[-1] if ends else None
    k90 = -(-9 * nq // 10)   # ceil(0.9 nq)
    t90 = ends[k90 - 1] if nq and len(ends) >= k90 > 0 else None
    failed = sorted(set(range(nq)) - done)
    res = dict(routes=nq, routes_done=len(done), routes_route_failed=sorted(rfail), routes_carla_failed=sorted(cfail),
               routes_without_outcome=sorted(set(range(nq)) - done - rfail - cfail), routes_not_done=failed, deaths=sum(1 for r in rows if r["end"] == "carla_died"),
               ticks_done=ticks, makespan_s=mk, ticks_per_s=round(ticks / mk, 2) if mk else None,
               t_90pct_routes_s=t90, tail_s=round(mk - t90, 1) if (mk and t90) else None)
    json.dump(res, open(os.path.join(O, "q_run.json"), "w"), indent=1)
    if MISSING: print(len(res["routes_without_outcome"])); return
    print(f"queue: {len(done)}/{nq} routes done, {len(rfail)} ended with a route failure, {len(cfail)} left failed after CARLA deaths, "
          f"{len(res['routes_without_outcome'])} without outcome, {res['deaths']} CARLA deaths, {ticks} ticks, makespan {mk} s (first launch -> last clean route end), "
          f"{res['ticks_per_s']} ticks/s, 90 % of routes by {t90} s, tail {res['tail_s']} s; not done {failed}")


MISSING = False
if __name__ == "__main__":
    if sys.argv[1] == "--inflight": inflight(sys.argv[2])
    elif sys.argv[1] == "--missing": MISSING = True; summary(sys.argv[2])
    else: summary(sys.argv[1])
