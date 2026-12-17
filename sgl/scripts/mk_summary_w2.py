"""mk_summary_w2.py = mk_summary.py + the U-layout comparison (UE2 vs E2, UE0n vs E0n) for the second window.
Summaries for cbat_e.sh MODE=mk (fixed work: every worker drives REPS routes of MAXT ticks). Standard library only.
 --done O MINTICKS   per worker "<worker> <completed routes> <route errors> <first route error or ->". A completed route =
                     drive_end without crash message and with ticks >= MINTICKS, followed by its route_cleanup without crash
                     message; counted over the worker's directory and its <worker>_crash<n> directories (a CARLA that died and
                     was started again by the driver). A route error = a route in any directory of the worker that ended but
                     cannot count: drive_end or route_cleanup with a crash message other than "Simulation crashed" (the
                     evaluator goes on to the next repetition after "Agent crashed" and "TickRuntime", so the worker could
                     never reach REPS), or a clean drive_end with fewer ticks than MINTICKS. The driver fails the attempt at
                     the first route error (FAILED_ROUTE). "Simulation crashed" is the CARLA death, which the driver restarts.
 --run O [--write-window]
                     O/mk_run.json and O/mk_workers.tsv, one line on stdout. Files read: launch_start.txt (before the first
                     worker launch), mk_end.txt (the driver saw the end), mk_params.txt ("reps=4 maxt=160 stag=12 k=16"),
                     arm.txt ("<arm> <pass> <try>"), status, e2_flag, srv_start.txt, cond_end.txt, per worker t_launch,
                     phases.jsonl, ticks.csv.
                     makespan_s = worker makespan: launch_start -> the last route_cleanup of a completed route (only when
                     status is OK and every worker has exactly REPS completed routes); elapsed_s = launch_start -> mk_end for
                     every attempt. Around it: server_start_s (srv_start -> launch_start), teardown_s (mk_end -> the end of
                     the cleanup wait: GPUs free again, or 120 s; gpus_free_end.txt holds 1 or 0), total_s = srv_start ->
                     cond_end = the whole wall time of the attempt.
                     Worker timeline: every second between launch_start and the end belongs to one state, so each row of
                     mk_workers.tsv sums to the same length:
                       wait_turn (start spacing), proc_start (launch -> server_spawn), fixed_wait (the evaluator's 60 s),
                       connect, route_prep, town_load, scenario_build, agent_setup, sensors, drive, cleanup,
                       restart, idle_done (own work finished, others still run), unfinished (after the last phase line
                       of a worker that did not finish).
                     restart: in a directory of a dead CARLA everything after its last completed route (its whole life
                     when it completed none), the time until the next launch, and the start phases of the next process
                     when the worker had already been through a start that led to a completed route. One start per
                     worker is counted as start; the rest is restart. restart_worker_s is the sum over workers (worker
                     seconds); it is not a part of makespan_s that can be subtracted from it.
                     Common interval (auxiliary, for cause analysis; workers that load a route in it are included): from the
                     moment the last worker reached sensors_setup of its first completed route to the moment the first worker
                     finished its last route; ticks of all workers with t_end inside / length. After a restart the ticks of
                     the route that died are inside too (common.ticks_not_completed: ticks of a worker outside its own
                     completed routes). --write-window writes the
                     interval to window_start.txt / window_end.txt (when it is at least 20 s long) so that perreq_sgl_v2.py
                     reads the calls of that interval.
 --results RES       RES/attempts.tsv: every condition directory in time order, failed ones included, with valid = 1 only for
                     status OK (exactly), every worker with exactly REPS completed routes and no e2_flag; runs the driver
                     skipped (RES/skipped.tsv) are rows with status SKIPPED and the reason. RES/summary_mk.tsv: valid runs per
                     arm and the comparisons (E0n to E0, E1n to E0n, E2 to E0n; the same with the C prefix for the C layout,
                     and C to D per condition), per run label first: only runs with the same label (p1, p2) in both arms
                     are paired.
                     Three times with their own names in both files (mk_run.json keeps the keys makespan_s and total_s):
                       worker_makespan_s   first worker launch -> last route cleanup of a valid run
                       attempt_total_s     server start -> end of the cleanup wait of one attempt, valid or not
                       completion_cost_s   sum of attempt_total_s over the attempts of one assigned work (work_id = arm:run
                                           label, attempt = the try) up to its valid attempt, failed attempts included
                     cleanup_failed = 1 when the GPUs were not free at the end of the 120 s cleanup wait (gpus_free_at_end
                     = 0): attempt_total_s of that attempt is the end of the wait, not of the cleanup."""
import collections, glob, json, os, re, statistics as st, sys, time

STATES = ["wait_turn", "proc_start", "fixed_wait", "connect", "route_prep", "town_load", "scenario_build", "agent_setup",
          "sensors", "drive", "cleanup", "restart", "idle_done", "unfinished"]
BY_PHASE = dict(server_spawn="proc_start", server_fixed_wait_done="fixed_wait", connect_ok="connect", tm_ready="connect",
                route_start="route_prep", town_loaded="town_load", route_scenario_built="scenario_build",
                agent_setup="agent_setup", sensors_setup="sensors", drive_end="drive", route_cleanup="cleanup",
                crash_kill_own_server="cleanup")
START = ("proc_start", "fixed_wait", "connect")

def num(path, default=None):
    try: return float(open(path).read().split()[0])
    except (OSError, ValueError, IndexError): return default
def txt(path):
    try: return open(path).read().strip()
    except OSError: return ""
def phases(d):
    out = []
    try:
        for l in open(d + "/phases.jsonl"):
            try: r = json.loads(l)
            except ValueError: continue          # a line cut by a kill
            if isinstance(r, dict) and "phase" in r and "t" in r: out.append(r)
    except OSError: pass
    return out
CARLA_DEAD = re.compile(r"Signal=11|Signal 11|timed out waiting|VK_ERROR|LowLevelFatalError|Fatal error")   # same lines as crashed() in the driver
def carla_dead(O):   # workers whose current CARLA (not one that was already restarted) left a crash line
    out = []
    for w in workers(O):
        try: hit = bool(CARLA_DEAD.search(open(f"{O}/{w}/carla.log", errors="replace").read()))
        except OSError: hit = False
        if hit: out.append(w)
    return out
def workers(O):
    ws = [os.path.basename(d) for d in glob.glob(O + "/victim") + glob.glob(O + "/int_*") if "_crash" not in os.path.basename(d)]
    seen = {os.path.basename(d).rsplit("_crash", 1)[0] for d in glob.glob(O + "/*_crash*")}          # a worker whose restart did not come up
    return sorted(set(ws) | seen, key=lambda w: 0 if w == "victim" else int(w.split("_")[1]))
def incs(O, w):   # the worker's directories in time order: <w>_crash1, <w>_crash2, <w>
    ds = sorted(glob.glob(f"{O}/{w}_crash*"), key=lambda d: int(d.rsplit("_crash", 1)[1])) + [f"{O}/{w}"]
    return [d for d in ds if os.path.isdir(d)]
PILOT = os.environ.get("B2D_PILOT") == "1"   # natural-end pilot: a route that ended for any reason but a CARLA death is finished
def routes(ev, mint):
    """routes of one process: list of dict(start, end, ticks, ok, bad, dts); ok = completed, bad = route error or "" (see --done)"""
    out = []; cur = None; sim = ("", "Simulation crashed")
    for e in ev:
        p = e["phase"]
        if p == "route_start": cur = dict(start=e["t"], end=None, ticks=0, ok=False, drive_ok=False, bad="", dts={}); out.append(cur)
        elif cur is not None and cur["end"] is None:
            if p in ("town_loaded", "route_scenario_built", "agent_setup", "sensors_setup"): cur["dts"][BY_PHASE[p]] = e.get("dt")
            if p == "sensors_setup": cur["sensors_t"] = e["t"]
            if p == "drive_end":
                cm = e.get("crash_message", "") or ""; cur["ticks"] = e.get("ticks", 0) or 0; cur["dts"]["drive"] = e.get("dt")
                cur["drive_ok"] = cm == "" and cur["ticks"] >= mint
                if PILOT: cur["drive_ok"] = cm != "Simulation crashed"; cur["msg"] = cm; continue
                if cm not in sim: cur["bad"] = "drive_end:" + "_".join(cm.split())
                elif cm == "" and cur["ticks"] < mint: cur["bad"] = f"short:{cur['ticks']}_ticks"
            if p == "route_cleanup":
                cm = e.get("crash_message", "") or ""
                cur["end"] = e["t"]; cur["dts"]["cleanup"] = e.get("dt"); cur["ok"] = cur["drive_ok"] and cm == ""
                if PILOT: cur["ok"] = cur["drive_ok"] and cm != "Simulation crashed"; continue
                if not cur["bad"] and cm not in sim: cur["bad"] = "route_cleanup:" + "_".join(cm.split())
    return out
def done(O, mint):
    return {w: sum(r["ok"] for d in incs(O, w) for r in routes(phases(d), mint)) for w in workers(O)}
def bad(O, mint):   # route errors of every process of the worker (<worker>_crash<n> too): a route that a CARLA death cut has no error of its own ("" or "Simulation crashed")
    return {w: [r["bad"] for d in incs(O, w) for r in routes(phases(d), mint) if r["bad"]] for w in workers(O)}

def worker_timeline(O, w, T0, T1, mint, reps):
    S = collections.OrderedDict((k, 0.0) for k in STATES); D = incs(O, w); t = T0; nd = 0; started = False; first = True
    info = dict(worker=w, respawns=len(D) - 1, routes_done=0, ticks_done=0, gpu="", launch_offset_s=None, first_drive_t=None, last_done_t=None, route_dts=[])
    def add(state, a, b):
        a, b = max(a, T0), min(b, T1)
        if b > a: S[state] += b - a
    for i, d in enumerate(D):
        ev = phases(d); dead = i < len(D) - 1; R = routes(ev, mint)
        tl = num(d + "/t_launch"); tl = tl if tl is not None else (ev[0]["t"] if ev else t)
        if first: info["launch_offset_s"] = round(tl - T0, 1); first = False
        add("restart" if i else "wait_turn", t, tl); t = tl
        for e in ev:
            if e["phase"] == "server_spawn" and info["gpu"] == "": info["gpu"] = e.get("gpu", "")
        okr = [r for r in R if r["ok"]]; last_ok = max((r["end"] for r in okr), default=None)
        for r in okr:
            info["route_dts"].append(r["dts"]); info["ticks_done"] += r["ticks"]
            if info["first_drive_t"] is None: info["first_drive_t"] = r.get("sensors_t")
        nd += len(okr)
        for e in ev:
            s = BY_PHASE.get(e["phase"])
            if s is None: continue
            if dead and (last_ok is None or e["t"] > last_ok): s = "restart"          # nothing after the last completed route counts
            elif started and s in START: s = "restart"                                    # a second start of this worker
            elif s == "route_prep" and started and not any(r["start"] < e["t"] for r in R): s = "restart"   # ... up to its first route
            add(s, t, e["t"]); t = max(t, e["t"])
        if okr: started = True; info["last_done_t"] = last_ok
        if dead:
            nx = num(D[i + 1] + "/t_launch"); nx = nx if nx is not None else t
            add("restart", t, nx); t = max(t, nx)
    add("idle_done" if nd >= reps else "unfinished", t, T1)
    info["routes_done"] = nd; info["states"] = S
    return info

def med(v):
    v = [x for x in v if x is not None]
    return round(st.median(v), 2) if v else None
def tick_times(O, w):
    out = []
    for d in incs(O, w):
        try:
            f = open(d + "/ticks.csv"); c = f.readline().strip().split(",").index("t_end")
            for l in f:
                try: out.append(float(l.split(",")[c]))
                except (ValueError, IndexError): pass
        except (OSError, ValueError): pass
    return out

def run(O, write_window=False):
    O = O.rstrip("/"); P = dict(kv.split("=") for kv in txt(O + "/mk_params.txt").split() if "=" in kv)
    reps = int(P.get("reps", 0)); mint = int(P.get("maxt", 0)); arm = (txt(O + "/arm.txt").split() + ["", "", ""])[:3]
    T0 = num(O + "/launch_start.txt"); ws = workers(O); status = txt(O + "/status")
    R = dict(dir=os.path.basename(O), arm=arm[0], run=arm[1], attempt=arm[2], status=status, e2_flag=txt(O + "/e2_flag"), reps=reps, maxt=mint,
             stag=P.get("stag", ""), k=int(P.get("k", len(ws) or 0)), launch_start=T0, makespan_s=None, elapsed_s=None, routes_done=0,
             routes_expected=int(P.get("k", len(ws) or 0)) * reps, routes_bad=0, ticks_done=0, respawns=0, restart_worker_s=0.0, valid=0, reason="")
    if T0 is None or not reps: R["reason"] = "not a makespan run (no launch_start.txt or mk_params.txt)"; R["gpus_free_at_end"] = txt(O + "/gpus_free_end.txt"); return R
    dn = done(O, mint); ends = [r["end"] for w in ws for d in incs(O, w) for r in routes(phases(d), mint) if r["ok"]]
    R["routes_done"] = sum(dn.values()); complete = bool(ws) and len(ws) == R["k"] and all(n == reps for n in dn.values())
    bd = [f"{w}:{b}" for w, v in bad(O, mint).items() for b in v]; R["routes_bad"] = len(bd); ok = status == "OK"
    Tend = num(O + "/mk_end.txt"); Tend = Tend if Tend is not None else max(ends + [T0])
    T1 = max(ends) if complete and ok else Tend          # an unfinished run has no makespan: its timeline ends where the driver stopped it
    R["elapsed_s"] = round(Tend - T0, 1)
    if complete and ok: R["makespan_s"] = round(T1 - T0, 1)
    srv = num(O + "/srv_start.txt"); ce = num(O + "/cond_end.txt")
    R["server_start_s"] = round(T0 - srv, 1) if srv is not None else None; R["teardown_s"] = round(ce - Tend, 1) if ce is not None else None
    R["total_s"] = round(ce - srv, 1) if srv is not None and ce is not None else None; R["gpus_free_at_end"] = txt(O + "/gpus_free_end.txt")
    W = [worker_timeline(O, w, T0, T1, mint, reps) for w in ws]
    R["ticks_done"] = sum(x["ticks_done"] for x in W); R["respawns"] = sum(x["respawns"] for x in W)
    tot = collections.OrderedDict((k, round(sum(x["states"][k] for x in W), 1)) for k in STATES)
    R["state_worker_s"] = tot; R["restart_worker_s"] = tot["restart"]; allw = sum(tot.values()) or 1.0
    R["state_share_pct"] = collections.OrderedDict((k, round(100 * v / allw, 1)) for k, v in tot.items())
    dts = [d for x in W for d in x["route_dts"]]
    R["route_median_s"] = {k: med([d.get(k) for d in dts]) for k in ("town_load", "scenario_build", "agent_setup", "sensors", "drive", "cleanup")}
    R["tick_s_median"] = med([d["drive"] / mint for d in dts if d.get("drive") and mint])
    # auxiliary: the common interval
    fd = [x["first_drive_t"] for x in W]; ld = [x["last_done_t"] for x in W if x["routes_done"] >= reps]
    C = dict(start_s=None, end_s=None, length_s=None, ticks=None, ticks_not_completed=None, ticks_per_s=None, note="")
    if W and all(v is not None for v in fd) and len(ld) == len(W):
        a, b = max(fd), min(ld); C.update(start_s=round(a - T0, 1), end_s=round(b - T0, 1), length_s=round(b - a, 1))
        if b - a >= 20:
            n = sum(1 for w in ws for t in tick_times(O, w) if a <= t <= b); C.update(ticks=n, ticks_per_s=round(n / (b - a), 2))
            sp = {w: [(r["start"], r["end"]) for d in incs(O, w) for r in routes(phases(d), mint) if r["ok"]] for w in ws}   # per worker: its own completed routes
            C["ticks_not_completed"] = sum(1 for w in ws for t in tick_times(O, w) if a <= t <= b and not any(x <= t <= y for x, y in sp[w]))
            if write_window and not os.path.exists(O + "/window_start.txt"):
                open(O + "/window_start.txt", "w").write(f"{a:.6f}\n"); open(O + "/window_end.txt", "w").write(f"{b:.6f}\n")
                open(O + "/window_kind.txt", "w").write("common interval of a makespan run (mk_summary.py): the last worker's sensors_setup of its first completed route -> the first worker's last route_cleanup; route loads inside it are included\n")
        else: C["note"] = "shorter than 20 s" if b > a else "the workers' driving spans do not overlap"
    else: C["note"] = "no common interval (a worker never drove or did not finish)"
    R["common"] = C
    why = []
    if not ok: why.append("status=" + (status or "none"))
    if not complete: why.append(f"routes {R['routes_done']}/{R['routes_expected']}" + ("" if R["routes_done"] != R["routes_expected"] else " (not exactly REPS per worker)"))
    if bd: why.append("route_error " + ",".join(bd[:4]) + (f" (+{len(bd) - 4})" if len(bd) > 4 else ""))
    if R["e2_flag"]: why.append("e2_flag=" + R["e2_flag"])
    R["carla_crash_line"] = carla_dead(O)
    if why and R["carla_crash_line"]: why.append("carla_crash_line " + ",".join(R["carla_crash_line"]))   # a note beside the reason, not a validity rule
    R["valid"] = int(not why); R["reason"] = "; ".join(why)
    with open(O + "/mk_workers.tsv", "w") as f:
        f.write("\t".join(["worker", "render_gpu", "launch_offset_s", "routes_done", "ticks_done", "respawns", "last_route_done_s"] + STATES + ["sum_s"]) + "\n")
        for x in W:
            f.write("\t".join(str(v) for v in [x["worker"], x["gpu"], x["launch_offset_s"], x["routes_done"], x["ticks_done"], x["respawns"],
                    "" if x["last_done_t"] is None else round(x["last_done_t"] - T0, 1)] + [round(x["states"][k], 1) for k in STATES] + [round(sum(x["states"].values()), 1)]) + "\n")
    json.dump(R, open(O + "/mk_run.json", "w"), indent=1)
    return R

def cf(R):   # 1 = the GPUs were not free when the cleanup wait ended (resource cleanup failure), 0 = free, None = the wait was not reached
    return {"0": 1, "1": 0}.get(R.get("gpus_free_at_end") or "")
HDR = dict(makespan_s="worker_makespan_s", total_s="attempt_total_s")   # column names in attempts.tsv

def line(R):
    if R.get("launch_start") is None or not R.get("reps"): return f"{R['dir']}: {R['reason']}"
    c = R["common"]; s = R["state_share_pct"]
    return (f"{R['dir']} arm={R['arm']} run={R['run']} attempt={R['attempt']} status={R['status']} valid={R['valid']}{' (' + R['reason'] + ')' if R['reason'] else ''} "
            f"worker_makespan_s={R['makespan_s']} elapsed_s={R['elapsed_s']} attempt_total_s={R.get('total_s')}{' CLEANUP_FAILED(GPUs not free when the cleanup wait ended)' if cf(R) == 1 else ''} routes={R['routes_done']}/{R['routes_expected']} ticks={R['ticks_done']} respawns={R['respawns']} restart_worker_s={R['restart_worker_s']} "
            f"share%[start={round(s['wait_turn'] + s['proc_start'] + s['fixed_wait'] + s['connect'], 1)} load={round(s['route_prep'] + s['town_load'] + s['scenario_build'] + s['agent_setup'] + s['sensors'], 1)} "
            f"drive={s['drive']} cleanup={s['cleanup']} restart={s['restart']} idle_done={s['idle_done']} unfinished={s['unfinished']}] "
            f"common[{c['start_s']}-{c['end_s']} s: {c['ticks_per_s']} ticks/s{' ' + c['note'] if c['note'] else ''}]")

def results(RES):
    RES = RES.rstrip("/"); rows = []
    for O in sorted(glob.glob(RES + "/*/")):
        O = O.rstrip("/")
        if not (os.path.exists(O + "/status") or os.path.exists(O + "/arm.txt")): continue
        R = run(O) if os.path.exists(O + "/mk_params.txt") and os.path.exists(O + "/launch_start.txt") else None
        t = num(O + "/srv_start.txt") or num(O + "/launch_start.txt") or os.path.getmtime(O)
        if R is None:
            arm = (txt(O + "/arm.txt").split() + ["", "", ""])[:3]; ce = num(O + "/cond_end.txt"); s0 = num(O + "/srv_start.txt")
            R = dict(dir=os.path.basename(O), arm=arm[0], run=arm[1], attempt=arm[2], status=txt(O + "/status"), e2_flag=txt(O + "/e2_flag"), valid=0,
                     reason="not a makespan run" if os.path.exists(O + "/launch_start.txt") else "no worker was launched", total_s=round(ce - s0, 1) if ce and s0 else None, gpus_free_at_end=txt(O + "/gpus_free_end.txt"))
        R["t"] = t; rows.append(R)
    for l in txt(RES + "/skipped.tsv").splitlines():          # runs of the main order that the driver did not start: "<epoch>\t<arm>\t<run>\tSKIP <name>: <reason>"
        p = l.split("\t")
        if len(p) == 4 and p[3].startswith("SKIP "):
            name, _, why = p[3][5:].partition(": ")
            rows.append(dict(dir=name, arm=p[1], run=p[2], attempt="", status="SKIPPED", e2_flag="", valid=0, reason=why, t=float(p[0])))
    rows.sort(key=lambda r: r["t"])
    cols = ["dir", "start", "arm", "run", "attempt", "status", "e2_flag", "valid", "reason", "makespan_s", "elapsed_s", "server_start_s", "teardown_s", "total_s", "gpus_free_at_end",
            "routes_done", "routes_expected", "routes_unfinished", "routes_bad", "ticks_done", "respawns", "restart_worker_s", "common_len_s", "common_ticks_per_s", "tick_s_median", "work_id", "cleanup_failed"]
    with open(RES + "/attempts.tsv", "w") as f:
        f.write("\t".join(HDR.get(k, k) for k in cols) + "\n")
        for R in rows:
            c = R.get("common") or {}
            R.update(start=time.strftime("%m-%d %H:%M:%S", time.localtime(R["t"])), common_len_s=c.get("length_s"), common_ticks_per_s=c.get("ticks_per_s"),
                     routes_unfinished=(R["routes_expected"] - R["routes_done"]) if "routes_expected" in R else None,
                     work_id=f"{R['arm']}:{R['run']}" if R["arm"] not in ("", "gate") else "", cleanup_failed=cf(R))
            f.write("\t".join("" if R.get(k) is None else str(R.get(k)) for k in cols) + "\n")
    allm = [R for R in rows if R["arm"] not in ("", "gate")]; arms = []
    main = [R for R in allm if R["status"] != "SKIPPED"]; skipped = [R for R in allm if R["status"] == "SKIPPED"]
    for R in allm:
        if R["arm"] not in arms: arms.append(R["arm"])
    V = {a: [R for R in main if R["arm"] == a and R["valid"]] for a in arms}
    pct = lambda x, y: "" if x is None or y is None or not y else f"{100 * (x - y) / y:+.1f}"
    works = collections.OrderedDict()                       # assigned work = (arm, run label), in time order; its rows = attempts and skips
    for R in allm: works.setdefault((R["arm"], R["run"]), []).append(R)
    def cost(a, lab):   # one assigned work: attempts, the valid one or None, seconds spent in all attempts, attempts without a time, cleanup failures
        A = [R for R in works.get((a, lab), []) if R["status"] != "SKIPPED"]; v = [R for R in A if R["valid"]]
        return A, (v[0] if v else None), round(sum(R.get("total_s") or 0 for R in A), 1), sum(1 for R in A if R.get("total_s") is None), sum(1 for R in A if cf(R) == 1)
    mark = lambda R: "!" if cf(R) == 1 else ""
    with open(RES + "/summary_mk.tsv", "w") as f:
        for k, reps, maxt in sorted({(R["k"], R["reps"], R["maxt"]) for R in main if R.get("reps")}):
            f.write(f"# workload of one run: {k} workers x {reps} episodes x {maxt} ticks = {k * reps * maxt} ticks of fixed-length work; route load, setup and cleanup between the episodes are inside. "
                    f"Not a route-completion or Driving Score evaluation: every episode is the same route cut at {maxt} ticks, and 'an episode shorter than {maxt} ticks is not valid' is a rule of this workload only\n")
        f.write("# valid = status OK, every worker with exactly REPS completed routes, no e2_flag; every other attempt is in attempts.tsv with its reason and time\n")
        f.write("# three times, not interchangeable. worker_makespan_s = first worker launch -> last route cleanup of a valid run (start spacing, the 60 s start wait, loads, cleanups and restarts inside; server start and teardown not inside). "
                "attempt_total_s = server start -> end of the cleanup wait of one attempt, valid or not. completion_cost_s = sum of attempt_total_s over all attempts of one assigned work (arm + run label) up to its valid attempt, "
                "failed attempts included; empty when the work was never completed (spent_s is the time it took anyway)\n")
        f.write("# cleanup_failed (! beside a time) = the GPUs were not free when the 120 s cleanup wait ended (attempts.tsv gpus_free_at_end = 0): a resource cleanup failure. That attempt_total_s is the end of the wait, not of the cleanup, "
                "and the driver starts no condition while the GPUs are not free\n")
        f.write("# restart_worker_s = sum over workers of their time in the restart state (worker seconds); not a part of worker_makespan_s that can be subtracted\n")
        f.write("# common_ticks_per_s (auxiliary) = ticks of all workers in the interval [last worker's sensors_setup of its first completed route, first worker's last route cleanup]; workers that load a route are included; after a restart ticks of the route that died are inside\n")
        f.write("\t".join(["arm", "attempts", "valid", "not_valid", "not_valid_by_status", "cleanup_failed", "skipped", "works_assigned", "works_completed", "not_valid_elapsed_s", "not_valid_attempt_total_s",
                           "all_attempts_total_s", "routes_done_in_valid", "routes_done_in_not_valid", "respawns_in_valid", "restart_worker_s_in_valid", "worker_makespan_s_each", "worker_makespan_s_mean",
                           "attempt_total_s_each", "completion_cost_s_each", "common_ticks_per_s_each", "tick_s_median_each"]) + "\n")
        for a in arms:
            A = [R for R in main if R["arm"] == a]; v = V[a]; nv = [R for R in A if not R["valid"]]; labs = [l for (x, l) in works if x == a]
            bys = collections.Counter(R["status"] or "none" for R in nv); cs = [cost(a, l) for l in labs]
            f.write("\t".join(str(x) for x in [a, len(A), len(v), len(nv), " ".join(f"{k}:{n}" for k, n in sorted(bys.items())), sum(1 for R in A if cf(R) == 1),
                    sum(1 for R in skipped if R["arm"] == a), len(labs), sum(1 for c in cs if c[1] is not None),
                    round(sum(R.get("elapsed_s") or 0 for R in nv), 1), round(sum(R.get("total_s") or 0 for R in nv), 1), round(sum(R.get("total_s") or 0 for R in A), 1),
                    sum(R.get("routes_done") or 0 for R in v), sum(R.get("routes_done") or 0 for R in nv), sum(R["respawns"] for R in v), round(sum(R["restart_worker_s"] for R in v), 1),
                    " ".join(str(R["makespan_s"]) for R in v), round(st.mean(R["makespan_s"] for R in v), 1) if v else "", " ".join(str(R.get("total_s")) + mark(R) for R in v),
                    " ".join(f"{l}:{c[2]}" + ("!" if c[4] else "") + ("?" if c[3] else "") for l, c in zip(labs, cs) if c[1] is not None),
                    " ".join(str((R.get("common") or {}).get("ticks_per_s")) for R in v), " ".join(str(R.get("tick_s_median")) for R in v)]) + "\n")
        f.write("\n# completion cost per assigned work: every attempt of the work in time order (statuses), failed attempts and their time kept. ? = an attempt without attempt_total_s (its time is not in the sum)\n")
        f.write("\t".join(["work_id", "attempts", "statuses", "completed", "worker_makespan_s", "attempt_total_s_of_valid", "not_valid_attempt_total_s", "completion_cost_s", "spent_s", "cleanup_failed", "skipped", "note"]) + "\n")
        for (a, lab), rows_ in works.items():
            A, v, spent, miss, ncf = cost(a, lab); sk = [R for R in rows_ if R["status"] == "SKIPPED"]
            f.write("\t".join(str(x) for x in [f"{a}:{lab}", len(A), " ".join((R["status"] or "none") + mark(R) for R in A), int(v is not None), "" if v is None else v["makespan_s"],
                    "" if v is None else str(v.get("total_s")) + mark(v), round(spent - ((v.get("total_s") or 0) if v else 0), 1), "" if v is None else str(spent) + ("?" if miss else ""),
                    str(spent) + ("?" if miss else ""), ncf, len(sk), "; ".join(["skipped: " + R["reason"] for R in sk] + [f"{R['dir']}: {R['reason']}" for R in A if not R["valid"]])]) + "\n")
        f.write("\n# comparisons (negative = shorter). per_run = runs with the same label (p1, p2) in both arms; paired_mean = mean of the per-pair percentages (not the percentage of the arm means), so a run without a valid partner is in no comparison. "
                "completion_cost includes the failed attempts of both works; ! = a cleanup failure in one of the attempts, ? = an attempt without a time\n")
        f.write("\t".join(["comparison", "meaning", "n_pairs", "worker_makespan_per_run_pct", "worker_makespan_paired_mean_pct", "attempt_total_per_run_pct", "completion_cost_per_run_pct"]) + "\n")
        cmp_ = []
        for pre, lay in (("", "D layout"), ("C", "C layout")):
            cmp_ += [(pre + x, pre + y, f"{what} ({lay})") for x, y, what in (("E0n", "E0", "no model build in the client"), ("E1n", "E0n", "client tensors on the server GPU, no model build"),
                                                                              ("E2", "E0n", "no CUDA in the client"), ("E2", "E0", "both changes"))]
        cmp_ += [("C" + x, x, f"C layout instead of D (server count and GPU sharing differ too), client as {x}") for x in ("E0", "E0n", "E2")]
        cmp_ = [c for c in cmp_ if "CE1n" not in c[:2]]   # the driver never runs E1n in the C layout (same as E0n there)
        cmp_ += [("U" + x, x, f"U layout instead of D (one policy GPU for all workers, renderers 6 / 5 / 5 on three GPUs), client as {x}") for x in ("E0n", "E2")]
        for x, y, what in cmp_:
            if x not in arms or y not in arms: continue
            pm, pt, pc, d = [], [], [], []
            for lab in sorted({R["run"] for R in V[x]} & {R["run"] for R in V[y]}):
                rx = [R for R in V[x] if R["run"] == lab][0]; ry = [R for R in V[y] if R["run"] == lab][0]; cx = cost(x, lab); cy = cost(y, lab)
                pm.append(f"{lab}:{pct(rx['makespan_s'], ry['makespan_s'])}"); pt.append(f"{lab}:{pct(rx.get('total_s'), ry.get('total_s'))}" + ("!" if cf(rx) == 1 or cf(ry) == 1 else ""))
                pc.append(f"{lab}:{pct(cx[2], cy[2])}" + ("!" if cx[4] or cy[4] else "") + ("?" if cx[3] or cy[3] else ""))
                d.append(100 * (rx["makespan_s"] - ry["makespan_s"]) / ry["makespan_s"])
            f.write("\t".join([f"{x} vs {y}", what, str(len(d)), " ".join(pm), f"{st.mean(d):+.1f}" if d else "", " ".join(pt), " ".join(pc)]) + "\n")
    nf = sum(1 for R in main if not R["valid"])
    print(f"{RES}/attempts.tsv: {len(rows) - len(skipped)} condition directories, {len(main)} main attempts, {len(main) - nf} valid, {nf} not valid, {sum(1 for R in main if cf(R) == 1)} with a cleanup failure, {len(skipped)} runs skipped; summary_mk.tsv written")

if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "--done":
        O = a[1].rstrip("/"); b = bad(O, int(a[2]))
        for w, n in done(O, int(a[2])).items(): print(w, n, len(b.get(w, [])), b[w][0] if b.get(w) else "-")
    elif len(a) >= 2 and a[0] == "--run": print(line(run(a[1], "--write-window" in a)))
    elif len(a) == 2 and a[0] == "--results": results(a[1])
    else: sys.exit(__doc__)
