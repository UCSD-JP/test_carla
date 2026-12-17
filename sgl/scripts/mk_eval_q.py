#!/usr/bin/env python3
"""mk_eval_q.py SRC DST : write DST = leaderboard_evaluator.py (SRC, not changed) + two opt-in changes (jp 12-12, task #22).
Without the two env variables below DST behaves as SRC (60 s fixed wait, routes in file order).
1. B2D_START_WAIT=poll : in place of the 60 s fixed wait after the CARLA start, poll the new CARLA every 2 s:
   get_server_version (phase start_rpc_ok), get_world (start_world_ok), world.wait_for_tick (start_tick_ok: the server ticks
   by itself, so the game and render loops run). Upper bound B2D_START_CAP (default 240 s) after the spawn. If the CARLA process
   exits or no tick comes before the cap: phase start_poll_cap, the line B2D_START_POLL_FAIL in the CARLA log, the CARLA is
   killed and the evaluator exits with code 3 (the driver restarts the worker as after a CARLA crash). Optional B2D_START_SETTLE s of sleep
   after that. The phase server_fixed_wait_done is still written (wait_s=0, mode=poll), so the existing tools read the log.
2. B2D_ROUTE_QUEUE=<dir> : the routes file is a queue in fixed order shared by all workers. A worker takes the next unclaimed
   route (counter <dir>/next under flock <dir>/lock) after each route, until the queue is empty; <dir>/claims.tsv gets
   "t worker queue_index route how" per claim; phase queue_claim. B2D_QUEUE_FIRST=<index> runs that route first without a
   claim (the driver's retry after a CARLA death). B2D_WORKER names the worker. Each claimed route gets the next local index
   of this process, so results.json holds this worker's routes in its own order (as for a routes file of those routes)."""
import sys

src, dst = sys.argv[1], sys.argv[2]
t = open(src).read()

def rep(old, new):
    global t
    assert t.count(old) == 1, ("not exactly once", old[:80], t.count(old))
    t = t.replace(old, new)

rep("""        time.sleep(60)
        _b2d_phase(phase="server_fixed_wait_done", wait_s=60, dt=time.time() - t_spawn)
""", """        if not _b2d_start_wait(self.server, args.port, t_spawn):
            # b2d: the new CARLA exited or did not tick within B2D_START_CAP: end this evaluator now (no 600 s connect loop);
            # the line in the CARLA log makes the driver treat it as a start failure (restart), as a CARLA crash line would
            try:
                with open(carla_log, "a") as f: f.write("B2D_START_POLL_FAIL\\n")
            except OSError: pass
            self._b2d_kill_server(); sys.exit(3)
""")

rep("""def find_free_port(starting_port):""", '''def _b2d_start_wait(server, port, t_spawn):
    """B2D_START_WAIT=poll: wait for the new CARLA by polling (see mk_eval_q.py); otherwise the 60 s fixed wait."""
    if os.environ.get("B2D_START_WAIT", "fixed") != "poll":
        time.sleep(60)
        _b2d_phase(phase="server_fixed_wait_done", wait_s=60, dt=time.time() - t_spawn)
        return True
    cap = float(os.environ.get("B2D_START_CAP", "240")); settle = float(os.environ.get("B2D_START_SETTLE", "0"))
    t_rpc = t_world = t_tick = None; n = 0; last = ""
    while time.time() - t_spawn < cap:
        if server.poll() is not None:
            last = "carla process exited rc=%s" % server.returncode; break
        n += 1
        try:
            c = carla.Client("localhost", port); c.set_timeout(5.0)
            if t_rpc is None:
                c.get_server_version(); t_rpc = time.time()
                _b2d_phase(phase="start_rpc_ok", dt=t_rpc - t_spawn, polls=n)
            w = c.get_world()
            if t_world is None:
                t_world = time.time(); _b2d_phase(phase="start_world_ok", dt=t_world - t_spawn)
            w.wait_for_tick(10.0); t_tick = time.time()
            _b2d_phase(phase="start_tick_ok", dt=t_tick - t_spawn, polls=n)
            break
        except Exception as e:
            last = repr(e)[:160]; time.sleep(2)
    if t_tick is None:
        _b2d_phase(phase="start_poll_cap", dt=time.time() - t_spawn, polls=n, err=last)
        return False
    if settle > 0:
        time.sleep(settle)
    _b2d_phase(phase="server_fixed_wait_done", wait_s=0, dt=time.time() - t_spawn, mode="poll")
    return True


class _B2DQueue(object):
    """B2D_ROUTE_QUEUE=<dir>: shared route queue in file order (see mk_eval_q.py)."""
    def __init__(self, route_indexer):
        self.dir = os.environ.get("B2D_ROUTE_QUEUE", ""); self.on = bool(self.dir); self.ri = route_indexer
        self.first = os.environ.get("B2D_QUEUE_FIRST", ""); self.worker = os.environ.get("B2D_WORKER", str(os.getpid()))
        self.n = 0

    def next(self):
        import fcntl, copy as _copy
        with open(os.path.join(self.dir, "lock"), "a+") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            if self.first != "":
                i = int(self.first); self.first = ""; how = "retry"
            else:
                p = os.path.join(self.dir, "next")
                i = int((open(p).read().strip() or "0")) if os.path.exists(p) else 0
                if i >= len(self.ri._configs_list):
                    return None
                with open(p + ".tmp", "w") as f:
                    f.write(str(i + 1))
                os.replace(p + ".tmp", p); how = "claim"
            cfg = _copy.copy(self.ri._configs_list[i]); cfg.index = self.n; self.n += 1
            with open(os.path.join(self.dir, "claims.tsv"), "a") as f:
                f.write("%.3f\\t%s\\t%d\\t%s\\t%s\\n" % (time.time(), self.worker, i, cfg.name, how))
        _b2d_phase(phase="queue_claim", qi=i, route=cfg.name, how=how)
        return cfg


def find_free_port(starting_port):''')

rep("""        while route_indexer.peek() and not crashed:

            # Run the scenario
            config = route_indexer.get_next_config()
            crashed = self._load_and_run_scenario(args, config)
            print(crashed, flush=True)
            # Save the progress and write the route statistics
            self.statistics_manager.save_progress(route_indexer.index, route_indexer.total)""",
"""        _q = _B2DQueue(route_indexer)
        while not crashed:

            # Run the scenario (b2d: from the shared queue with B2D_ROUTE_QUEUE)
            config = _q.next() if _q.on else (route_indexer.get_next_config() if route_indexer.peek() else None)
            if config is None:
                break
            crashed = self._load_and_run_scenario(args, config)
            print(crashed, flush=True)
            # Save the progress and write the route statistics
            if _q.on:
                self.statistics_manager.save_progress(_q.n, _q.n)
            else:
                self.statistics_manager.save_progress(route_indexer.index, route_indexer.total)""")

# 3. B2D_NO_RENDER=1 (12-17): CARLA no-rendering mode after every town load. In 0.9.15 this stops the drawing of the spectator
#    viewport only (CarlaEngine.cpp: GameViewport->bDisableWorldRendering); sensors still render. Phase no_render logs the value read back.
rep("""        settings.tile_stream_distance = 650
        settings.actor_active_distance = 650
        self.world.apply_settings(settings)
""", """        settings.tile_stream_distance = 650
        settings.actor_active_distance = 650
        if os.environ.get("B2D_NO_RENDER", "0") == "1": settings.no_rendering_mode = True   # b2d: opt-in, see mk_eval_q.py
        self.world.apply_settings(settings)
        if os.environ.get("B2D_NO_RENDER", "0") == "1":
            try: _b2d_phase(phase="no_render", town=town, readback=bool(self.world.get_settings().no_rendering_mode))
            except Exception as e: print("b2d no_render readback failed:", e, flush=True)
""")

open(dst, "w").write(t)
print("wrote", dst)
