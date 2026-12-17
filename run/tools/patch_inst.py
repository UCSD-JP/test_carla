"""Patch the COPY of SimLingo's Bench2Drive evaluator (run/inst) with timers and own-PID cleanup.
Originals are untouched. Every replacement must match exactly once."""
import sys, pathlib
root = pathlib.Path(sys.argv[1])
def sub(path, old, new, count=1):
    p = root / path; s = p.read_text()
    n = s.count(old)
    assert n == count, f"{path}: expected {count} match, got {n}: {old[:60]!r}"
    p.write_text(s.replace(old, new)); print("patched", path)

LB = "leaderboard/leaderboard/"
# ---- evaluator: phase log, CARLA log/cmd override, own-PID crash cleanup
sub(LB + "leaderboard_evaluator.py", "import socket\n", '''import socket
import json as _b2d_json

def _b2d_phase(**kw):
    """Append one phase record (JSON line) to $B2D_PHASE_LOG."""
    path = os.environ.get("B2D_PHASE_LOG")
    if not path:
        return
    kw.setdefault("t", time.time())
    with open(path, "a") as f:
        f.write(_b2d_json.dumps(kw) + "\\n")
''')
sub(LB + "leaderboard_evaluator.py",
'''        cmd1 = f"{os.path.join(self.carla_path, 'CarlaUE4.sh')} -RenderOffScreen -nosound -carla-rpc-port={args.port} -graphicsadapter={args.gpu_rank}"
        self.server = subprocess.Popen(cmd1, shell=True, preexec_fn=os.setsid)
        print(cmd1, self.server.returncode, flush=True)
        atexit.register(os.killpg, self.server.pid, signal.SIGKILL)
        time.sleep(60)
''',
'''        carla_log = os.environ.get("B2D_CARLA_LOG", "/dev/null")
        tmpl = os.environ.get("B2D_CARLA_CMD", "")
        self._b2d_docker_name = None
        if tmpl:
            # e.g. docker fallback; template fields: {port} {gpu} {name}
            self._b2d_docker_name = f"b2d_carla_{args.port}"
            cmd1 = tmpl.format(port=args.port, gpu=args.gpu_rank, name=self._b2d_docker_name)
        else:
            cmd1 = f"env -u CUDA_VISIBLE_DEVICES {os.path.join(self.carla_path, 'CarlaUE4.sh')} -RenderOffScreen -nosound -carla-rpc-port={args.port} -graphicsadapter={args.gpu_rank}"
        cmd1 = f"exec {cmd1} >> {carla_log} 2>&1"
        t_spawn = time.time()
        self.server = subprocess.Popen(cmd1, shell=True, preexec_fn=os.setsid)
        print(cmd1, self.server.returncode, flush=True)
        atexit.register(self._b2d_kill_server)
        _b2d_phase(phase="server_spawn", port=args.port, gpu=args.gpu_rank, server_pid=self.server.pid, cmd=cmd1)
        time.sleep(60)
        _b2d_phase(phase="server_fixed_wait_done", wait_s=60, dt=time.time() - t_spawn)
        t_conn = time.time()
''')
sub(LB + "leaderboard_evaluator.py",
'''                print(f"load_world success , attempts={attempts}", flush=True)
                break''',
'''                print(f"load_world success , attempts={attempts}", flush=True)
                _b2d_phase(phase="connect_ok", attempts=attempts, dt=time.time() - t_conn, client_timeout=client_timeout)
                break''')
sub(LB + "leaderboard_evaluator.py",
'''        return client, client_timeout, traffic_manager

    def _reset_world_settings(self):''',
'''        _b2d_phase(phase="tm_ready", attempts=attempts, dt=time.time() - t_conn)
        return client, client_timeout, traffic_manager

    def _b2d_kill_server(self):
        """Kill only this evaluator's own CARLA server (process group / container)."""
        try:
            os.killpg(self.server.pid, signal.SIGKILL)
        except Exception:
            pass
        if getattr(self, "_b2d_docker_name", None):
            subprocess.call(["docker", "rm", "-f", self._b2d_docker_name],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _reset_world_settings(self):''')
# per-route phases
sub(LB + "leaderboard_evaluator.py",
'''        print("\\033[1m> Loading the world\\033[0m", flush=True)
''',
'''        print("\\033[1m> Loading the world\\033[0m", flush=True)
        _b2d_phase(phase="route_start", route=config.name, town=town_name, scenario=scenario_name)
        _t0 = time.time()
''')
sub(LB + "leaderboard_evaluator.py",
'''            self._load_and_wait_for_world(args, config.town)
            self.route_scenario = RouteScenario(world=self.world, config=config, debug_mode=args.debug)''',
'''            self._load_and_wait_for_world(args, config.town)
            _b2d_phase(phase="town_loaded", route=config.name, dt=time.time() - _t0); _t0 = time.time()
            self.route_scenario = RouteScenario(world=self.world, config=config, debug_mode=args.debug)
            _b2d_phase(phase="route_scenario_built", route=config.name, dt=time.time() - _t0); _t0 = time.time()''')
sub(LB + "leaderboard_evaluator.py",
'''            self._agent_watchdog.stop()
            self._agent_watchdog = None

        except SensorConfigurationInvalid as e:''',
'''            self._agent_watchdog.stop()
            self._agent_watchdog = None
            _b2d_phase(phase="agent_setup", route=config.name, dt=time.time() - _t0); _t0 = time.time()

        except SensorConfigurationInvalid as e:''')
sub(LB + "leaderboard_evaluator.py",
'''            self.manager.load_scenario(self.route_scenario, self.agent_instance, config.index, config.repetition_index)
            self.manager.tick_count = 0
            self.manager.run_scenario()
''',
'''            self.manager.load_scenario(self.route_scenario, self.agent_instance, config.index, config.repetition_index)
            _b2d_phase(phase="sensors_setup", route=config.name, dt=time.time() - _t0); _t0 = time.time()
            self.manager.tick_count = 0
            self.manager.b2d_route = config.name
            self.manager.run_scenario()
''')
sub(LB + "leaderboard_evaluator.py",
'''        # Stop the scenario
        try:
            print("\\033[1m> Stopping the route\\033[0m", flush=True)''',
'''        _b2d_phase(phase="drive_end", route=config.name, dt=time.time() - _t0, ticks=self.manager.tick_count,
                   entry_status=entry_status, crash_message=crash_message); _t0 = time.time()
        # Stop the scenario
        try:
            print("\\033[1m> Stopping the route\\033[0m", flush=True)''')
sub(LB + "leaderboard_evaluator.py",
'''        # If the simulation crashed, stop the leaderboard, for the rest, move to the next route
        return crash_message == "Simulation crashed"''',
'''        _b2d_phase(phase="route_cleanup", route=config.name, dt=time.time() - _t0, crash_message=crash_message)
        # If the simulation crashed, stop the leaderboard, for the rest, move to the next route
        return crash_message == "Simulation crashed"''')
sub(LB + "leaderboard_evaluator.py",
'''            cmd2 = "ps -ef | grep '-graphicsadapter="+ str(args.gpu_rank) + "' | grep -v grep | awk '{print $2}' | xargs -r kill -9"
            server = subprocess.Popen(cmd2, shell=True, preexec_fn=os.setsid)
            atexit.register(os.killpg, server.pid, signal.SIGKILL)
''',
'''            # b2d: kill only this evaluator's own server (original grep'ed every server on the GPU)
            _b2d_phase(phase="crash_kill_own_server", server_pid=self.server.pid)
            self._b2d_kill_server()
''')
# ---- scenario manager: per-tick timers
SM = LB + "scenarios/scenario_manager.py"
sub(SM, "import threading\n", '''import threading
import os as _b2d_os
_B2D_TICK_CSV = _b2d_os.environ.get("B2D_TICK_CSV")
_B2D_MAX_TICKS = int(_b2d_os.environ.get("B2D_MAX_TICKS", "0"))
''')
sub(SM, '''    def _tick_scenario(self):
        """
        Run next tick of scenario and the agent and tick the world.
        """
        if self._running and self.get_running_status():
            CarlaDataProvider.get_world().tick(self._timeout)
''', '''    def _b2d_write(self, row):
        if not _B2D_TICK_CSV:
            return
        if getattr(self, "_b2d_f", None) is None:
            new = not _b2d_os.path.exists(_B2D_TICK_CSV)
            self._b2d_f = open(_B2D_TICK_CSV, "a", buffering=1)
            if new:
                self._b2d_f.write("route,tick,t_end,world_tick,carla_tick,sensor_wait,run_step,agent_total,apply_control,tree_tick,spectator,total\\n")
        self._b2d_f.write(",".join(str(x) for x in row) + "\\n")

    def _tick_scenario(self):
        """
        Run next tick of scenario and the agent and tick the world.
        """
        _ta = time.perf_counter()
        _w = _c = _s = _r = _ag = _ap = _tr = _sp = 0.0
        if self._running and self.get_running_status():
            CarlaDataProvider.get_world().tick(self._timeout)
        _w = time.perf_counter() - _ta
''')
sub(SM, '''            self._watchdog.update()
            # Update game time and actor information
            GameTime.on_carla_tick(timestamp)
            CarlaDataProvider.on_carla_tick()
            self.tick_count += 1''', '''            self._watchdog.update()
            # Update game time and actor information
            _t = time.perf_counter()
            GameTime.on_carla_tick(timestamp)
            CarlaDataProvider.on_carla_tick()
            _c = time.perf_counter() - _t
            self.tick_count += 1''')
sub(SM, '''                ego_action = self._agent_wrapper()
                self._agent_watchdog.pause()''', '''                _t = time.perf_counter()
                ego_action = self._agent_wrapper()
                _ag = time.perf_counter() - _t
                _inner = getattr(self._agent_wrapper, "_agent", None)
                _s = getattr(_inner, "_b2d_t_sensor", 0.0); _r = getattr(_inner, "_b2d_t_run", 0.0)
                self._agent_watchdog.pause()''')
sub(SM, '''            self._watchdog.resume()
            self.ego_vehicles[0].apply_control(ego_action)

            # Tick scenario. Add the ego control to the blackboard in case some behaviors want to change it
            py_trees.blackboard.Blackboard().set("AV_control", ego_action, overwrite=True)
            self.scenario_tree.tick_once()
''', '''            self._watchdog.resume()
            _t = time.perf_counter()
            self.ego_vehicles[0].apply_control(ego_action)
            _ap = time.perf_counter() - _t

            # Tick scenario. Add the ego control to the blackboard in case some behaviors want to change it
            py_trees.blackboard.Blackboard().set("AV_control", ego_action, overwrite=True)
            _t = time.perf_counter()
            self.scenario_tree.tick_once()
            _tr = time.perf_counter() - _t
''')
sub(SM, '''            ego_trans = self.ego_vehicles[0].get_transform()
            self._spectator.set_transform(carla.Transform(ego_trans.location + carla.Location(z=70),
                                                          carla.Rotation(pitch=-90)))
''', '''            _t = time.perf_counter()
            ego_trans = self.ego_vehicles[0].get_transform()
            self._spectator.set_transform(carla.Transform(ego_trans.location + carla.Location(z=70),
                                                          carla.Rotation(pitch=-90)))
            _sp = time.perf_counter() - _t
            self._b2d_write([getattr(self, "b2d_route", ""), self.tick_count, round(time.time(), 3),
                             *(round(x * 1000, 3) for x in (_w, _c, _s, _r, _ag, _ap, _tr, _sp,
                                                            time.perf_counter() - _ta))])
            if _B2D_MAX_TICKS and self.tick_count >= _B2D_MAX_TICKS:
                print(f"[b2d] B2D_MAX_TICKS={_B2D_MAX_TICKS} reached; ending route (profiling cap)", flush=True)
                self._running = False
''')
# ---- autonomous agent: split sensor wait vs run_step (ms stored in seconds)
sub(LB + "autoagents/autonomous_agent.py", '''        input_data = self.sensor_interface.get_data(GameTime.get_frame())
''', '''        _b2d_t = time.perf_counter()
        input_data = self.sensor_interface.get_data(GameTime.get_frame())
        self._b2d_t_sensor = time.perf_counter() - _b2d_t
''')
sub(LB + "autoagents/autonomous_agent.py", '''        control = self.run_step(input_data, timestamp)
''', '''        _b2d_t = time.perf_counter()
        control = self.run_step(input_data, timestamp)
        self._b2d_t_run = time.perf_counter() - _b2d_t
''')
