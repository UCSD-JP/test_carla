"""fr_client.py : render-only tick loop for one CARLA server (frame-path analysis, jp 12-16). No policy, no scenario runner.
Same world settings as leaderboard_evaluator_q.py (synchronous, 20 Hz, tile / actor distance 650, hybrid traffic manager), ego
'hero' (vehicle.lincoln.mkz_2020) at the first waypoint of a queue220 route, the SimLingo camera (x -1.5, z 2.0, fov 110), and
the spectator moved to ego + 70 m every tick as scenario_manager.py does. Phases are given by the driver as
name:width:height:think_ms:start_s:dur_s (width 0 = no camera); start is relative to the epoch in --t0-file so that every
CARLA of a launch is in the same phase at the same time. ticks.csv has one line per tick: world.tick() time and the wait for
the camera frame of that tick."""
import argparse, json, os, queue, random, sys, time, traceback, xml.etree.ElementTree as ET
import numpy as np
import carla

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True); ap.add_argument("--route-xml", required=True); ap.add_argument("--route-id", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--t0-file", required=True); ap.add_argument("--phases", required=True)
ap.add_argument("--no-render", action="store_true"); ap.add_argument("--npc", type=int, default=20); ap.add_argument("--seed", type=int, default=1217)
a = ap.parse_args()
TM_PORT = a.port + 2000

def route_start(xml, rid):
    for r in ET.parse(xml).getroot().iter("route"):
        if r.get("id") == rid:
            p = r.find("waypoints").find("position")
            return r.get("town"), carla.Location(float(p.get("x")), float(p.get("y")), float(p.get("z")))
    raise RuntimeError("route %s not in %s" % (rid, xml))

def make_cam(world, ego, w, h):
    bp = world.get_blueprint_library().find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(w)); bp.set_attribute("image_size_y", str(h)); bp.set_attribute("fov", "110")
    for k, v in (("lens_circle_multiplier", "3.0"), ("lens_circle_falloff", "3.0"), ("chromatic_aberration_intensity", "0.5"), ("chromatic_aberration_offset", "0")):
        try: bp.set_attribute(k, v)   # as the leaderboard agent wrapper sets them
        except Exception: pass
    q = queue.Queue()
    cam = world.spawn_actor(bp, carla.Transform(carla.Location(x=-1.5, y=0.0, z=2.0)), attach_to=ego)
    cam.listen(q.put)
    return cam, q

def tick(world, q, st):
    t0 = time.time(); f = world.tick(); t1 = time.time(); img = None
    if q is not None:
        try:
            while True:
                img = q.get(timeout=180.0 if st["got"] else 3.0)
                if img.frame >= f: break
            st["got"] = True
        except queue.Empty:
            if st["got"]: raise RuntimeError("no camera frame for tick %d" % f)
            img = None   # the stream may miss the first ticks after listen()
    return f, (t1 - t0) * 1e3, (time.time() - t1) * 1e3, img

def save(img, path):
    np.save(path, np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)[:, :, :3])

def main():
    os.makedirs(a.out, exist_ok=True)
    town, loc = route_start(a.route_xml, a.route_id)
    phases = [(p[0], int(p[1]), int(p[2]), float(p[3]), float(p[4]), float(p[5])) for p in (x.split(":") for x in a.phases.split(","))]
    t_begin = time.time(); client = None
    for _ in range(90):
        try:
            c = carla.Client("localhost", a.port); c.set_timeout(10.0); c.get_server_version(); client = c; break
        except RuntimeError: time.sleep(5)
    if client is None: raise RuntimeError("server on port %d did not answer" % a.port)
    t_conn = time.time(); client.set_timeout(600.0)
    client.get_world().apply_settings(carla.WorldSettings(synchronous_mode=True, fixed_delta_seconds=0.05, deterministic_ragdolls=True, spectator_as_ego=False))
    tm = client.get_trafficmanager(TM_PORT); tm.set_synchronous_mode(True); tm.set_hybrid_physics_mode(True)
    world = client.load_world(town, reset_settings=False)
    s = world.get_settings(); s.synchronous_mode = True; s.fixed_delta_seconds = 0.05; s.deterministic_ragdolls = True; s.spectator_as_ego = False
    s.tile_stream_distance = 650; s.actor_active_distance = 650; s.no_rendering_mode = a.no_render; world.apply_settings(s)
    tm.set_random_device_seed(a.seed); world.set_weather(carla.WeatherParameters.ClearNoon)
    t_world = time.time()
    wmap = world.get_map(); lib = world.get_blueprint_library()
    tf = wmap.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving).transform; tf.location.z += 0.5
    bp = lib.find("vehicle.lincoln.mkz_2020"); bp.set_attribute("role_name", "hero")
    ego = world.spawn_actor(bp, tf); spec = world.get_spectator()
    spec.set_transform(carla.Transform(tf.location + carla.Location(z=50), carla.Rotation(pitch=-90)))
    for _ in range(40): world.tick()
    # still frame: ego parked, no other vehicle yet (compared between server variants)
    cam, q = make_cam(world, ego, 1024, 512); st = {"got": False}; img = None
    for _ in range(40):
        im = tick(world, q, st)[3]
        if im is not None: img = im
    if img is not None: save(img, os.path.join(a.out, "still.npy"))
    cam.stop(); cam.destroy()
    npcs = []; rng = random.Random(a.seed)
    if a.npc > 0:
        vb = [b for b in lib.filter("vehicle.*") if b.has_attribute("number_of_wheels") and int(b.get_attribute("number_of_wheels")) == 4]
        for sp in sorted(wmap.get_spawn_points(), key=lambda t: t.location.distance(tf.location)):
            d = sp.location.distance(tf.location)
            if d < 8: continue
            if d > 400 or len(npcs) >= a.npc: break
            v = world.try_spawn_actor(rng.choice(vb), sp)
            if v is not None: v.set_autopilot(True, TM_PORT); npcs.append(v)
    ego.set_autopilot(True, TM_PORT)
    for _ in range(10): world.tick()
    with open(os.path.join(a.out, "ready.tmp"), "w") as f:
        json.dump(dict(pid=os.getpid(), town=town, route=a.route_id, npc=len(npcs), still=img is not None, t_connect=t_conn - t_begin, t_load_world=t_world - t_conn, t_ready=time.time() - t_begin), f)
    os.rename(os.path.join(a.out, "ready.tmp"), os.path.join(a.out, "ready"))
    t_wait = time.time()
    while not os.path.exists(a.t0_file):
        if time.time() - t_wait > 2400: raise RuntimeError("no t0 file")
        time.sleep(0.5)
    T0 = float(open(a.t0_file).read())
    log = open(os.path.join(a.out, "ticks.csv"), "w")
    log.write("phase,i,t_end,frame,world_tick_ms,sensor_wait_ms,spectator_ms,think_ms,has_img,ego_x,ego_y,speed\n")
    for name, w, h, think, start, dur in phases:
        cam = q = None
        if w > 0: cam, q = make_cam(world, ego, w, h)
        while time.time() < T0 + start: time.sleep(0.02)
        st = {"got": False}; i = 0; end = T0 + start + dur
        while time.time() < end:
            f, wt, sw, img = tick(world, q, st)
            t2 = time.time(); et = ego.get_transform(); v = ego.get_velocity()
            spec.set_transform(carla.Transform(et.location + carla.Location(z=70), carla.Rotation(pitch=-90)))
            t3 = time.time()
            log.write("%s,%d,%.4f,%d,%.2f,%.2f,%.2f,%.0f,%d,%.1f,%.1f,%.2f\n" % (name, i, t3, f, wt, sw, (t3 - t2) * 1e3, think, img is not None, et.location.x, et.location.y, (v.x * v.x + v.y * v.y) ** 0.5))
            if img is not None and (i % 100 == 60 or (name == "S" and i < 200)): save(img, os.path.join(a.out, "img_%s_%05d.npy" % (name, i)))
            if think > 0: time.sleep(think / 1e3)
            i += 1
        log.flush()
        if cam is not None: cam.stop(); cam.destroy()
    log.close()
    open(os.path.join(a.out, "done"), "w").write("%f\n" % time.time())

try:
    main()
except Exception:
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "err.txt"), "w").write(traceback.format_exc())
    traceback.print_exc(); sys.exit(1)
