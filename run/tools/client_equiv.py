"""Client equivalence check for agents/simlingo_batch_client_v4.py (jp 12-01 night). No CARLA server, no policy server.
 synth  CKPT REC            CPU-only self-test of this harness: the v4 agent runs on made-up sensor input with made-up
                            replies and writes a recording in the B2D_REC_DIR format (plan.pkl, step_*.pkl). It shows
                            that the harness and the CPU path run; it says nothing about the E0 client.
 replay CKPT REC OUT.json   the v4 agent (device B2D_CLIENT_DEVICE) is fed the recorded sensor input of an E0 run in the
                            recorded order, starting from the recorded plan, and gets the recorded server replies, so
                            filter, route planner and PID state evolve as in the run. Compared per step:
                            (1) the message for the server against the recorded one: field order, type, shape, dtype, values;
                            (2) steer / throttle / brake against the recorded control (the reply handling, waypoint
                                handling and controllers sit between the two).
                            Exit 0 only when every step matches; with device cpu also only when torch.cuda was never
                            initialized and the process holds no NVIDIA device file.
Run like the evaluator: cwd $B/simlingo, the driver's PYTHONPATH. get_metric_info (CARLA queries; its result goes to
metric_info.json, not into the control) returns {} here. Run replay once with device cuda (the replay must reproduce the
recording it came from) and once with device cpu and CUDA_VISIBLE_DEVICES="" (E2)."""
import os, sys, glob, json, pickle
MODE, CKPT, REC = sys.argv[1:4]
if MODE == "synth":
    os.environ.update(B2D_REC_DIR=REC, B2D_CLIENT_DEVICE="cpu"); os.environ.setdefault("B2D_REC_STEPS", "12"); WORK = REC
elif MODE == "replay":
    OUT = sys.argv[4]; os.environ.pop("B2D_REC_DIR", None); WORK = os.path.dirname(os.path.abspath(OUT))
else: sys.exit(__doc__)
os.makedirs(WORK, exist_ok=True); os.environ.setdefault("SAVE_PATH", WORK + "/viz/")
import numpy as np, torch
from agents.navigation.local_planner import RoadOption
import simlingo_batch_client_v4 as V
V.LingoAgent.get_metric_info = lambda self: {}

class _Loc:   # stands in for the carla.Transform of the first route point (_init reads .location.x / .y only)
    def __init__(self, x, y): self.location = self; self.x, self.y = x, y

def devices(x, out):
    if torch.is_tensor(x): out.add(str(x.device))
    elif isinstance(x, dict): [devices(v, out) for v in x.values()]
    elif isinstance(x, (list, tuple)): [devices(v, out) for v in x]
    return out

def layout(p, x, out):   # (path, dtype, shape) of every tensor, in message order
    if torch.is_tensor(x): out.append((p, str(x.dtype).split(".")[-1], list(x.shape)))
    elif isinstance(x, tuple) and hasattr(x, "_fields"): [layout(p + "." + f, getattr(x, f), out) for f in x._fields]
    elif isinstance(x, dict): [layout(f"{p}[{k!r}]", v, out) for k, v in x.items()]
    elif isinstance(x, (list, tuple)): [layout(f"{p}[{i}]", v, out) for i, v in enumerate(x)]
    return out

def cmp_(p, x, y, out):
    if type(x) is not type(y): out.append((p, "type", type(x).__name__, type(y).__name__)); return
    if torch.is_tensor(x):
        if x.dtype != y.dtype or x.shape != y.shape: out.append((p, "dtype/shape", f"{x.dtype}{list(x.shape)}", f"{y.dtype}{list(y.shape)}")); return
        if x.dtype == torch.bfloat16: x, y = x.float(), y.float()   # exact
        if not torch.equal(x, y): out.append((p, "values", float((x.double() - y.double()).abs().max()), int((x != y).sum())))
    elif isinstance(x, np.ndarray):
        if x.dtype != y.dtype or x.shape != y.shape: out.append((p, "dtype/shape", f"{x.dtype}{list(x.shape)}", f"{y.dtype}{list(y.shape)}"))
        elif not np.array_equal(x, y): out.append((p, "values", float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()), int((x != y).sum())))
    elif isinstance(x, tuple) and hasattr(x, "_fields"):
        if x._fields != y._fields: out.append((p, "fields", list(x._fields), list(y._fields))); return
        for f in x._fields: cmp_(p + "." + f, getattr(x, f), getattr(y, f), out)
    elif isinstance(x, dict):
        if list(x) != list(y): out.append((p, "keys", list(x), list(y))); return
        for k in x: cmp_(f"{p}[{k!r}]", x[k], y[k], out)
    elif isinstance(x, (list, tuple)):
        if len(x) != len(y): out.append((p, "len", len(x), len(y))); return
        for i, (u, v) in enumerate(zip(x, y)): cmp_(f"{p}[{i}]", u, v, out)
    elif x != y: out.append((p, "value", repr(x)[:80], repr(y)[:80]))

class Synth:   # made-up replies; fills the recording like _Remote
    def __init__(self, a): self.a = a; self.n = 0
    def __call__(self, mi):
        a = self.a; self.n += 1; x = V.tocpu(mi); a._rid = f"synth-{self.n}"
        k = torch.arange(1, 11, dtype=torch.float32); r = torch.arange(1, 21, dtype=torch.float32)
        wps = torch.stack([k * (0.3 + 0.02 * self.n), torch.zeros(10)], -1)[None]; rt = torch.stack([r, 0.01 * self.n * r], -1)[None]
        info = dict(toks=[1, 2, 3], in_len=0, gen_ms=0.0, batch_max=1, drv_batch=1, rid=a._rid)
        if a._rec is not None: a._rec.update(sent=x, reply=(wps, rt, None, info))
        return wps.to(a.device), rt.to(a.device), None

class Replay:
    def __init__(self, a): self.a = a
    def __call__(self, mi):
        a = self.a; r = STEPS[a.step]; devices(mi, DEVS); x = V.tocpu(mi); d = []; cmp_("x", x, r["sent"], d); DIFF[a.step] = d
        if not LAYOUT: layout("x", x, LAYOUT)
        wps, rt, lang, info = r["reply"]; dev = a.device
        return (None if wps is None else wps.to(dev)), (None if rt is None else rt.to(dev)), lang

class EquivAgent(V.BatchClientAgent):
    def _remote(self, route_index): return (Synth if MODE == "synth" else Replay)(self)

def agent(plan):
    a = EquivAgent.__new__(EquivAgent)   # as sgl_common.load_model: setup() needs neither CARLA nor __init__
    a._global_plan = [(g, RoadOption(v)) for g, v in plan["plan"]]; a._global_plan_world_coord = [(_Loc(*plan["world0"]), None)]
    a.setup(CKPT + "+equiv"); return a

if MODE == "synth":
    a = agent(dict(world0=(0.0, 0.0), plan=[(dict(lat=0.0, lon=k * 2e-4, z=0.0), 4) for k in range(30)]))
    rng = np.random.RandomState(0); img = rng.randint(0, 255, (512 // 8, 1024 // 8, 4)).astype(np.uint8).repeat(8, 0).repeat(8, 1)
    n = int(os.environ["B2D_REC_STEPS"])
    for i in range(n):
        inp = {"rgb_0": (i, np.roll(img, 5 * i, 1)), "imu": (i, np.array([0.0, 0.0, 9.8, 0.0, 0.0, 0.0, 0.002 * i])),
               "gps": (i, np.array([0.0, 2e-6 * i, 0.0])), "speed": (i, {"speed": 0.3 * (i % 9)})}
        a.run_step(inp, i * 0.05)
    if V.SEG: V.SEG.f.flush()
    print(f"[client_equiv] synth: {len(glob.glob(REC + '/step_*.pkl'))} steps recorded in {REC}; cuda_initialized={int(torch.cuda.is_initialized())} nvidia_fds={V.nvfd()}", flush=True)
    sys.exit(0)

plan = pickle.load(open(REC + "/plan.pkl", "rb")); STEPS = {}
for f in sorted(glob.glob(REC + "/step_*.pkl")):
    r = pickle.load(open(f, "rb")); STEPS[r["step"]] = r
if sorted(STEPS) != list(range(len(STEPS))): sys.exit(f"recording has gaps: steps {sorted(STEPS)[:5]}.. n={len(STEPS)}")
DIFF, DEVS, LAYOUT, ctl = {}, set(), [], []
a = agent(plan)
for i in range(len(STEPS)):
    r = STEPS[i]; c = a.run_step(r["input_data"], r["timestamp"]); got = (float(c.steer), float(c.throttle), float(c.brake))
    ctl.append(dict(step=i, rec=list(r["control"]), got=list(got), absdiff=max(abs(u - v) for u, v in zip(got, r["control"])), called=i in DIFF))
if V.SEG: V.SEG.f.flush()
calls = [i for i in STEPS if "sent" in STEPS[i]]; bad_sent = {i: d for i, d in DIFF.items() if d}; bad_ctl = [x for x in ctl if x["absdiff"] != 0.0]
miss = sorted(set(calls) ^ set(DIFF))
res = dict(device=V.DEV, nomodel=int(V.NOMODEL), cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"), cuda_available=bool(torch.cuda.is_available()) if V.DEV == "cuda" else None,
           cuda_initialized_end=bool(torch.cuda.is_initialized()), nvidia_fds_end=V.nvfd(), input_tensor_devices=sorted(DEVS),
           steps=len(STEPS), steps_with_call_recorded=len(calls), steps_with_call_replayed=len(DIFF), call_step_mismatch=miss,
           sent_equal=len(DIFF) - len(bad_sent), sent_differs=len(bad_sent), control_equal=len(ctl) - len(bad_ctl), control_differs=len(bad_ctl),
           control_max_absdiff=max(x["absdiff"] for x in ctl), control_nonzero_steps=sum(any(v != 0 for v in x["rec"][:2]) for x in ctl),
           message_layout=LAYOUT, first_sent_diffs={str(i): d[:6] for i, d in list(bad_sent.items())[:5]}, first_control_diffs=bad_ctl[:5])
ok = not bad_sent and not bad_ctl and not miss and len(DIFF) > 0
if V.DEV == "cpu": ok = ok and not res["cuda_initialized_end"] and res["nvidia_fds_end"] == 0 and res["input_tensor_devices"] == ["cpu"]
res["pass"] = bool(ok); json.dump(res, open(OUT, "w"), indent=1)
print("[client_equiv] replay", json.dumps({k: v for k, v in res.items() if k not in ("message_layout", "first_sent_diffs", "first_control_diffs")}), flush=True)
sys.exit(0 if ok else 1)
