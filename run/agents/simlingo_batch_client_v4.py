"""Evaluator-side agent, v4 (jp 12-01 night, for the next window). v3 and the official agent stay unchanged; with the
defaults below and no B2D_SEG_CSV the call path is v3's plus the request id. Needs simlingo_sgl_front_v2.py.
 B2D_CLIENT_DEVICE=cuda|cpu   device of the client tensors (official agent: self.device = cuda). cpu: every
                              .to(self.device) keeps the tensor on the host and the bfloat16 cast of the image runs on the
                              CPU; with CUDA_VISIBLE_DEVICES="" on the evaluator the process cannot create a CUDA context.
 B2D_CLIENT_NOMODEL=0|1       1: setup() does not build the SimLingo model in this process (v3 builds it on the client GPU
                              at every route load and deletes it). Default 1 with cpu, 0 with cuda (= v3 behaviour).
 request id                   rid = "<pid>-<load>-<n>" travels in the message and comes back in the reply (mismatch raises);
                              gen.csv gets rid and load (route load count of this process).
 B2D_SEG_CSV=<file>           per step, exclusive wall time and main-thread CPU time (time.thread_time) per segment, one
                              row per (step, segment) plus one "_step" row with the run_step wall clock and the process
                              CPU time (other threads included: auxiliary only). No GPU synchronization is added: a GPU
                              cast or copy that returns early is charged to the next call that waits for it.
                              Segments: img_crc (ours), init, jpg, resize_tile, to_tensor_norm, ukf, route_planner,
                              prompt_build (conversation.py import per step + template), tokenize, pre_other |
                              rpc_other, serialize, send, wait_reply, deserialize | gen_log (ours), control_pid,
                              stuck_cmp (speed comparison on the client device + control object), metric_info (CARLA
                              queries), metric_json (full rewrite of metric_info.json), post_other. Tensor calls
                              (.to / .cpu / .bfloat16 / .float) on the main thread outside the opaque segments:
                              h2d, d2h, cast_gpu, cast_cpu, copy_same, noop, each with @pre / @rpc / @post
                              (h2d includes the dtype change when one call does both).
 B2D_REC_DIR=<dir>            first route load only: per step the raw sensor input (deep copy taken before the official
                              run_step sees it), the message sent, the reply and the control (B2D_REC_STEPS, default 40),
                              for client_equiv.py.
 CUDA state in the log        "v4 load=" after setup, "v4 step=" at steps 0, 1, 50 and every 500th, "v4 destroy" at the route
                              end: cuda_initialized (torch) and nvidia_fds (open /dev/nvidia* files of this process).
 B2D_WIRE=v3                  plain v3 message (no request id) for a server without rid support."""
import os, time, csv, zlib, copy, pickle, threading, torch
import numpy as np
from multiprocessing.connection import Client
import team_code.agent_simlingo as A
from team_code.agent_simlingo import LingoAgent
from model_mode import set_threads

DEV = os.environ.get("B2D_CLIENT_DEVICE", "cuda")
NOMODEL = os.environ.get("B2D_CLIENT_NOMODEL", "1" if DEV == "cpu" else "0") == "1"
WIRE_V3 = os.environ.get("B2D_WIRE") == "v3"
# 12-15 commentary off. 0: on (default). 1: as the official agent, use_cot=False (prompt "Predict the waypoints."); the model
# still generates the trained answer "Waypoints:" + EOS (4 tokens). fixed: same prompt, the SGLang engine appends that answer
# without generating (lang="fixed"). skip: same prompt, nothing between prompt and driving queries (lang=False; not an
# official or trained input: timing diagnosis only).
NOLANG = os.environ.get("B2D_NO_LANG", "0")
if NOLANG not in ("0", "1", "fixed", "skip"): raise SystemExit(f"B2D_NO_LANG={NOLANG}: 0, 1, fixed or skip")
LANG_MSG = {"fixed": "fixed", "skip": False}.get(NOLANG)   # None: no lang key, the server generates
if LANG_MSG is not None and WIRE_V3: raise RuntimeError(f"[batch_client] B2D_NO_LANG={NOLANG} needs the rid message (not B2D_WIRE=v3)")
REC_DIR = os.environ.get("B2D_REC_DIR"); REC_STEPS = int(os.environ.get("B2D_REC_STEPS", "40"))
if DEV not in ("cuda", "cpu"): raise SystemExit(f"B2D_CLIENT_DEVICE={DEV}: cuda or cpu")
if DEV == "cpu" and not NOMODEL: raise SystemExit("B2D_CLIENT_DEVICE=cpu needs B2D_CLIENT_NOMODEL=1 (setup() builds the model on cuda)")
_LOAD = [0]   # route loads of this process (the evaluator makes a new agent object per load)

def get_entry_point():
    return "BatchClientAgent"

def nvfd():   # open handles of this process on NVIDIA device files; a CUDA context cannot exist without them
    n = 0
    for f in os.listdir("/proc/self/fd"):
        try: n += os.readlink("/proc/self/fd/" + f).startswith("/dev/nvidia")
        except OSError: pass
    return n

def tocpu(x):
    if torch.is_tensor(x): return x.cpu()
    if isinstance(x, tuple) and hasattr(x, "_fields"): return type(x)(*[tocpu(v) for v in x])
    if isinstance(x, (list, tuple)): return type(x)(tocpu(v) for v in x)
    if isinstance(x, dict): return {k: tocpu(v) for k, v in x.items()}
    return x

class _Seg:
    """exclusive time per segment on one thread: the label on top of the stack gets the time until the next switch"""
    COLS = ["pid", "load", "step", "rid", "seg", "wall_ms", "tcpu_ms", "n", "t0_real", "t1_real", "pcpu_ms"]
    def __init__(self, path):
        self.f = open(path, "a", newline=""); self.w = csv.writer(self.f)
        if self.f.tell() == 0: self.w.writerow(self.COLS)
        self.tid = threading.get_ident(); self.on = False; self.opq = 0; self.phase = "pre"; self.rows = 0
    def _charge(self):
        w, c = time.perf_counter(), time.thread_time(); a = self.acc.get(self.cur)
        if a is None: a = self.acc[self.cur] = [0.0, 0.0, 0]
        a[0] += w - self.tw; a[1] += c - self.tc; self.tw, self.tc = w, c
        return a
    def here(self): return self.on and threading.get_ident() == self.tid
    def begin(self):
        self.acc = {}; self.stack = []; self.cur = "pre_other"; self.phase = "pre"; self.opq = 0
        self.tid = threading.get_ident()   # the thread that runs run_step: its time and its tensor calls are the ones recorded
        self.t0r = time.time(); self.p0 = time.process_time(); self.tw0 = self.tw = time.perf_counter(); self.tc0 = self.tc = time.thread_time()
        self.on = True
    def base(self, label):   # label for the time between timed calls; only outside timed calls
        self._charge(); self.cur = label
    def push(self, label, opaque=True):
        self._charge(); self.stack.append((self.cur, opaque)); self.cur = label; self.opq += opaque
        a = self.acc.get(label)
        if a is None: a = self.acc[label] = [0.0, 0.0, 0]
        a[2] += 1
    def pop(self):
        self._charge(); self.cur, o = self.stack.pop(); self.opq -= o
    def tensor(self, kind):   # time since the last switch belongs to one tensor call
        w, c = time.perf_counter(), time.thread_time(); lab = kind + "@" + self.phase; a = self.acc.get(lab)
        if a is None: a = self.acc[lab] = [0.0, 0.0, 0]
        a[0] += w - self.tw; a[1] += c - self.tc; a[2] += 1; self.tw, self.tc = w, c
    def end(self, load, step, rid):
        if not self.on: return
        self._charge(); self.on = False; t1r = time.time(); pid = os.getpid()
        for k, (w, c, n) in self.acc.items():
            self.w.writerow([pid, load, step, rid, k, round(w * 1e3, 3), round(c * 1e3, 3), n, "", "", ""])
        self.w.writerow([pid, load, step, rid, "_step", round((self.tw - self.tw0) * 1e3, 3), round((self.tc - self.tc0) * 1e3, 3), 1,
                         round(self.t0r, 4), round(t1r, 4), round((time.process_time() - self.p0) * 1e3, 3)])
        self.rows += 1
        if self.rows % 20 == 0: self.f.flush()

SEG = _Seg(os.environ["B2D_SEG_CSV"]) if os.environ.get("B2D_SEG_CSV") else None

def _timed(fn, label, opaque=True, after=None):
    def g(*a, **k):
        s = SEG
        if not s.here(): return fn(*a, **k)
        s.push(label, opaque)
        try: return fn(*a, **k)
        finally:
            s.pop()
            if after and not s.stack: s.base(after)
    return g

class _Proxy:
    """forwards everything to the wrapped object except the names given in over"""
    def __init__(self, obj, **over):
        self.__dict__["_o"] = obj; self.__dict__.update(over)
    def __getattr__(self, k): return getattr(self._o, k)
    def __setattr__(self, k, v): setattr(self._o, k, v)

class _Tok(_Proxy):
    def __call__(self, *a, **k):
        s = SEG
        if not s.here(): return self._o(*a, **k)
        s.push("tokenize")
        try: return self._o(*a, **k)
        finally:
            s.pop()
            if not s.stack: s.base("pre_other")

def _install():
    """hooks in the namespace of the official agent module and on four torch.Tensor methods; once per process"""
    def tw(name):
        orig = getattr(torch.Tensor, name)
        def g(self, *a, **k):
            s = SEG
            if not s.here() or s.opq: return orig(self, *a, **k)
            sd, st = self.device.type, self.dtype; s._charge()
            r = orig(self, *a, **k)
            if r is self: kind = "noop"
            elif r.device.type != sd: kind = "h2d" if r.device.type == "cuda" else "d2h"
            elif r.dtype != st: kind = "cast_gpu" if sd == "cuda" else "cast_cpu"
            else: kind = "copy_same"
            s.tensor(kind); return r
        setattr(torch.Tensor, name, g)
    for n in ("to", "cpu", "bfloat16", "float"): tw(n)
    A.cv2 = _Proxy(A.cv2, imencode=_timed(A.cv2.imencode, "jpg"), imdecode=_timed(A.cv2.imdecode, "jpg"))
    A.dynamic_preprocess = _timed(A.dynamic_preprocess, "resize_tile")
    bt = A.build_transform
    A.build_transform = lambda *a, **k: _timed(bt(*a, **k), "to_tensor_norm")
    def sffl(*a, **k):   # first call of the per-step conversation.py import: the time up to the tokenizer is prompt_build
        s = SEG
        if s.here() and not s.stack: s.base("prompt_build")
        return A.importlib._o.util.spec_from_file_location(*a, **k)
    A.importlib = _Proxy(A.importlib, util=_Proxy(A.importlib.util, spec_from_file_location=sffl))
if SEG: _install()

class _NoModel:
    """stands in for the SimLingo model during setup(): nothing is built, loaded or moved to a GPU"""
    def to(self, *a, **k): return self
    def load_state_dict(self, *a, **k): return None

class _Remote:
    def __init__(self, agent, route_index):
        self.agent = agent; self.ri = route_index; self.n = 0
        self.c = Client(os.environ["B2D_BATCH_SOCK"], family="AF_UNIX", authkey=b"b2d-batch")
        self.f = open(os.environ["B2D_GEN_CSV"], "a", newline=""); self.w = csv.writer(self.f)
        if self.f.tell() == 0:
            self.w.writerow(["route_index", "step", "gen_tokens", "tok_crc", "in_len", "img_crc", "gen_ms", "rtt_ms", "batch_max", "drv_batch",
                             "t0_mono", "t1_mono", "t0_real", "t1_real", "rid", "load"])
    def __call__(self, model_input):
        # plain pickle bytes: Connection.send would hand CPU tensors over as shared-memory fds (needs a second handshake)
        a = self.agent; s = SEG; self.n += 1; rid = f"{os.getpid()}-{_LOAD[0]}-{self.n}"; a._rid = rid
        t0m, t0r = time.monotonic(), time.time(); t = time.perf_counter()
        if s: s.phase = "rpc"; s.base("rpc_other")
        x = tocpu(model_input)
        if s: s.push("serialize")
        b = pickle.dumps(x if WIRE_V3 else ({"rid": rid, "x": x} if LANG_MSG is None else {"rid": rid, "x": x, "lang": LANG_MSG}))
        if s: s.pop(); s.push("send")
        self.c.send_bytes(b)
        if s: s.pop(); s.push("wait_reply")
        rb = self.c.recv_bytes()
        if s: s.pop(); s.push("deserialize")
        wps, rt, lang, info = pickle.loads(rb)
        if s: s.pop()
        rtt = (time.perf_counter() - t) * 1000; dev = a.device; t1m, t1r = time.monotonic(), time.time()
        if not WIRE_V3 and info.get("rid") != rid: raise RuntimeError(f"[batch_client] reply rid {info.get('rid')} for request {rid}")
        if s: s.phase = "post"; s.push("gen_log")
        toks = info["toks"]
        self.w.writerow([self.ri, a.step, len(toks), zlib.crc32(np.asarray(toks, dtype=np.int64).tobytes()), info["in_len"],
                         a._img_crc, round(info["gen_ms"], 2), round(rtt, 2), info["batch_max"], info["drv_batch"],
                         round(t0m, 4), round(t1m, 4), round(t0r, 4), round(t1r, 4), rid, _LOAD[0]]); self.f.flush()
        if a._rec is not None: a._rec.update(sent=x, reply=(wps, rt, lang, info))
        if s: s.pop(); s.base("post_other")
        return (None if wps is None else wps.to(dev)), (None if rt is None else rt.to(dev)), lang

class BatchClientAgent(LingoAgent):
    def setup(self, path_to_conf_file, route_index=None):
        set_threads("batch_client"); _LOAD[0] += 1
        if NOMODEL:
            import hydra
            oi, ol = hydra.utils.instantiate, torch.load; ck = path_to_conf_file.split("+")[0]
            hydra.utils.instantiate = lambda *a, **k: _NoModel()
            torch.load = lambda f, *a, **k: {} if f == ck else ol(f, *a, **k)
            try: super().setup(path_to_conf_file, route_index)
            finally: hydra.utils.instantiate, torch.load = oi, ol
        else:
            super().setup(path_to_conf_file, route_index)
        self.device = torch.device(DEV)
        if NOLANG != "0": self.config.use_cot = False
        print(f"[batch_client] v4 load={_LOAD[0]} device={DEV} nomodel={int(NOMODEL)} seg={int(SEG is not None)} cuda_initialized={int(torch.cuda.is_initialized())} nvidia_fds={nvfd()} "
              f"use_cot={int(self.config.use_cot)} no_lang={NOLANG} torch threads intra={torch.get_num_threads()} interop={torch.get_num_interop_threads()} cuda_visible={os.environ.get('CUDA_VISIBLE_DEVICES')!r} sock={os.environ.get('B2D_BATCH_SOCK')}", flush=True)
        del self.model
        if not NOMODEL: torch.cuda.empty_cache()
        self._img_crc = 0; self._rid = ""; self._rec = None; self.model = self._remote(route_index)
        if SEG:
            self.tokenizer = _Tok(self.tokenizer)
            self.ukf.predict = _timed(self.ukf.predict, "ukf"); self.ukf.update = _timed(self.ukf.update, "ukf")

    def _remote(self, route_index):   # client_equiv.py replaces this with the recorded replies
        return _Remote(self, route_index)

    def _init(self):
        s = SEG
        if s and s.here(): s.push("init")
        try: super()._init()
        finally:
            if s and s.here(): s.pop()
        if s: self._route_planner.run_step = _timed(self._route_planner.run_step, "route_planner")
        if REC_DIR and _LOAD[0] == 1:
            os.makedirs(REC_DIR, exist_ok=True); p0 = self._global_plan_world_coord[0][0].location
            with open(os.path.join(REC_DIR, "plan.pkl"), "wb") as f:
                pickle.dump(dict(world0=(p0.x, p0.y), plan=[(dict(g), int(c.value)) for g, c in self._global_plan]), f)

    def control_pid(self, route_waypoints, velocity, speed_waypoints):
        s = SEG
        if not (s and s.here()): return super().control_pid(route_waypoints, velocity, speed_waypoints)
        s.push("control_pid", opaque=False)   # its three .cpu() calls are reported as d2h@post (noop@post on the CPU)
        try: return super().control_pid(route_waypoints, velocity, speed_waypoints)
        finally: s.pop(); s.base("stuck_cmp")

    def get_metric_info(self):
        s = SEG
        if not (s and s.here()): return super().get_metric_info()
        s.push("metric_info")
        try: return super().get_metric_info()
        finally: s.pop(); s.base("metric_json")

    def run_step(self, input_data, timestamp, sensors=None):
        s = SEG
        if s: s.begin(); s.push("img_crc")
        self._rid = ""
        try:
            c = 0
            for k in sorted(input_data):
                v = input_data[k][1] if isinstance(input_data[k], tuple) else None
                if isinstance(v, np.ndarray) and v.ndim == 3: c = zlib.crc32(v.tobytes(), c)
            self._img_crc = c
            if s: s.pop()
            rec = REC_DIR and _LOAD[0] == 1 and self.step + 1 < REC_STEPS
            self._rec = dict(step=self.step + 1, timestamp=timestamp, input_data=copy.deepcopy(input_data)) if rec else None
            control = super().run_step(input_data, timestamp, sensors)
            if rec:
                self._rec["control"] = (float(control.steer), float(control.throttle), float(control.brake)); self._rec["rid"] = self._rid
                fn = os.path.join(REC_DIR, f"step_{self.step:04d}.pkl")   # written under another name first: a kill leaves no cut file
                with open(fn + ".tmp", "wb") as f: pickle.dump(self._rec, f, protocol=4)
                os.replace(fn + ".tmp", fn); self._rec = None
            return control
        finally:
            if s: s.end(_LOAD[0], self.step, self._rid)
            if self.step in (1, 50) or self.step % 500 == 0:   # after the segment log of this step is closed
                print(f"[batch_client] v4 step={self.step} load={_LOAD[0]} main_thread={int(threading.current_thread() is threading.main_thread())} "
                      f"cuda_initialized={int(torch.cuda.is_initialized())} nvidia_fds={nvfd()}", flush=True)

    def destroy(self, results=None):
        if SEG: SEG.f.flush()
        print(f"[batch_client] v4 destroy load={_LOAD[0]} cuda_initialized={int(torch.cuda.is_initialized())} nvidia_fds={nvfd()}", flush=True)
        super().destroy(results)
