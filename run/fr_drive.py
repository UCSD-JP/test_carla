"""fr_drive.py ROOT : frame-path analysis chain (jp 12-16; window Thu 2026-12-17 00:00-08:00 PST, soyorin GPU 0-3).
Started by run/go_1217.sh (window and GPU gates live there). One launch = k CARLA servers per GPU (carla0915_p1, no gdb), each
with its own fr_client.py; all clients walk through the same phases at the same wall-clock times:
  A camera 1024x512, no pause between ticks   (render capacity)
  P same, with perf on the first CARLA of each GPU (not used for rates)
  T camera 1024x512, 170 ms pause per tick    (the pause stands for the policy call; compare with the 12-16 runs)
  H camera 512x256
  N no camera                                 (only the spectator viewport is rendered)
Server variants: default | vps (viewport 160x120) | vpl (viewport 1706x1280) | low (-quality-level=Low). Viewport variants
run with HOME pointing to a copy of the Epic config under b2d/tmp, so the user's GameUserSettings.ini is not rewritten;
its md5 is checked after every launch and the original is put back if it changed.
Environment: FR_GPUS (default 0,1,2,3), FR_END (epoch; no launch starts later than 15 min before it), FR_ONLY (launch names)."""
import glob, hashlib, json, os, resource, shutil, signal, subprocess, sys, threading, time

B = "/data/users/jinpyo/b2d"; RUN = B + "/run"; CARLA = B + "/carla0915_p1"; PY = "/data/users/jinpyo/conda_envs/simlingo/bin/python"
QXML = B + "/results/2026-12-16b/queue220/queue.xml"; ROUTE = {"Town12": "11755", "Town02": "28048", "Town13": "3904"}
HOME0 = os.path.expanduser("~"); INI = HOME0 + "/.config/Epic/CarlaUE4/Saved/Config/LinuxNoEditor/GameUserSettings.ini"
VAR = {"default": (None, ""), "vps": ((160, 120), "-ResX=160 -ResY=120"), "vpl": ((1706, 1280), "-ResX=1706 -ResY=1280"), "low": (None, "-quality-level=Low"),
       "nr": (None, "")}   # nr: the client sets no_rendering_mode (GameViewport->bDisableWorldRendering, CarlaEngine.cpp:388); does the camera still deliver?
GAP = 12; STAGGER = 20
FULL = [("A", 1024, 512, 0, 90), ("P", 1024, 512, 0, 45), ("T", 1024, 512, 170, 60), ("H", 512, 256, 0, 60), ("N", 0, 0, 0, 40)]
SHORT = [("A", 1024, 512, 0, 25), ("P", 1024, 512, 0, 45), ("T", 1024, 512, 170, 15), ("H", 512, 256, 0, 15), ("N", 0, 0, 0, 10)]
D = "default"
PLAN = [("smoke", "Town02", [(1, D)], SHORT),
        ("S12a", "Town12", [(1, D), (2, D), (4, D), (8, D)], FULL),
        ("N12", "Town12", [(1, D), (1, "nr"), (4, "nr"), (4, D)], FULL),
        ("S02a", "Town02", [(8, D), (4, D), (2, D), (1, D)], FULL),
        ("V12k1", "Town12", [(1, D), (1, "vps"), (1, "vpl"), (1, "low")], FULL),
        ("V12k4", "Town12", [(4, "vps"), (4, D), (4, "low"), (4, "vpl")], FULL),
        ("V02k4", "Town02", [(4, "low"), (4, "vpl"), (4, D), (4, "vps")], FULL),
        ("S12b", "Town12", [(8, D), (4, D), (2, D), (1, D)], FULL),
        # only with FR_ONLY=IMG12 (run when the small viewport is faster): every frame of the first 200 ticks is saved, default twice vs 160x120 twice
        ("IMG12", "Town12", [(1, D), (1, "vps"), (1, D), (1, "vps")], [("S", 1024, 512, 0, 45)])]
PGIDS = set(); PROCS = []; LOCK = threading.Lock()

def log(*m): print(time.strftime("%H:%M:%S"), *m, flush=True)
def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest()
def sh(c): return subprocess.run(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True).stdout

def iso_home(var, vp):
    h = "%s/tmp/fr_home_%s" % (B, var); c = h + "/.config/Epic"
    with LOCK:
        if not os.path.isdir(c):
            os.makedirs(h + "/.config", exist_ok=True); shutil.copytree(HOME0 + "/.config/Epic", c)
            p = c + "/CarlaUE4/Saved/Config/LinuxNoEditor/GameUserSettings.ini"; out = []
            for ln in open(p).read().splitlines():
                k = ln.split("=")[0]
                if k in ("ResolutionSizeX", "LastUserConfirmedResolutionSizeX"): ln = "%s=%d" % (k, vp[0])
                if k in ("ResolutionSizeY", "LastUserConfirmedResolutionSizeY"): ln = "%s=%d" % (k, vp[1])
                out.append(ln)
            open(p, "w").write("\n".join(out) + "\n")
    return h

def carla_pid(pgid):
    for p in os.listdir("/proc"):
        if not p.isdigit(): continue
        try:
            st = open("/proc/%s/stat" % p).read(); comm = st[st.index("(") + 1:st.rindex(")")]
            if int(st[st.rindex(")") + 2:].split()[2]) == pgid and comm.startswith("CarlaUE4-Linux"): return int(p)
        except Exception: pass
    return None

def killpgs(pgids):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for g in pgids:
            try: os.killpg(g, sig)
            except Exception: pass
        time.sleep(4)

def cleanup(*_):
    log("cleanup")
    for p in PROCS:
        try: p.terminate()
        except Exception: pass
    killpgs(list(PGIDS)); os._exit(1)

def slot(L, gpu, idx, var, town, parg, res):
    d = "%s/g%d_s%d" % (L, gpu, idx); port = 23000 + gpu * 100 + idx * 4; os.makedirs(d, exist_ok=True)
    for att in (1, 2):
        for f in ("ready", "done", "err.txt"):
            if os.path.exists(d + "/" + f): os.remove(d + "/" + f)
        env = dict(os.environ); env.pop("CUDA_VISIBLE_DEVICES", None); vp, flags = VAR[var]
        if vp: env["HOME"] = iso_home(var, vp); env["XDG_CACHE_HOME"] = HOME0 + "/.cache"
        srv = subprocess.Popen("%s/CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=%d -graphicsadapter=%d %s" % (CARLA, port, gpu, flags),
                               shell=True, env=env, preexec_fn=os.setsid, stdout=open("%s/carla_%d.log" % (d, att), "w"), stderr=subprocess.STDOUT)
        with LOCK: PGIDS.add(srv.pid)
        cli = subprocess.Popen([PY, RUN + "/fr_client.py", "--port", str(port), "--route-xml", QXML, "--route-id", ROUTE[town], "--out", d,
                                "--t0-file", L + "/t0", "--phases", parg] + (["--no-render"] if var == "nr" else []), preexec_fn=os.setsid, stdout=open("%s/client_%d.log" % (d, att), "w"), stderr=subprocess.STDOUT)
        with LOCK: PGIDS.add(cli.pid)
        t = time.time()
        while time.time() - t < 900:
            if os.path.exists(d + "/ready"):
                res[(gpu, idx)] = dict(srv=srv, cli=cli, dir=d, port=port, var=var, att=att, t_ready=time.time() - t); return
            if cli.poll() is not None or srv.poll() is not None: break
            time.sleep(2)
        log("slot g%d_s%d attempt %d failed (server rc %s, client rc %s)" % (gpu, idx, att, srv.poll(), cli.poll()))
        killpgs([cli.pid, srv.pid])
    res[(gpu, idx)] = None

def gpu_thread(L, gpu, k, var, town, parg, res):
    ts = []
    for idx in range(k):
        t = threading.Thread(target=slot, args=(L, gpu, idx, var, town, parg, res)); t.start(); ts.append(t); time.sleep(STAGGER)
    for t in ts: t.join()

def read_threads(pid):
    out = {}
    try: tids = os.listdir("/proc/%d/task" % pid)
    except Exception: return out
    for tid in tids:
        try:
            st = open("/proc/%d/task/%s/stat" % (pid, tid)).read(); r = st[st.rindex(")") + 2:].split()
            out[tid] = (st[st.index("(") + 1:st.rindex(")")], int(r[11]) + int(r[12]), r[36])
        except Exception: pass
    return out

def thr_sample(L, ph, ok, dt):
    a = {k: read_threads(v["pid"]) for k, v in ok.items() if v.get("pid")}; t0 = time.time(); time.sleep(dt)
    b = {k: read_threads(v["pid"]) for k, v in ok.items() if v.get("pid")}; el = time.time() - t0; hz = os.sysconf("SC_CLK_TCK")
    with open(L + "/threads.tsv", "a") as f:
        for k in a:
            for tid, (comm, j, cpu) in b[k].items():
                if tid in a[k]:
                    pct = (j - a[k][tid][1]) / hz / el * 100
                    if pct >= 0.5: f.write("%s\t%d\t%d\t%s\t%s\t%.1f\t%s\n" % (ph, k[0], k[1], tid, comm, pct, cpu))
    fr = sorted(int(open(p).read()) for p in glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq"))
    if fr: open(L + "/freq.tsv", "a").write("%s\t%d\t%d\t%d\t%d\n" % (ph, fr[len(fr) // 10], fr[len(fr) // 2], fr[len(fr) * 9 // 10], fr[-1]))

def perf(ok):
    tgt = {}
    for (g, i), v in sorted(ok.items()):
        if v.get("pid"): tgt.setdefault(g, v)
    for tag, opt, sec in (("fp", ["-F", "99", "-g"], "10"), ("dwarf", ["-F", "49", "--call-graph", "dwarf,8192"], "6")):
        ps = [subprocess.Popen(["perf", "record", "-q"] + opt + ["-p", str(v["pid"]), "-o", "%s/perf_%s.data" % (v["dir"], tag), "--", "sleep", sec],
                               stdout=subprocess.DEVNULL, stderr=open("%s/perf_%s.err" % (v["dir"], tag), "w")) for v in tgt.values()]
        for p in ps:
            try: p.wait(timeout=60)
            except Exception: p.kill()
    return [v["dir"] for v in tgt.values()]

def envshot(L, tag):
    open("%s/env_%s.txt" % (L, tag), "w").write(
        sh("date; cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort | uniq -c; nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader; "
           "nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader; md5sum %s; uptime; "
           "grep -H ^ResolutionSize %s/tmp/fr_home_*/.config/Epic/CarlaUE4/Saved/Config/LinuxNoEditor/GameUserSettings.ini" % (INI, B)))

def run_launch(root, name, town, assign, phases, ini0):
    L = "%s/%s" % (root, name); os.makedirs(L); log("launch", name, town, assign)
    ph = []; t = 0
    for nm, w, h, think, dur in phases: ph.append((nm, w, h, think, t, dur)); t += dur + GAP
    parg = ",".join("%s:%d:%d:%d:%d:%d" % p for p in ph)
    envshot(L, "pre")
    mons = [subprocess.Popen(["nvidia-smi", "dmon", "-s", "pucmt", "-d", "1", "-o", "T"], stdout=open(L + "/dmon.txt", "w"), stderr=subprocess.STDOUT),
            subprocess.Popen(["nvidia-smi", "pmon", "-s", "um", "-d", "2", "-o", "T"], stdout=open(L + "/pmon.txt", "w"), stderr=subprocess.STDOUT)]
    PROCS.extend(mons)
    res = {}; ths = [threading.Thread(target=gpu_thread, args=(L, g, k, var, town, parg, res)) for g, (k, var) in assign]
    for x in ths: x.start()
    for x in ths: x.join()
    ok = {k: v for k, v in res.items() if v}
    for v in ok.values(): v["pid"] = carla_pid(v["srv"].pid)
    log("ready %d of %d" % (len(ok), len(res)), "load s:", " ".join("%.0f" % v["t_ready"] for v in ok.values()))
    good = False
    if ok:
        T0 = time.time() + 15
        json.dump(dict(name=name, town=town, T0=T0, phases=ph, assign=[(g, k, var) for g, (k, var) in assign],
                       slots=[dict(gpu=g, slot=i, var=v["var"], pid=v["pid"], port=v["port"], att=v["att"], dir=os.path.basename(v["dir"]), t_ready=v["t_ready"]) for (g, i), v in sorted(ok.items())]),
                  open(L + "/launch.json", "w"), indent=1)
        open(L + "/t0.tmp", "w").write("%f" % T0); os.rename(L + "/t0.tmp", L + "/t0")
        pdirs = []
        for nm, w, h, think, start, dur in ph:
            dt = min(10, dur * 0.4); time.sleep(max(0, T0 + start + min(10, dur * 0.3) - time.time()))
            thr_sample(L, nm, ok, dt)
            if nm == "P": pdirs = perf(ok)
        time.sleep(max(0, T0 + t - GAP + 5 - time.time()))
        t_w = time.time()
        while time.time() - t_w < 90 and any(v["cli"].poll() is None for v in ok.values()): time.sleep(1)
        n = [sum(1 for _ in open(v["dir"] + "/ticks.csv")) if os.path.exists(v["dir"] + "/ticks.csv") else 0 for v in ok.values()]
        log("ticks per slot:", n, "clients done:", sum(os.path.exists(v["dir"] + "/done") for v in ok.values())); good = min(n) > 50
        for d in pdirs:   # symbolise later, in the background, off the measured interval
            for tag in ("fp", "dwarf"):
                subprocess.Popen("nice timeout 1500 perf report -i %s/perf_%s.data --stdio --no-children --sort comm,sym -g none --percent-limit 0.2 > %s/perf_%s.txt 2> /dev/null; "
                                 "nice timeout 1500 perf report -i %s/perf_%s.data --stdio --no-children --sort comm,sym -g caller,0.5,callee --percent-limit 2 > %s/perf_%s_cg.txt 2> /dev/null" % ((d, tag) * 4),
                                 shell=True, preexec_fn=os.setsid)
    with LOCK: pg = list(PGIDS); PGIDS.clear()
    killpgs(pg)
    for m in mons: m.terminate(); PROCS.remove(m)
    time.sleep(3); envshot(L, "post")
    if md5(INI) != md5(ini0):
        shutil.copy2(INI, L + "/GameUserSettings.ini.changed"); shutil.copy2(ini0, INI); log("WARNING: GameUserSettings.ini was changed by this launch; original put back")
    log("launch", name, "end; GPU MiB:", sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").split())
    return good

def main():
    root = sys.argv[1]; os.makedirs(root, exist_ok=True); os.environ["TZ"] = "America/Los_Angeles"; time.tzset()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); signal.signal(signal.SIGTERM, cleanup); signal.signal(signal.SIGINT, cleanup)
    gpus = [int(x) for x in os.environ.get("FR_GPUS", "0,1,2,3").split(",")]; end = float(os.environ.get("FR_END", "0")); only = os.environ.get("FR_ONLY", "")
    ini0 = root + "/GameUserSettings.ini.orig"
    if not os.path.exists(ini0): shutil.copy2(INI, ini0)
    log("chain start; GPUs", gpus, "ini md5", md5(ini0))
    for name, town, items, phases in PLAN:
        if (only and name not in only.split(",")) or (not only and name.startswith("IMG")): continue
        for c in range(0, len(items), len(gpus)):
            nm = name if len(items) <= len(gpus) else "%s_c%d" % (name, c // len(gpus))
            if os.path.exists(root + "/STOP"): log("STOP file; chain ends"); return
            if end and time.time() + 900 > end: log("window end near; chain ends before", nm); return
            if os.path.exists("%s/%s" % (root, nm)): log("skip", nm, "(directory exists)"); continue
            good = run_launch(root, nm, town, list(zip(gpus, items[c:c + len(gpus)])), phases, ini0)
            if name == "smoke" and not good: log("smoke failed; chain ends"); return
    log("chain end")

if __name__ == "__main__": main()
