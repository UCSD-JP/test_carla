"""1 s resource sampler for one stage. Writes under OUT:
  machine.csv : t, cpu_idle_pct (delta /proc/stat), mem_available_kb
  procs.csv   : t, pid, comm, role, vmrss_kb, vmhwm_kb, cpu_s (utime+stime), run_delay_s (schedstat), threads
  gpu.csv     : t, gpu, util_pct, mem_used_mib, mem_total_mib (all GPUs)
  gpu_procs.csv: t, gpu_uuid, pid, used_mib (compute apps; graphics/Vulkan procs may not appear)
  carla_threads.csv: t, pid, tid, tname, cpu_s (CarlaUE4 threads only)
Only processes owned by this user and matching CarlaUE4 / leaderboard_evaluator / docker are sampled.
Stops when STOP file appears or after --max-s."""
import os, sys, time, subprocess, argparse
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--max-s", type=int, default=36000)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
HZ = os.sysconf("SC_CLK_TCK"); UID = os.getuid()
def rd(p):
    try:
        with open(p) as f: return f.read()
    except Exception: return None
def cpu_tot():
    v = [int(x) for x in rd("/proc/stat").split("\n")[0].split()[1:]]
    return sum(v), v[3] + v[4]
def role(cmd):
    if "CarlaUE4" in cmd: return "carla"
    if "leaderboard_evaluator" in cmd: return "evaluator"
    if "d1_probe" in cmd: return "probe"
    return None
f_m = open(f"{a.out}/machine.csv", "a", buffering=1); f_p = open(f"{a.out}/procs.csv", "a", buffering=1)
f_g = open(f"{a.out}/gpu.csv", "a", buffering=1); f_gp = open(f"{a.out}/gpu_procs.csv", "a", buffering=1)
f_t = open(f"{a.out}/carla_threads.csv", "a", buffering=1)
for f, h in ((f_m, "t,cpu_idle_pct,mem_available_kb"), (f_p, "t,pid,comm,role,vmrss_kb,vmhwm_kb,cpu_s,run_delay_s,threads"),
             (f_g, "t,gpu,util_pct,mem_used_mib,mem_total_mib"), (f_gp, "t,gpu_uuid,pid,used_mib"),
             (f_t, "t,pid,tid,tname,cpu_s")):
    if f.tell() == 0: f.write(h + "\n")
prev = cpu_tot(); t_end = time.time() + a.max_s
while time.time() < t_end and not os.path.exists(f"{a.out}/STOP"):
    t0 = time.time(); ts = round(t0, 1)
    cur = cpu_tot(); dt, di = cur[0] - prev[0], cur[1] - prev[1]; prev = cur
    mem = [l for l in rd("/proc/meminfo").split("\n") if l.startswith("MemAvailable")][0].split()[1]
    f_m.write(f"{ts},{round(100.0*di/dt,2) if dt else ''},{mem}\n")
    for pid in os.listdir("/proc"):
        if not pid.isdigit(): continue
        try:
            if os.stat(f"/proc/{pid}").st_uid != UID: continue
        except Exception: continue
        cmd = (rd(f"/proc/{pid}/cmdline") or "").replace("\0", " ")
        r = role(cmd)
        if not r: continue
        st = rd(f"/proc/{pid}/status") or ""; kv = dict(l.split(":", 1) for l in st.split("\n") if ":" in l)
        s = (rd(f"/proc/{pid}/stat") or "").rsplit(")", 1)[-1].split()
        sch = (rd(f"/proc/{pid}/schedstat") or "0 0 0").split()
        if len(s) < 15: continue
        cpu_s = (int(s[11]) + int(s[12])) / HZ
        f_p.write(f"{ts},{pid},{kv.get('Name','').strip()},{r},{kv.get('VmRSS','0 kB').split()[0]},"
                  f"{kv.get('VmHWM','0 kB').split()[0]},{cpu_s:.2f},{int(sch[1])/1e9:.3f},{kv.get('Threads','').strip()}\n")
        # 11-20 fix: Name has a leading tab; also sample evaluator threads (per-thread CPU of the model process)
        if (r == "carla" and kv.get("Name", "").strip().startswith("CarlaUE4")) or r == "evaluator":
            for tid in os.listdir(f"/proc/{pid}/task"):
                ts_ = (rd(f"/proc/{pid}/task/{tid}/stat") or "").rsplit(")", 1)[-1].split()
                nm = (rd(f"/proc/{pid}/task/{tid}/comm") or "").strip().replace(",", "_")
                if len(ts_) >= 13:
                    f_t.write(f"{ts},{pid},{tid},{nm},{(int(ts_[11])+int(ts_[12]))/HZ:.2f}\n")
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        for l in q.strip().split("\n"):
            f_g.write(f"{ts}," + ",".join(x.strip() for x in l.split(",")) + "\n")
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        for l in q.strip().split("\n"):
            if l.strip(): f_gp.write(f"{ts}," + ",".join(x.strip() for x in l.split(",")) + "\n")
    except Exception as e:
        f_g.write(f"{ts},ERR,{e},,\n")
    time.sleep(max(0.0, 1.0 - (time.time() - t0)))
