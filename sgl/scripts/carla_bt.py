#!/usr/bin/env python3
"""carla_bt.py -- read the gdb stacks of dead CARLA processes (window 2, CARLA_GDB=1) and sort each death.

  python carla_bt.py RESULTS_DIR [RESULTS_DIR ...]     (searches */carla.log below each dir; changes nothing there)

Writes carla_deaths.tsv into the first RESULTS_DIR: one row per CARLA death (carla.log with "Signal 11" or a gdb stack).
The faulting thread's frames (bt) are resolved with CarlaUE4-Linux-Shipping.debug (gdb `info symbol`, one batch call).
Classes, fixed before the run (jp 12-03):
  route_end    the stack is a known route-triggered CARLA defect: large-map dormancy (ALargeMapManager ... Dormant,
               ASensor::EndPlay; CARLA #7772, Bench2Drive #235). The route ends here, score 0, no retry.
  system       the process died before its first route was driving (no tick yet in this process) or the stack is in
               start-up / map loading (UWorld load, LoadMap, Vulkan / RHI init).
  carla_vk_pso the faulting thread dies in FPackedUniformBuffers::Init called while a Vulkan graphics pipeline state is
               set (FVulkanGraphicsPipelineDescriptorState; same stack as CARLA #8088). Seen at route 25378 ticks 62-69 in
               2.6 % of first episodes (72/2,804), 0 of 1,321 later ones. Named class (jp 12-11), not route_end: the
               route restarts like any other death (provisional until the scenario-removed / warm-up controls run).
  unclassified anything else, including a death without a stack. Kept apart; same-route same-point repeats are listed
               (route, tick) so that a reproducible point can be judged by hand.
"""
import glob, json, os, re, subprocess, sys
BIN = "/data/users/jinpyo/b2d/carla0915/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping"
GDB = "/data/users/jinpyo/conda_envs/gdb/bin/gdb"
ROUTE_END = [r"LargeMapManager", r"Dormant", r"ASensor::EndPlay", r"token_type::operator"]
VK_PSO = [r"FPackedUniformBuffers::Init", r"FVulkanGraphicsPipelineDescriptorState::"]
SYSTEM = [r"LoadMap", r"UWorld::.*Load", r"LoadPackage", r"FVulkanDynamicRHI::Init", r"FVulkanDevice::(Init|CreateDevice)", r"RHIInit", r"FEngineLoop::(PreInit|Init)"]

def stack(log):
    t = open(log, errors="replace").read()
    m = re.search(r"B2D_GDB_BT_BEGIN\n(.*?)B2D_GDB_BT_END", t, re.S)
    sig = re.search(r"received signal (\w+)", t)
    if not m: return None, (sig.group(1) if sig else ("SIGSEGV" if "Signal 11" in t else "")), t, ""
    a = re.search(r"^\$\d+ = \(void \*\) (0x[0-9a-f]+)", m.group(1), re.M)
    si = a.group(1) if a else ""
    body = re.split(r"^Thread \d+ ", m.group(1), flags=re.M)[0]          # faulting thread only (bt), before `thread apply all`
    return re.findall(r"^#\d+\s+(0x[0-9a-f]+)", body, re.M), (sig.group(1) if sig else ""), t, si

def resolve(addrs):
    if not addrs: return {}
    a = sorted(set(addrs)); cmd = [GDB, "-q", "-nx", "-batch", BIN] + sum([["-ex", f"info symbol {x}"] for x in a], [])
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=1800).stdout.splitlines()
    out = [l for l in out if " in section " in l or l.startswith("No symbol")]
    return dict(zip(a, [re.sub(r" in section .*", "", l) for l in out])) if len(out) == len(a) else {x: "?" for x in a}

def ticks(d):
    try: return sum(1 for _ in open(os.path.join(d, "ticks.csv"))) - 1
    except OSError: return 0

def route(d):
    try:
        ph = [json.loads(x) for x in open(os.path.join(d, "phases.jsonl"))]
        rs = [p for p in ph if p.get("phase") == "route_start"]
        return (rs[-1].get("route", ""), rs[-1].get("town", ""), rs[-1].get("scenario", "")) if rs else ("", "", "")
    except OSError: return ("", "", "")

rows, allad = [], []
for R in sys.argv[1:]:
    for log in sorted(glob.glob(os.path.join(R, "**", "carla.log"), recursive=True)):
        d = os.path.dirname(log); ad, sig, t, si = stack(log)
        if ad is None and "Signal 11" not in t and "received signal" not in t: continue
        rows.append((d, ad or [], sig, si)); allad += ad or []
sym = resolve(allad)
out = os.path.join(sys.argv[1], "carla_deaths.tsv"); seen = {}
with open(out, "w") as f:
    f.write("dir\troute\ttown\tscenario\tticks_in_process\tsignal\tsi_addr\tclass\ttop_frames\n")
    for d, ad, sig, si in rows:
        fr = [sym.get(a, a) for a in ad]; s = " | ".join(fr[:8]); n = ticks(d); r = route(d)
        if any(re.search(p, x) for p in ROUTE_END for x in fr): c = "route_end"
        elif any(re.search(p, x) for p in VK_PSO for x in fr[:2]): c = "carla_vk_pso"
        elif n == 0 or any(re.search(p, x) for p in SYSTEM for x in fr[:15]): c = "system"
        else: c = "unclassified" if ad else "unclassified_no_stack"
        seen.setdefault((r[0], n // 5), []).append(d)
        f.write(f"{d}\t{r[0]}\t{r[1]}\t{r[2]}\t{n}\t{sig}\t{si}\t{c}\t{s}\n")
    f.write("# same route, same 5-tick bin, more than one death (a reproducible point to judge by hand):\n")
    for (rt, b), ds in sorted(seen.items()):
        if len(ds) > 1: f.write(f"# {rt} ticks {b*5}-{b*5+4}: {len(ds)} deaths\n")
print(f"{len(rows)} deaths -> {out}")
