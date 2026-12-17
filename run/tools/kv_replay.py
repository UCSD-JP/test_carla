"""CARLA-free replay of saved SimLingo model inputs (jp 11-24): where does the 19/30 commentary mismatch of the KV cache path
on route 25378 (11-20 live check) come from: LoRA dropout left active (the official agent never calls eval()), bf16
rounding, or the cache wrapper itself?
Inputs: step_*.pt written by agents/simlingo_stage_probe.py (B2D_DUMP_N). One GPU, no CARLA.
Settings, in this order:
  shipped_bf16  as the official agent runs it (no eval(), bf16, FlashAttention)
  eval_bf16     model.eval(), bf16, FlashAttention
  eval_fp32     model.eval(), weights and float inputs cast to float32, FlashAttention modules switched to SDPA / naive
Per frame and setting, runs the full model call with
  orig1, orig2    the unmodified greedy_sample, twice, no seed
  seedA, seedB    the unmodified greedy_sample, twice, same torch seed before each (dropout is the only RNG user?)
  kv              make_cached_greedy from agents/simlingo_kv_probe.py (same wrapper as the 11-20 check)
and logs per pair: token ids match, first differing position, and (eval settings only) the top1-top2 logit gap of the
original full-forward path at that position (near tie?), plus the max abs difference of speed waypoints and route.
Any failure exits non-zero; summary.json lists only completed settings.
usage: kv_replay.py CKPT DUMP_DIR OUT_DIR"""
import os, sys, glob, csv, json, time, traceback, torch
import torch.nn.functional as F

CKPT, DUMP, OUT = sys.argv[1:4]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agents"))
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("SAVE_PATH", os.path.join(OUT, "viz/"))
from team_code.agent_simlingo import LingoAgent
from simlingo_kv_probe import make_cached_greedy
from model_mode import mode_info

def todev(x, dev, fdt=None):
    if torch.is_tensor(x):
        x = x.to(dev)
        return x.to(fdt) if (fdt is not None and x.is_floating_point()) else x
    if isinstance(x, tuple) and hasattr(x, "_fields"): return type(x)(*[todev(v, dev, fdt) for v in x])
    if isinstance(x, (list, tuple)): return type(x)(todev(v, dev, fdt) for v in x)
    if isinstance(x, dict): return {k: todev(v, dev, fdt) for k, v in x.items()}
    return x

def no_flash(m):
    """switch FlashAttention modules to a float32-capable path; returns what was changed"""
    changed = []
    for n, mod in m.named_modules():
        cls = type(mod)
        if cls.__name__.endswith("FlashAttention2"):
            ns = sys.modules[cls.__module__]; alt = getattr(ns, cls.__name__.replace("FlashAttention2", "SdpaAttention"), None)
            if alt is None: raise RuntimeError(f"no SDPA class for {cls.__module__}.{cls.__name__}")
            mod.__class__ = alt; changed.append(f"{n}:{cls.__name__}->{alt.__name__}")
        if getattr(mod, "use_flash_attn", False) is True:
            mod.use_flash_attn = False; changed.append(f"{n}:use_flash_attn=False")
        cfg = getattr(mod, "config", None)
        if cfg is not None and getattr(cfg, "_attn_implementation", None) == "flash_attention_2":
            cfg._attn_implementation = "sdpa"
    return changed

a = LingoAgent.__new__(LingoAgent); a.setup(CKPT + "+srv")
m = a.model; lm = m.language_model; dev = a.device   # shipped mode: no eval()
orig_gen = lm.greedy_sample; kv_gen = make_cached_greedy(lm)
cap = {}
def wrap(fn):
    def g(*a_, **k):
        cap["emb"] = a_[0] if a_ else k["input_embeds"]; cap["mask"] = k.get("attention_mask")
        cap["E"] = k.get("input_embed_matrix"); cap["W"] = k.get("logit_matrix")
        out = fn(*a_, **k); cap["toks"] = out[0][0].tolist(); return out
    return g

@torch.no_grad()
def call(di, path, seed=None):
    lm.greedy_sample = wrap(kv_gen if path == "kv" else orig_gen)
    if seed is not None: torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    wps, rt, lang = m(di)
    torch.cuda.synchronize()
    return dict(toks=cap["toks"], wps=None if wps is None else wps.float().cpu(), rt=None if rt is None else rt.float().cpu(),
                emb=cap["emb"], mask=cap["mask"], E=cap["E"], W=cap["W"])

@torch.no_grad()
def gap_at(r, j):
    """top1-top2 logit gap of the original full-forward path after the first j tokens of r (same call as greedy_sample)"""
    emb, mask = r["emb"], r["mask"]
    if j > 0:
        x = F.embedding(torch.tensor([r["toks"][:j]], device=emb.device), r["E"])
        emb = torch.cat([emb, x], 1)
        mask = torch.cat([mask, torch.ones((1, j), device=emb.device)], 1)  # greedy_sample appends ones in the default dtype
    feats, _ = lm.forward(embeddings=emb, attention_mask=mask, position_ids=None)
    top = F.linear(feats[:, -1], r["W"]).float().topk(2, -1)
    return float(top.values[0, 0] - top.values[0, 1]), int(top.indices[0, 0]), int(top.indices[0, 1])

def cmp(x, y):
    ta, tb = x["toks"], y["toks"]
    j = next((i for i in range(min(len(ta), len(tb))) if ta[i] != tb[i]), None)
    if j is None and len(ta) != len(tb): j = min(len(ta), len(tb))   # one stopped earlier (EOS)
    d = lambda p, q: "" if p is None or q is None else round(float((p - q).abs().max()), 5)
    return dict(match=int(ta == tb), len_a=len(ta), len_b=len(tb), first_diff=("" if j is None else j),
                wps_maxdiff=d(x["wps"], y["wps"]), route_maxdiff=d(x["rt"], y["rt"])), j

files = sorted(glob.glob(os.path.join(DUMP, "step_*.pt")))
if not files: print(f"[kv_replay] no inputs in {DUMP}", flush=True); sys.exit(2)
f = open(os.path.join(OUT, "kv_replay.csv"), "w", newline=""); w = csv.writer(f)
w.writerow(["setting", "step", "pair", "match", "len_a", "len_b", "first_diff", "gap_top1_top2", "top1", "top2", "b_token",
            "wps_maxdiff", "route_maxdiff"])
summary = {"inputs": len(files)}; meta = open(os.path.join(OUT, "settings.jsonl"), "w")
for setting in ("shipped_bf16", "eval_bf16", "eval_fp32"):
    try:
        fdt = None
        if setting == "eval_bf16": m.eval()
        if setting == "eval_fp32":
            changed = no_flash(m); m.float(); fdt = torch.float32
            meta.write(json.dumps(dict(setting=setting, attention_changes=len(changed), sample=changed[:6])) + "\n")
        meta.write(json.dumps(dict(setting=setting, weight_dtype=str(next(m.parameters()).dtype), **mode_info(m))) + "\n"); meta.flush()
        t0 = time.time()
        for fn in files:
            d = torch.load(fn, map_location="cpu"); di = todev(d["model_input"], dev, fdt)
            r = {p: call(di, "kv" if p == "kv" else "orig", seed=(1234 if p.startswith("seed") else None))
                 for p in ("orig1", "orig2", "seedA", "seedB", "kv")}
            ref = dict(toks=d["toks"], wps=None if d["speed_wps"] is None else d["speed_wps"].float(),
                       rt=None if d["route"] is None else d["route"].float())
            for pair, (x, y) in (("orig1_vs_closedloop", (r["orig1"], ref)), ("orig1_vs_orig2", (r["orig1"], r["orig2"])),
                                 ("seedA_vs_seedB", (r["seedA"], r["seedB"])), ("orig1_vs_kv", (r["orig1"], r["kv"]))):
                row, j = cmp(x, y); g = ("", "", ""); bt = ""
                if j is not None and setting != "shipped_bf16":   # with dropout active a recomputed gap is another random draw
                    g = gap_at(x, j); bt = y["toks"][j] if j < len(y["toks"]) else "end"
                w.writerow([setting, d["step"], pair, row["match"], row["len_a"], row["len_b"], row["first_diff"],
                            "" if g[0] == "" else round(g[0], 4), g[1], g[2], bt, row["wps_maxdiff"], row["route_maxdiff"]])
                s = summary.setdefault(f"{setting}/{pair}", [0, 0]); s[0] += row["match"]; s[1] += 1
            f.flush()
        summary[f"{setting}/seconds"] = round(time.time() - t0, 1)
    except Exception:
        traceback.print_exc(); print(f"[kv_replay] FAILED in {setting}", flush=True)
        json.dump({k: (f"{v[0]}/{v[1]} match" if isinstance(v, list) else v) for k, v in summary.items()},
                  open(os.path.join(OUT, "summary.json"), "w"), indent=1)
        sys.exit(1)
json.dump({k: (f"{v[0]}/{v[1]} match" if isinstance(v, list) else v) for k, v in summary.items()},
          open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print("[kv_replay] done", json.dumps(summary), flush=True)
