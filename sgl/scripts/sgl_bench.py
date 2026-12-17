"""CARLA-free check and timing of the SGLang path for SimLingo (jp 12-01), on the 30 saved inputs of 11-24
(results/2026-11-24w/dump, route 25378). Runs in the simlingo env against a running sgl_engine.py on the same GPU.
A. Parity, per input: official model call m(di) (eval state, greedy_sample without KV cache) vs the SGLang path
   (prefill here -> engine generate + driving forward -> heads here): token match, first differing position, max abs diff of
   speed waypoints and route. BENCH_FP32=1 runs the front model in float32 (SDPA); start the engine with SGL_DTYPE=float32.
   Summary: token matches, max waypoint / route difference over token-matched inputs, masked prompt positions dropped.
A2. Concurrency: all inputs submitted at once, compared with the sequential SGLang results of part A (same tokens ->
   waypoint / route difference). Mixed prefill batches (generation and driving forward together) happen here; a wrong
   hidden-state row offset shows as large waypoint differences.
B. Timing (bfloat16 only): k requests submitted at once (k = 1, 2, 4, 8, 16, 32; 5 rounds each, inputs cycled), per request
   engine request time for generation (admission + prompt prefill + decode + scheduler waits; not a step time), driving-
   forward request time, tokens, send->engine ms; round wall time; per k a least-squares fit gen_ms = a + b * tokens
   (b ~ decode ms per token under that load). Every reply is also compared with the sequential result of its input.
   The official call time (no KV cache, batch 1) from part A is kept for reference.
usage: sgl_bench.py CKPT DUMP_DIR ENGINE_SOCK OUT_DIR"""
import os, sys, glob, csv, json, time, statistics as st, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sgl_common import load_model, prefill, heads, connect, todev, wsend, wrecv

CKPT, DUMP, ESOCK, OUT = sys.argv[1:5]
FP32 = os.environ.get("BENCH_FP32") == "1"
os.makedirs(OUT, exist_ok=True); os.environ.setdefault("SAVE_PATH", os.path.join(OUT, "viz/"))
a, m, dev, fdt, changed = load_model(CKPT, fp32=FP32)
lm = m.language_model; orig = lm.greedy_sample; cap = {}
def wrapped(*a_, **k):
    out = orig(*a_, **k); cap["toks"] = out[0][0].tolist(); return out
lm.greedy_sample = wrapped
econn = connect(ESOCK)
files = sorted(glob.glob(os.path.join(DUMP, "step_*.pt")))
if not files: sys.exit(f"no inputs in {DUMP}")
summary = dict(inputs=len(files), fp32=FP32, attention_changes=len(changed), weight_dtype=str(next(m.parameters()).dtype))
rid = [0]
def roundtrip(batch):
    """batch: list of (emb, drv); submit all, then collect replies; returns replies in submit order"""
    ids = []; t_send = {}
    for emb, drv in batch:
        rid[0] += 1; ids.append(rid[0]); t_send[rid[0]] = time.monotonic(); wsend(econn, dict(rid=rid[0], emb=emb, drv=drv))
    got = {}
    while len(got) < len(ids):
        msg = wrecv(econn); msg["t_back"] = time.monotonic(); msg["t_send"] = t_send[msg["rid"]]; got[msg["rid"]] = msg
        if not msg["ok"]: sys.exit("engine error: " + msg.get("err", "")[-2000:])
    return [got[i] for i in ids]

def maxdiff(x, y):
    if x is None or y is None: return ""
    return round((x.float().cpu() - y.float().cpu()).abs().max().item(), 5)  # official outputs stay on the GPU

# A. parity
fa = open(os.path.join(OUT, "parity.csv"), "w", newline=""); wa = csv.writer(fa)
wa.writerow(["step", "match", "len_ref", "len_sgl", "first_diff", "wps_maxdiff", "route_maxdiff", "ref_ms", "prefill_ms",
             "gen_ms", "drv_ms", "queue_ms", "in_len", "dropped"])
pre, n_match, ref_ms_all, seq, dropped_total = [], 0, [], [], 0
md = lambda v: max(v) if v else None
for fn in files:
    d = torch.load(fn, map_location="cpu"); di = todev(d["model_input"], dev, fdt)
    with torch.no_grad():
        torch.cuda.synchronize(); t = time.perf_counter(); wps_r, rt_r, _ = m(di); torch.cuda.synchronize()
        ref_ms = (time.perf_counter() - t) * 1e3
    toks_r = cap["toks"]
    t = time.perf_counter(); emb, drv, in_len, dropped = prefill(m, di, dev, fdt); torch.cuda.synchronize()
    pre_ms = (time.perf_counter() - t) * 1e3; pre.append((emb, drv))
    r = roundtrip([(emb, drv)])[0]; wps_s, rt_s = heads(m, r["feats"], dev); toks_s = r["ids"]
    j = next((i for i, (x, y) in enumerate(zip(toks_r, toks_s)) if x != y), None)
    if j is None and len(toks_r) != len(toks_s): j = min(len(toks_r), len(toks_s))
    n_match += j is None; ref_ms_all.append(ref_ms); dropped_total += dropped
    seq.append(dict(toks=toks_s, wps=wps_s, rt=rt_s, match_ref=j is None, dw=maxdiff(wps_r, wps_s), dr=maxdiff(rt_r, rt_s)))
    wa.writerow([d.get("step", os.path.basename(fn)), int(j is None), len(toks_r), len(toks_s), "" if j is None else j,
                 maxdiff(wps_r, wps_s), maxdiff(rt_r, rt_s), round(ref_ms, 2), round(pre_ms, 2),
                 round((r["t_gen"] - r["t_recv"]) * 1e3, 2), round((r["t_drv"] - r["t_gen"]) * 1e3, 2),
                 round((r["t_recv"] - r["t_send"]) * 1e3, 2), in_len, dropped]); fa.flush()
summary["parity_token_match"] = f"{n_match}/{len(files)}"
summary["official_call_ms_median"] = round(st.median(ref_ms_all), 1)
summary["dropped_total"] = dropped_total
summary["parity_wps_maxdiff_matched"] = md([x["dw"] for x in seq if x["match_ref"] and x["dw"] != ""])
summary["parity_route_maxdiff_matched"] = md([x["dr"] for x in seq if x["match_ref"] and x["dr"] != ""])
print("[sgl_bench] parity", summary["parity_token_match"], flush=True)

def vs_seq(i, r):
    """compare one reply with the sequential SGLang result of input i -> (tokens equal, wps diff, route diff)"""
    wps, rt = heads(m, r["feats"], dev); s_ = seq[i]
    return r["ids"] == s_["toks"], maxdiff(s_["wps"], wps), maxdiff(s_["rt"], rt)

# A2. concurrency
rs = roundtrip(pre); cm = [vs_seq(i, r) for i, r in enumerate(rs)]
summary["conc_token_match"] = f"{sum(c[0] for c in cm)}/{len(cm)}"
summary["conc_wps_maxdiff_matched"] = md([c[1] for c in cm if c[0] and c[1] != ""])
summary["conc_route_maxdiff_matched"] = md([c[2] for c in cm if c[0] and c[2] != ""])
# reference scale, not a check: waypoint difference between neighbouring saved inputs (consecutive frames of one route)
xd = [maxdiff(seq[i]["wps"], seq[i + 1]["wps"]) for i in range(len(seq) - 1)]
summary["neighbour_input_wps_diff_median"] = st.median([x for x in xd if x != ""]) if any(x != "" for x in xd) else None
print("[sgl_bench] concurrent", summary["conc_token_match"], summary["conc_wps_maxdiff_matched"], flush=True)

# B. timing
if not FP32:
    fb = open(os.path.join(OUT, "timing.csv"), "w", newline=""); wb = csv.writer(fb)
    wb.writerow(["k", "round", "input", "gen_ms", "drv_ms", "queue_ms", "back_ms", "gen_tokens", "wall_ms", "same_tokens_as_seq", "wps_diff_vs_seq"])
    tm, tw, tr = [0, 0], [], []
    for k in (1, 2, 4, 8, 16, 32):
        g, tk, dv = [], [], []
        for rd in range(5):
            idx = [(rd * k + i) % len(pre) for i in range(k)]
            t = time.monotonic(); rs = roundtrip([pre[i] for i in idx]); wall = (time.monotonic() - t) * 1e3
            for i, r in zip(idx, rs):
                gm = (r["t_gen"] - r["t_recv"]) * 1e3; g.append(gm); tk.append(len(r["ids"])); dv.append((r["t_drv"] - r["t_gen"]) * 1e3)
                same, dw, dr = vs_seq(i, r); tm[0] += same; tm[1] += 1
                if same and dw != "": tw.append(dw)
                if same and dr != "": tr.append(dr)
                wb.writerow([k, rd, i, round(gm, 2), round(dv[-1], 2), round((r["t_recv"] - r["t_send"]) * 1e3, 2),
                             round((r["t_back"] - r["t_drv"]) * 1e3, 2), len(r["ids"]), round(wall, 1), int(same), dw])
            fb.flush()
        summary[f"k{k}_gen_ms_median"] = round(st.median(g), 1)
        summary[f"k{k}_drv_ms_median"] = round(st.median(dv), 1)
        if len(set(tk)) > 1:
            mt, mg = st.mean(tk), st.mean(g); b = sum((x - mt) * (y - mg) for x, y in zip(tk, g)) / sum((x - mt) ** 2 for x in tk)
            summary[f"k{k}_fit_ms_per_token"] = round(b, 2); summary[f"k{k}_fit_intercept_ms"] = round(mg - b * mt, 1)
        print(f"[sgl_bench] k={k} gen ms median {summary[f'k{k}_gen_ms_median']}", flush=True)
    summary["timing_token_match_vs_seq"] = f"{tm[0]}/{tm[1]}"; summary["timing_wps_maxdiff_matched"] = md(tw)
    summary["timing_route_maxdiff_matched"] = md(tr)
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print("[sgl_bench] done", json.dumps(summary), flush=True)
