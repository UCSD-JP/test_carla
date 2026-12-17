"""Gate from block P to block L of cbat_sgl.sh (jp 12-01). Reads <P1 dir>/summary.json (float32, used only if its status
file says OK) and <P2 dir>/summary.json (bfloat16, status OK required), both written in this run (the chain passes the
directories it created); prints the decision and the reasons; exit 0 = pass.
Thresholds (chosen before the window; waypoints and route in metres):
  both runs   no masked prompt position dropped
  float32     (if it ran) official vs SGLang >= 29/30 tokens, waypoint and route difference <= 0.01 over matched inputs;
              all-at-once vs sequential SGLang 30/30 tokens, difference <= 0.01
  bfloat16    all-at-once and timing replies vs sequential SGLang: waypoint and route difference <= 0.25 over token-
              matched replies; at least 20/30 all-at-once and two thirds of the timing replies token-matched.
              0.25 is a heuristic: 11-24 eval bf16 inputs whose tokens differed moved waypoints by 0.125 median, 0.31 max;
              there is no direct evidence of how far a wrong hidden-state row moves them (expected: far more).
  bfloat16    only if float32 did not run: official vs SGLang >= 20/30 tokens (11-24 eval bf16 KV cache vs none: 22/30),
              difference <= 0.25 over matched
usage: sgl_gate.py P1_DIR P2_DIR"""
import sys, os, json

P1, P2 = sys.argv[1:3]
def load(d):
    p, s = os.path.join(d, "summary.json"), os.path.join(d, "status")
    ok = os.path.exists(s) and open(s).read().strip() == "OK"
    return json.load(open(p)) if ok and os.path.exists(p) else None
def num(frac): return int(frac.split("/")[0]), int(frac.split("/")[1])
f, b = load(P1), load(P2)
bad, notes = [], []
st1 = os.path.join(P1, "status")
if f is None: notes.append(f"fp32 not used (status {open(st1).read().strip() if os.path.exists(st1) else 'missing'})")
def le(d, k, tol, tag):
    v = d.get(k)
    if v is None: bad.append(f"{tag} {k} missing"); return
    notes.append(f"{tag} {k}={v}")
    if v > tol: bad.append(f"{tag} {k}={v} > {tol}")
if b is None:
    bad.append("bf16 summary missing")
else:
    if b.get("dropped_total", 1) != 0: bad.append(f"bf16 dropped_total={b.get('dropped_total')}")
    for key in ("conc_token_match", "timing_token_match_vs_seq"):
        if key not in b: bad.append(f"bf16 {key} missing"); continue
        n, t = num(b[key]); notes.append(f"bf16 {key}={b[key]}")
        need = 20 if key == "conc_token_match" else -(-2 * t // 3)
        if n < need: bad.append(f"bf16 {key}={b[key]} < {need} matched")
    le(b, "conc_wps_maxdiff_matched", 0.25, "bf16"); le(b, "conc_route_maxdiff_matched", 0.25, "bf16")
    le(b, "timing_wps_maxdiff_matched", 0.25, "bf16"); le(b, "timing_route_maxdiff_matched", 0.25, "bf16")
    notes.append(f"bf16 neighbour_input_wps_diff_median={b.get('neighbour_input_wps_diff_median')}")
if f is not None:
    if f.get("dropped_total", 1) != 0: bad.append(f"fp32 dropped_total={f.get('dropped_total')}")
    n, t = num(f["parity_token_match"]); notes.append(f"fp32 parity={f['parity_token_match']}")
    if n < 29: bad.append(f"fp32 parity {f['parity_token_match']} < 29/30")
    le(f, "parity_wps_maxdiff_matched", 0.01, "fp32"); le(f, "parity_route_maxdiff_matched", 0.01, "fp32")
    n, t = num(f["conc_token_match"]); notes.append(f"fp32 conc={f['conc_token_match']}")
    if n < t: bad.append(f"fp32 concurrent {f['conc_token_match']} not all equal")
    le(f, "conc_wps_maxdiff_matched", 0.01, "fp32"); le(f, "conc_route_maxdiff_matched", 0.01, "fp32")
elif b is not None:
    notes.append("fp32 did not run")
    n, t = num(b["parity_token_match"]); notes.append(f"bf16 parity={b['parity_token_match']}")
    if n < 20: bad.append(f"bf16 parity {b['parity_token_match']} < 20/30")
    le(b, "parity_wps_maxdiff_matched", 0.25, "bf16")
print(("PASS" if not bad else "FAIL: " + "; ".join(bad)) + " | " + ", ".join(notes))
sys.exit(1 if bad else 0)
