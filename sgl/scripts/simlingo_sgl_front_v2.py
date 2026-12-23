"""SimLingo front server for the SGLang engine, v2 (jp 12-01 night, for the next window; v1 unchanged). Same processing as
v1 (no added GPU synchronization; the one synchronize after prefill is v1's). Changes: (1) request id: a client message
{"rid", "x"} (agents/simlingo_batch_client_v4.py) is accepted next to the plain v3 message; the client rid is logged on the
prefill and done rows and returned in info["rid"]; erid = this front's id of the engine request (rid column of engine.csv).
(2) server.csv adds, in ms: recv_ms (read of the client message), unpk_ms (unpickle), pre_ms (vision + adaptors + copy of the
embeddings to the host + the synchronize), esend_ms (pack + send to the engine) on prefill rows; heads_ms (driving heads +
token decode), reply_ms (pickle + send of the reply), erecv_ms (read + unpack of the engine reply), t_rx (monotonic time the
engine reply was read) on done rows. gen_ms of a prefill row keeps its v1 meaning (pre_ms + esend_ms), eng_ms too
(engine send -> heads done). (3) wall time and thread CPU time of the main loop go to <LOG>.loop every 5 s.
Protocol and reply tuple as simlingo_batch_server_v3.py (authkey b2d-batch): (wps, route, lang, info).
Per request: vision + adaptors (official code, eval state, same calls as v3 prefill) on this process's GPU, then the
language model and the driving forward in the engine process (sgl_engine.py, same GPU), then the driving heads here.
The front does not wait for the engine: requests stay in flight there while new ones are prefilled.
server.csv: v3 columns plus drv_ms, eng_ms, queue_ms. Rows: prefill (gen_ms = vision + adaptor ms, batch = requests in
flight), done (gen_ms = engine generation ms, drv_ms = engine driving forward ms, eng_ms = send to reply, batch = in flight
at submit). There are no step rows: decoding steps happen inside SGLang.
info to the client: gen_ms = engine generation ms; batch_max = requests in flight at submit; drv_batch = 1.
Requires B2D_MODEL_MODE=eval (the merged LoRA is the eval state).
usage: simlingo_sgl_front.py CKPT SOCK LOG.csv ENGINE_SOCK"""
import os, sys, time, threading, csv, pickle, traceback, torch
from multiprocessing.connection import Listener, wait
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "run", "agents"))
from sgl_common import load_model, prefill, heads, connect, wsend, wrecv
from model_mode import log_mode, set_threads
if os.environ.get("B2D_NVTX") == "1":   # 12-20: NVTX ranges for the window-1 nsys profile
    NP, NQ_ = torch.cuda.nvtx.range_push, torch.cuda.nvtx.range_pop
else:
    NP = NQ_ = lambda *a: None

CKPT, SOCK, LOG, ESOCK = sys.argv[1:5]
if os.environ.get("B2D_MODEL_MODE") != "eval": sys.exit("[sgl_front] needs B2D_MODEL_MODE=eval (merged LoRA = eval state)")
os.environ.setdefault("SAVE_PATH", os.path.dirname(os.path.abspath(LOG)) + "/srv_viz/")
set_threads("sgl_front")
a, m, dev, _, _ = load_model(CKPT)
log_mode(m, "sgl_front", os.environ.get("B2D_MODE_LOG"))
econn = connect(ESOCK)
print(f"[sgl_front] engine connected {ESOCK}", flush=True)
ANS = [int(i) for i in m.tokenizer("Waypoints:", add_special_tokens=False)["input_ids"]]  # trained answer of the commentary-off prompt (lang="fixed")
print(f"[sgl_front] fixed answer ids {ANS}", flush=True)

conns, lock = [], threading.Lock()
if os.path.exists(SOCK): os.unlink(SOCK)
lis = Listener(SOCK, family="AF_UNIX", authkey=b"b2d-batch")
def acceptor():
    while True:
        try: c = lis.accept()
        except Exception as e: print("[sgl_front] accept failed:", repr(e), flush=True); continue
        with lock: conns.append(c)
threading.Thread(target=acceptor, daemon=True).start()
f = open(LOG, "w", newline=""); w = csv.writer(f)
w.writerow(["t", "event", "batch", "in_len", "gen_tokens", "gen_ms", "drv_batch", "t_mono", "drv_ms", "eng_ms", "queue_ms",
            "rid", "erid", "recv_ms", "unpk_ms", "pre_ms", "esend_ms", "heads_ms", "reply_ms", "erecv_ms", "t_rx"])
lf = open(LOG + ".loop", "w", newline=""); lw = csv.writer(lf); lw.writerow(["t", "t_mono", "wall_ms", "tcpu_ms", "requests"])
ms = lambda a, b: round((b - a) * 1e3, 3)
if os.environ.get("B2D_TID_FILE"):
    with open(os.environ["B2D_TID_FILE"], "w") as tf: tf.write(f"{threading.get_native_id()}\n")
print(f"[sgl_front] ready sock={SOCK}", flush=True)  # same "ready" marker pattern as the batch server

pending, waiting, rid = {}, set(), 0
def finish(msg, t_e0, t_rx):
    r = pending.pop(msg["rid"]); t_h = time.perf_counter()
    if not msg["ok"]:
        print("[sgl_front] engine error; dropping this client:", msg.get("err", "")[-500:], flush=True)
        with lock:
            if r["conn"] in conns: conns.remove(r["conn"])
        waiting.discard(r["conn"]); r["conn"].close(); return
    NP("f_heads"); wps, rt = heads(m, msg["feats"], dev); NQ_()
    ids = msg["ids"]; lang = m.tokenizer.batch_decode([ids], skip_special_tokens=True)
    gen_ms = (msg["t_gen"] - msg["t_recv"]) * 1e3; drv_ms = (msg["t_drv"] - msg["t_gen"]) * 1e3
    eng_ms = (time.monotonic() - r["t_send"]) * 1e3; queue_ms = (msg["t_recv"] - r["t_send"]) * 1e3
    out = (wps, rt, lang, dict(gen_ms=gen_ms, toks=ids, in_len=r["in_len"], batch_max=r["inflight"], drv_batch=1, rid=r["crid"]))
    t_s = time.perf_counter(); NP("f_reply")
    try: r["conn"].send_bytes(pickle.dumps(out))
    except (BrokenPipeError, EOFError, OSError): pass
    NQ_(); t_d = time.perf_counter(); waiting.discard(r["conn"])
    w.writerow([round(time.time(), 3), "done", r["inflight"], r["in_len"], len(ids), round(gen_ms, 2), 1, round(time.monotonic(), 4),
                round(drv_ms, 2), round(eng_ms, 2), round(queue_ms, 2),
                r["crid"], msg["rid"], "", "", "", "", ms(t_h, t_s), ms(t_s, t_d), ms(t_e0, t_h), round(t_rx, 4)]); f.flush()

lt, lc, ln, nreq = time.monotonic(), time.thread_time(), time.monotonic() + 5, 0
while True:
    if time.monotonic() >= ln:
        a_, c_ = time.monotonic(), time.thread_time(); lw.writerow([round(time.time(), 3), round(a_, 4), ms(lt, a_), ms(lc, c_), nreq]); lf.flush()
        lt, lc, ln, nreq = a_, c_, a_ + 5, 0
    with lock: cs = [c for c in conns if c not in waiting]
    ready = wait(cs + [econn], timeout=0.05)
    for c in ready:
        if c is econn:
            try: t_e0 = time.perf_counter(); NP("f_erecv"); em = wrecv(econn); NQ_(); finish(em, t_e0, time.monotonic())
            except (EOFError, OSError): sys.exit("[sgl_front] engine connection lost")
            continue
        t_r0 = time.perf_counter(); NP("f_recv")
        try: raw = c.recv_bytes()
        except (EOFError, OSError):
            NQ_()
            with lock: conns.remove(c)
            continue
        NQ_()
        t_r1 = time.perf_counter(); di = pickle.loads(raw); crid = ""; lang = True
        if isinstance(di, dict) and "rid" in di: crid, lang, di = di["rid"], di.get("lang", True), di["x"]  # 12-15: True generate | "fixed" append ANS + EOS | False nothing
        nreq += 1; t_p = time.perf_counter()
        NP("f_prefill")
        try: emb, drv, in_len, dropped = prefill(m, di, dev); torch.cuda.synchronize(); NQ_()
        except Exception:
            NQ_()
            traceback.print_exc(); print("[sgl_front] prefill failed; dropping this client", flush=True)
            with lock: conns.remove(c)
            c.close(); continue
        if dropped: print(f"[sgl_front] note: {dropped} masked prompt positions dropped", flush=True)
        t_q = time.perf_counter()
        rid += 1; pending[rid] = dict(conn=c, in_len=in_len, inflight=len(pending) + 1, t_send=time.monotonic(), crid=crid)
        NP("f_esend"); wsend(econn, dict(rid=rid, emb=emb, drv=drv, lang=("fixed" if lang == "fixed" else bool(lang)), ans=ANS)); NQ_(); waiting.add(c); t_w = time.perf_counter()
        w.writerow([round(time.time(), 3), "prefill", len(pending), in_len, "", round((t_w - t_p) * 1e3, 2), "",
                    round(time.monotonic(), 4), "", "", "", crid, rid, ms(t_r0, t_r1), ms(t_r1, t_p), ms(t_p, t_q), ms(t_q, t_w), "", "", "", ""])
