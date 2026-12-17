"""SimLingo front server for the SGLang engine (jp 12-01). Drop-in for simlingo_batch_server_v3.py: same client socket
protocol (agents/simlingo_batch_client_v3.py, authkey b2d-batch) and reply tuple (wps, route, lang, info).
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

CKPT, SOCK, LOG, ESOCK = sys.argv[1:5]
if os.environ.get("B2D_MODEL_MODE") != "eval": sys.exit("[sgl_front] needs B2D_MODEL_MODE=eval (merged LoRA = eval state)")
os.environ.setdefault("SAVE_PATH", os.path.dirname(os.path.abspath(LOG)) + "/srv_viz/")
set_threads("sgl_front")
a, m, dev, _, _ = load_model(CKPT)
log_mode(m, "sgl_front", os.environ.get("B2D_MODE_LOG"))
econn = connect(ESOCK)
print(f"[sgl_front] engine connected {ESOCK}", flush=True)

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
w.writerow(["t", "event", "batch", "in_len", "gen_tokens", "gen_ms", "drv_batch", "t_mono", "drv_ms", "eng_ms", "queue_ms"])
if os.environ.get("B2D_TID_FILE"):
    with open(os.environ["B2D_TID_FILE"], "w") as tf: tf.write(f"{threading.get_native_id()}\n")
print(f"[sgl_front] ready sock={SOCK}", flush=True)  # same "ready" marker pattern as the batch server

pending, waiting, rid = {}, set(), 0
def finish(msg):
    r = pending.pop(msg["rid"])
    if not msg["ok"]:
        print("[sgl_front] engine error; dropping this client:", msg.get("err", "")[-500:], flush=True)
        with lock:
            if r["conn"] in conns: conns.remove(r["conn"])
        waiting.discard(r["conn"]); r["conn"].close(); return
    wps, rt = heads(m, msg["feats"], dev)
    ids = msg["ids"]; lang = m.tokenizer.batch_decode([ids], skip_special_tokens=True)
    gen_ms = (msg["t_gen"] - msg["t_recv"]) * 1e3; drv_ms = (msg["t_drv"] - msg["t_gen"]) * 1e3
    eng_ms = (time.monotonic() - r["t_send"]) * 1e3; queue_ms = (msg["t_recv"] - r["t_send"]) * 1e3
    out = (wps, rt, lang, dict(gen_ms=gen_ms, toks=ids, in_len=r["in_len"], batch_max=r["inflight"], drv_batch=1))
    try: r["conn"].send_bytes(pickle.dumps(out))
    except (BrokenPipeError, EOFError, OSError): pass
    waiting.discard(r["conn"])
    w.writerow([round(time.time(), 3), "done", r["inflight"], r["in_len"], len(ids), round(gen_ms, 2), 1, round(time.monotonic(), 4),
                round(drv_ms, 2), round(eng_ms, 2), round(queue_ms, 2)]); f.flush()

while True:
    with lock: cs = [c for c in conns if c not in waiting]
    ready = wait(cs + [econn], timeout=0.05)
    for c in ready:
        if c is econn:
            try: finish(wrecv(econn))
            except (EOFError, OSError): sys.exit("[sgl_front] engine connection lost")
            continue
        try: di = pickle.loads(c.recv_bytes())
        except (EOFError, OSError):
            with lock: conns.remove(c)
            continue
        t_p = time.perf_counter()
        try: emb, drv, in_len, dropped = prefill(m, di, dev); torch.cuda.synchronize()
        except Exception:
            traceback.print_exc(); print("[sgl_front] prefill failed; dropping this client", flush=True)
            with lock: conns.remove(c)
            c.close(); continue
        if dropped: print(f"[sgl_front] note: {dropped} masked prompt positions dropped", flush=True)
        rid += 1; pending[rid] = dict(conn=c, in_len=in_len, inflight=len(pending) + 1, t_send=time.monotonic())
        wsend(econn, dict(rid=rid, emb=emb, drv=drv)); waiting.add(c)
        w.writerow([round(time.time(), 3), "prefill", len(pending), in_len, "", round((time.perf_counter() - t_p) * 1e3, 2), "",
                    round(time.monotonic(), 4), "", "", ""])
