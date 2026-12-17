"""Cross-worker batching server for the SimLingo default eval path (use_cot=1), jp 11-20 night prototype.
One process holds one SimLingo model on its GPU. Evaluator processes (agents/simlingo_batch_client.py) send each
model call (a DrivingInput on CPU) over a unix socket. The server runs the per-request prefix (vision + adaptors)
when a request arrives, then decodes all in-flight requests together, one token per step for every request
(no KV cache, same as the original greedy loop; rows are left padded with attention mask + position ids).
A request that hits EOS (or 100 tokens) leaves the batch and gets its driving forward; new requests join at
the next step (continuous batching). B=1 reproduces the original call sequence exactly.
v2 (jp 11-24): the model stays in the shipped mode (no eval(); LoRA dropout active as in the official agent) unless
B2D_MODEL_MODE=eval; B2D_TORCH_THREADS sets torch threads; the mode is logged at start (and to B2D_MODE_LOG).
v3 (jp 11-25): writes the id of the thread that runs every model step (the main loop thread) to B2D_TID_FILE before
"ready", so the driver can attach per-second perf to it and pin it; server.csv adds t_mono (monotonic, at the row).
Not identical to the per-worker process: the driving adaptor runs before generation here (deterministic in the
public code), and with dropout active all requests share one CUDA RNG stream whose use depends on batch composition.
usage: simlingo_batch_server_v2.py CKPT SOCK LOG.csv"""
import os, sys, time, threading, csv, pickle, traceback, torch
import torch.nn.functional as F
from multiprocessing.connection import Listener, wait
from team_code.agent_simlingo import LingoAgent
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agents"))
from model_mode import apply_mode, log_mode, set_threads

CKPT, SOCK, LOG = sys.argv[1:4]

def todev(x, dev):
    if torch.is_tensor(x): return x.to(dev, non_blocking=True)
    if isinstance(x, tuple) and hasattr(x, "_fields"): return type(x)(*[todev(v, dev) for v in x])
    if isinstance(x, (list, tuple)): return type(x)(todev(v, dev) for v in x)
    if isinstance(x, dict): return {k: todev(v, dev) for k, v in x.items()}
    return x

os.environ.setdefault("SAVE_PATH", os.path.dirname(os.path.abspath(LOG)) + "/srv_viz/")  # the agent setup builds a save path from it
set_threads("batch_server")
a = LingoAgent.__new__(LingoAgent); a.setup(CKPT + "+srv")  # "+root" form: no route logger, string save path (as the evaluator gets)
m = apply_mode(a.model); lm = m.language_model; dev = a.device
log_mode(m, "batch_server", os.environ.get("B2D_MODE_LOG"))
var = lm.variant
eos = (m.tokenizer.added_tokens_encoder['<|end|>'] if var == 'OpenGVLab/InternVL2-4B' else
       m.tokenizer.added_tokens_encoder['<|im_end|>'] if var == 'OpenGVLab/InternVL2-2B' else m.tokenizer.eos_token_id)
E = m.adaptors.language.embed_tokens.weight; W = m.adaptors.language.lm_head.weight

conns, lock = [], threading.Lock()
if os.path.exists(SOCK): os.unlink(SOCK)
lis = Listener(SOCK, family="AF_UNIX", authkey=b"b2d-batch")
def acceptor():
    while True:
        try: c = lis.accept()
        except Exception as e:  # a failed handshake must not stop accepting
            print("[batch_server] accept failed:", repr(e), flush=True); continue
        with lock: conns.append(c)
threading.Thread(target=acceptor, daemon=True).start()
f = open(LOG, "w", newline=""); w = csv.writer(f)
w.writerow(["t", "event", "batch", "in_len", "gen_tokens", "gen_ms", "drv_batch", "t_mono"])
if os.environ.get("B2D_TID_FILE"):
    with open(os.environ["B2D_TID_FILE"], "w") as tf: tf.write(f"{threading.get_native_id()}\n")
print(f"[batch_server] ready sock={SOCK} eos={eos}", flush=True)

@torch.no_grad()
def prefill(di):
    di = todev(di, dev)
    ad = m.adaptors(di, inference=True)
    ad = m.vision_model.image_encoder.replace_placeholder_tokens(adaptor_dict=ad, pixel_values=di.camera_images,
        placeholder_values=di.prompt_inference.placeholder_values, wp_encoder=m.wp_encoder)
    drv = m.adaptors.driving(di)["inputs"][0:1]
    return ad["language_inputs"][0:1], ad["language_inputs_mask"][0:1], drv

@torch.no_grad()
def step(rows):
    B = len(rows); L = max(r["emb"].shape[1] for r in rows)
    if B == 1:
        r = rows[0]; feats, _ = lm.forward(embeddings=r["emb"], attention_mask=r["mask"], position_ids=None)
    else:
        D = rows[0]["emb"].shape[2]
        emb = torch.zeros(B, L, D, dtype=rows[0]["emb"].dtype, device=dev); mask = torch.zeros(B, L, dtype=rows[0]["mask"].dtype, device=dev)
        for i, r in enumerate(rows):
            l = r["emb"].shape[1]; emb[i, L - l:] = r["emb"][0]; mask[i, L - l:] = r["mask"][0]
        off = torch.tensor([L - r["emb"].shape[1] for r in rows], device=dev)
        pos = (torch.arange(L, device=dev)[None] - off[:, None]).clamp(min=0)
        feats, _ = lm.forward(embeddings=emb, attention_mask=mask, position_ids=pos)
    nxt = F.linear(feats[:, -1], W).argmax(-1)
    x = F.embedding(nxt.unsqueeze(1), E)
    for i, r in enumerate(rows):
        r["emb"] = torch.cat([r["emb"], x[i:i + 1]], 1)
        r["mask"] = torch.cat([r["mask"], torch.ones(1, 1, device=dev, dtype=r["mask"].dtype)], 1)
    return nxt.tolist()

@torch.no_grad()
def drive(done):
    B = len(done); nd = done[0]["drv"].shape[1]
    seqs = [torch.cat([r["emb"][0], r["drv"][0]], 0) for r in done]
    if B == 1: feats, logits = lm.forward(seqs[0][None])  # same call as the original (no mask)
    else:
        L2 = max(s.shape[0] for s in seqs); D = seqs[0].shape[1]
        x = torch.zeros(B, L2, D, dtype=seqs[0].dtype, device=dev)
        for i, s in enumerate(seqs): x[i, L2 - s.shape[0]:] = s
        off = torch.tensor([L2 - s.shape[0] for s in seqs], device=dev)
        ar = torch.arange(L2, device=dev)[None]
        feats, logits = lm.forward(embeddings=x, attention_mask=(ar >= off[:, None]).to(done[0]["mask"].dtype),
                                   position_ids=(ar - off[:, None]).clamp(min=0))
    pred = m.adaptors.driving.get_predictions(feats[:, -nd:], logits[:, -nd:])
    wps, rt = pred.get("speed_wps"), pred.get("route")
    for i, r in enumerate(done):
        lang = m.tokenizer.batch_decode([r["toks"]], skip_special_tokens=True)
        out = (None if wps is None else wps[i:i + 1].float().cpu(), None if rt is None else rt[i:i + 1].float().cpu(), lang,
               dict(gen_ms=(r["t_done"] - r["t_join"]) * 1000, toks=r["toks"], in_len=r["in_len"], batch_max=r["bmax"], drv_batch=B))
        try: r["conn"].send_bytes(pickle.dumps(out))
        except (BrokenPipeError, EOFError, OSError): pass
        w.writerow([round(time.time(), 3), "done", r["bmax"], r["in_len"], len(r["toks"]), round(out[3]["gen_ms"], 1), B, round(time.monotonic(), 4)])
    f.flush()

active, waiting = [], set()
while True:
    with lock: cs = [c for c in conns if c not in waiting]
    ready = wait(cs, timeout=0 if active else 0.05) if cs else ([] if active else (time.sleep(0.01) or []))
    for c in ready:
        try: di = pickle.loads(c.recv_bytes())
        except (EOFError, OSError):
            with lock: conns.remove(c)
            continue
        t_p = time.perf_counter()
        try: emb, mask, drv = prefill(di); torch.cuda.synchronize()
        except Exception:
            traceback.print_exc(); print("[batch_server] prefill failed; dropping this client", flush=True)
            with lock: conns.remove(c)
            c.close(); continue
        w.writerow([round(time.time(), 3), "prefill", len(active), emb.shape[1], "", round((time.perf_counter() - t_p) * 1000, 2), "", round(time.monotonic(), 4)])
        active.append(dict(conn=c, emb=emb, mask=mask, drv=drv, toks=[], in_len=emb.shape[1], t_join=time.perf_counter(), bmax=0))
        waiting.add(c)
    if not active: continue
    nb = len(active)
    for r in active: r["bmax"] = max(r["bmax"], nb)
    t_s = time.perf_counter(); nxt = step(active)  # .tolist() inside step already waits for the GPU
    w.writerow([round(time.time(), 3), "step", nb, max(r["emb"].shape[1] for r in active) - 1, "", round((time.perf_counter() - t_s) * 1000, 2), "", round(time.monotonic(), 4)])
    keep, done = [], []
    for r, t in zip(active, nxt):
        r["toks"].append(t)
        if t == eos or len(r["toks"]) >= 100: r["t_done"] = time.perf_counter(); done.append(r)
        else: keep.append(r)
    active = keep
    if done:
        drive(done)
        for r in done: waiting.discard(r["conn"])
