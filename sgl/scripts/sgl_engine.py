"""SGLang engine process for SimLingo (jp 12-01). Runs in the overlay venv /data/users/jinpyo/venvs/sgl_simlingo
(sglang 0.5.8.post1 copy with the patches of patch_sglang.py). One process per GPU.
Holds the LoRA-merged Qwen2-0.5B (merge_lora.py) in an in-process sgl.Engine: continuous batching, paged KV cache and CUDA
graphs for decode as SGLang provides them. Radix (prefix) cache is off: SGLang requires it for input_embeds, because it fills
the token ids of such requests with a dummy id. Chunked prefill is off, so one prefill holds whole prompts (patch P3b).
Per request from a front (sgl_common.py message format):
  1. generate from the prompt embeddings, greedy, stop at EOS or 100 new tokens (as the batch server and greedy_sample)
  2. driving forward: [prompt embeddings, embeddings of the generated tokens incl. EOS, 30 driving queries], 1 new token,
     return the final (normed) hidden states of the last 30 positions (patch P3, SGL_HS_LAST_N=30)
Env: SGL_MEM (mem_fraction_static, default 0.2), SGL_DTYPE (bfloat16 | float32), SGL_ATTN (attention backend, default
SGLang's choice; float32 needs one that supports it, e.g. torch_native), SGL_NO_CUDA_GRAPH=1, SGL_LOG (log level, warning).
usage: sgl_engine.py MODEL_DIR SOCK LOG.csv"""
import os, sys, time, json, csv, asyncio, threading, traceback
import torch

def main():
    MODEL, SOCK, LOG = sys.argv[1:4]
    os.environ.setdefault("SGL_HS_LAST_N", "30")
    NQ = int(os.environ["SGL_HS_LAST_N"])
    NV = os.environ.get("B2D_NVTX") == "1"   # 12-20: NVTX start/end ranges per request (async, may overlap)
    RS = torch.cuda.nvtx.range_start if NV else (lambda *a: None); RE = torch.cuda.nvtx.range_end if NV else (lambda *a: None)
    import sglang as sgl
    from safetensors import safe_open
    from multiprocessing.connection import Listener
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    AUTH = b"b2d-sgl"
    from sgl_wire import wsend, wrecv  # tensors as raw bytes (fd-sharing pickles fail across the two envs)
    info = json.load(open(os.path.join(MODEL, "merge_info.json"))); EOS = info["eos"]
    dtype = os.environ.get("SGL_DTYPE", "bfloat16")
    kw = dict(model_path=MODEL, skip_tokenizer_init=True, disable_radix_cache=True, enable_return_hidden_states=True,
              mem_fraction_static=float(os.environ.get("SGL_MEM", "0.2")), dtype=dtype,
              log_level=os.environ.get("SGL_LOG", "warning"), chunked_prefill_size=-1)  # whole prompts per prefill (patch P3b)
    if os.environ.get("SGL_ATTN"): kw["attention_backend"] = os.environ["SGL_ATTN"]
    if os.environ.get("SGL_NO_CUDA_GRAPH") == "1": kw["disable_cuda_graph"] = True
    t0 = time.time(); eng = sgl.Engine(**kw)
    with safe_open(os.path.join(MODEL, "model.safetensors"), "pt") as f: E = f.get_tensor("model.embed_tokens.weight")
    E = E.float()  # CPU; the patched scheduler takes float tensors and the model runner casts to its dtype
    print(f"[sgl_engine] engine up in {time.time() - t0:.1f} s, kwargs {json.dumps(kw)}", flush=True)

    lf = open(LOG, "w", newline=""); w = csv.writer(lf); wl = threading.Lock()
    w.writerow(["rid", "t_recv", "gen_ms", "drv_ms", "prompt_len", "gen_tokens", "finish", "inflight", "ok"])
    inflight = [0]
    loop = eng.loop  # the engine's own loop (set at Engine init); its tokenizer manager binds to the running loop
    from sglang.srt.managers.io_struct import GenerateReqInput
    async def agen(x, sp, hs=False):  # Engine.async_generate has no input_embeds argument; build the request directly
        return await eng.tokenizer_manager.generate_request(
            GenerateReqInput(input_embeds=x, sampling_params=sp, return_hidden_states=hs), None).__anext__()

    async def handle(conn, clock, msg):
        rid = msg["rid"]; t_recv = time.monotonic(); inflight[0] += 1; n0 = inflight[0]
        out = dict(rid=rid, ok=False, t_recv=t_recv); r_req = RS("e_req rid=%d" % rid)
        try:
            emb, drv = msg["emb"].float(), msg["drv"].float()
            lang = msg.get("lang", True)
            if lang == "fixed":  # 12-15: the trained answer ("Waypoints:") + EOS without a generation request
                t_gen = time.monotonic(); ids = [int(i) for i in msg["ans"]] + [EOS]; fin = {"type": "fixed"}
            elif lang:
                o1 = await agen(emb, dict(temperature=0.0, max_new_tokens=100, stop_token_ids=[EOS]))
                t_gen = time.monotonic()
                ids = list(o1["output_ids"]); fin = o1["meta_info"].get("finish_reason") or {}
                if fin.get("type") == "stop" and (not ids or ids[-1] != EOS): ids.append(EOS)  # the driving forward sees EOS too
            else:  # 12-15 lang=False: driving forward on [prompt, driving queries]. Not an official or trained input (timing diagnosis only)
                t_gen = time.monotonic(); ids = []; fin = {"type": "nolang"}
            x = torch.cat([emb, E[torch.tensor(ids, dtype=torch.long)], drv], 0)
            r_drv = RS("e_drv rid=%d" % rid); o2 = await agen(x, dict(temperature=0.0, max_new_tokens=1), hs=True); RE(r_drv) if NV else None
            t_drv = time.monotonic()
            hs = torch.tensor(o2["meta_info"]["hidden_states"][0])
            if hs.dim() != 2 or hs.shape[0] != NQ or drv.shape[0] != NQ:
                raise RuntimeError(f"hidden states shape {tuple(hs.shape)}, queries {drv.shape[0]}, expected {NQ}")
            out.update(ok=True, ids=ids, feats=hs, t_gen=t_gen, t_drv=t_drv, finish=fin.get("type"))
        except Exception:
            out["err"] = traceback.format_exc(); print(out["err"], flush=True)
        inflight[0] -= 1
        with clock: wsend(conn, out)
        if NV: RE(r_req)
        with wl:
            w.writerow([rid, round(t_recv, 4), round((out.get("t_gen", t_recv) - t_recv) * 1e3, 2),
                        round((out.get("t_drv", t_recv) - out.get("t_gen", t_recv)) * 1e3, 2), msg["emb"].shape[0],
                        len(out.get("ids", [])), out.get("finish", ""), n0, int(out["ok"])]); lf.flush()

    def reader(conn):
        clock = threading.Lock()
        while True:
            try: msg = wrecv(conn)
            except (EOFError, OSError): print("[sgl_engine] a front disconnected", flush=True); return
            asyncio.run_coroutine_threadsafe(handle(conn, clock, msg), loop)

    if os.path.exists(SOCK): os.unlink(SOCK)
    lis = Listener(SOCK, family="AF_UNIX", authkey=AUTH)
    def acceptor():
        while True:
            try: c = lis.accept()
            except Exception as e: print("[sgl_engine] accept failed:", repr(e), flush=True); continue
            threading.Thread(target=reader, args=(c,), daemon=True).start()
    threading.Thread(target=acceptor, daemon=True).start()
    print(f"[sgl_engine] ready sock={SOCK} eos={EOS}", flush=True)
    loop.run_forever()

if __name__ == "__main__":
    main()
