"""Shared pieces of the SimLingo front for the SGLang engine (jp 12-01). Runs in the simlingo env (py3.8).
The front keeps the official SimLingo code for vision + adaptors + driving heads; the language model runs in the SGLang
engine process (sgl_engine.py, overlay venv) with the LoRA merged in, so the front model is always in eval() state.
prefill(): same calls as simlingo_batch_server_v3.py prefill(), then left-padding positions (mask 0) are dropped.
Engine messages (multiprocessing.connection, pickled CPU tensors):
  front -> engine  dict(rid, emb [L, D], drv [30, D])
  engine -> front  dict(rid, ok, ids, feats [30, D], t_recv, t_gen, t_drv, finish, err)"""
import os, sys, time, torch
from multiprocessing.connection import Client
from sgl_wire import wsend, wrecv  # engine messages: tensors as raw bytes

AUTH = b"b2d-sgl"

def todev(x, dev, fdt=None):
    if torch.is_tensor(x):
        x = x.to(dev, non_blocking=True)
        return x.to(fdt) if (fdt is not None and x.is_floating_point()) else x
    if isinstance(x, tuple) and hasattr(x, "_fields"): return type(x)(*[todev(v, dev, fdt) for v in x])
    if isinstance(x, (list, tuple)): return type(x)(todev(v, dev, fdt) for v in x)
    if isinstance(x, dict): return {k: todev(v, dev, fdt) for k, v in x.items()}
    return x

def no_flash(m):
    """switch FlashAttention modules to SDPA so the model runs in float32 (as run/tools/kv_replay.py)"""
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

def load_model(ckpt, fp32=False):
    from team_code.agent_simlingo import LingoAgent
    a = LingoAgent.__new__(LingoAgent); a.setup(ckpt + "+srv")
    m = a.model.eval(); changed = []
    if fp32: changed = no_flash(m); m.float()
    return a, m, a.device, (torch.float32 if fp32 else None), changed

@torch.no_grad()
def prefill(m, di, dev, fdt=None):
    di = todev(di, dev, fdt)
    ad = m.adaptors(di, inference=True)
    ad = m.vision_model.image_encoder.replace_placeholder_tokens(adaptor_dict=ad, pixel_values=di.camera_images,
        placeholder_values=di.prompt_inference.placeholder_values, wp_encoder=m.wp_encoder)
    drv = m.adaptors.driving(di)["inputs"][0]
    emb, mask = ad["language_inputs"][0], ad["language_inputs_mask"][0].bool()
    dropped = int((~mask).sum().item())
    if dropped: emb = emb[mask]
    return emb.cpu(), drv.cpu(), emb.shape[0], dropped

@torch.no_grad()
def heads(m, feats, dev):
    p = m.adaptors.driving.get_predictions(feats[None].to(dev, next(m.adaptors.driving.parameters()).dtype), None)
    wps, rt = p.get("speed_wps"), p.get("route")
    return (None if wps is None else wps.float().cpu()), (None if rt is None else rt.float().cpu())

def connect(sock, wait_s=900):
    t0 = time.time()
    while True:
        try: return Client(sock, family="AF_UNIX", authkey=AUTH)
        except (FileNotFoundError, ConnectionRefusedError):
            if time.time() - t0 > wait_s: raise
            time.sleep(1)
