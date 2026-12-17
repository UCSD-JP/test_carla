"""Shared helpers (jp 11-24): report and set the SimLingo model mode, and set torch thread counts.
The official agent never calls model.eval(); peft LoRA (lora_dropout 0.1, inference_mode=False) then leaves its dropout
modules in training mode. Every condition of the 11-24 window runs in this shipped state unless B2D_MODEL_MODE=eval."""
import os, json, torch

def mode_info(m):
    drops = [mod for mod in m.modules() if isinstance(mod, torch.nn.Dropout) and mod.p > 0]
    return dict(model_training=m.training, dropout_modules=len(drops), dropout_active=sum(d.training for d in drops),
                dropout_p=sorted({d.p for d in drops}), torch_threads=torch.get_num_threads(),
                interop_threads=torch.get_num_interop_threads(), mode_env=os.environ.get("B2D_MODEL_MODE", "shipped"),
                cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))

def apply_mode(m):
    if os.environ.get("B2D_MODEL_MODE", "shipped") == "eval": m.eval()
    return m

def set_threads(tag):
    n = os.environ.get("B2D_TORCH_THREADS")
    if n:
        torch.set_num_threads(int(n))
        try: torch.set_num_interop_threads(int(n))
        except RuntimeError as e: print(f"[{tag}] interop threads not set:", e, flush=True)

def log_mode(m, tag, path=None):
    info = dict(tag=tag, **mode_info(m)); s = json.dumps(info)
    print(f"[{tag}] mode {s}", flush=True)
    if path:
        with open(path, "a") as f: f.write(s + "\n")
    return info
