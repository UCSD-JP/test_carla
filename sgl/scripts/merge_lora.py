"""Merge the SimLingo LoRA into its Qwen2-0.5B language model and save it as a plain HF checkpoint for SGLang (jp 12-01).
CPU only (CUDA_VISIBLE_DEVICES=""), run in the simlingo env with cwd $B/simlingo (the model code reads pretrained/ from cwd).
The merged model is the eval state: merging folds the LoRA weights in, and LoRA dropout no longer exists.
Also saves, for the SGLang server: the driving query embeddings (30 x hidden) and the reference vocab info.
Check (fp32): one random input through the unmerged model in eval() vs the merged model, max abs diff of the final hidden state;
the merged weights are then cast to bf16 (the shipped dtype). bf16 effects are checked on GPU with the recorded inputs.
With OUT_DIR_FP32, the float32 merged model is saved there too (float32 parity check in the engine).
usage: merge_lora.py CKPT OUT_DIR [OUT_DIR_FP32]"""
import os, sys, json
sys.modules["flash_attn"] = None  # CPU: InternVL remote code then falls back to eager attention (has_flash_attn = False)
import torch, hydra
from pathlib import Path
from omegaconf import OmegaConf
from transformers import AutoProcessor

CKPT, OUT = sys.argv[1:3]; OUT32 = sys.argv[3] if len(sys.argv) > 3 else None
os.makedirs(OUT, exist_ok=True)
cfg = OmegaConf.load(Path(CKPT).parent.parent.parent / '.hydra' / 'config.yaml')
cfg.model.vision_model.use_global_img = cfg.data_module.use_global_img
processor = AutoProcessor.from_pretrained(cfg.model.vision_model.variant, trust_remote_code=True)
tok = processor.tokenizer if 'tokenizer' in processor.__dict__ else processor
tok.add_special_tokens({'additional_special_tokens': ['<WAYPOINTS>', '<WAYPOINTS_DIFF>', '<ORG_WAYPOINTS_DIFF>', '<ORG_WAYPOINTS>',
                                                      '<WAYPOINT_LAST>', '<ROUTE>', '<ROUTE_DIFF>', '<TARGET_POINT>']})  # as the agent
torch.set_default_dtype(torch.bfloat16)
m = hydra.utils.instantiate(cfg.model, cfg_data_module=cfg.data_module, processor=processor,
                            cache_dir=f"pretrained/{cfg.model.vision_model.variant.split('/')[1]}", _recursive_=False)
torch.set_default_dtype(torch.float32)
print("load:", m.load_state_dict(torch.load(CKPT, map_location="cpu")), flush=True)
m.eval().float()  # merge in fp32, cast to bf16 only when saving
peft_lm = m.language_model.model
x = torch.randn(1, 64, m.language_model.hidden_size) * 0.02
with torch.no_grad():
    ref = peft_lm(inputs_embeds=x, output_hidden_states=True).hidden_states[-1]
merged = peft_lm.merge_and_unload()
with torch.no_grad():
    new = merged(inputs_embeds=x, output_hidden_states=True).hidden_states[-1]
diff = (ref - new).abs().max().item()
print(f"merge check (fp32): max abs diff of final hidden state {diff:.4g} (ref max {ref.abs().max().item():.3g})", flush=True)
merged._modules.pop("embed_tokens", None)  # alias SimLingo adds (llm.py: self.model.embed_tokens = base embed); not an HF weight
d = m.adaptors.driving
def save(model, out):
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True); tok.save_pretrained(out)
    torch.save(dict(order=list(d.order), sizes={k: d.sizes[k] for k in d.order},
                    queries={k: d.queries[k].detach().cpu() for k in d.order}), os.path.join(out, "driving_queries.pt"))
    info = dict(ckpt=CKPT, merge_max_abs_diff=diff, config_vocab=model.config.vocab_size,
                embed_rows=model.get_input_embeddings().weight.shape[0], tokenizer_len=len(tok),
                hidden=model.config.hidden_size, layers=model.config.num_hidden_layers, arch=model.config.architectures,
                torch_dtype=str(model.config.torch_dtype), eos=tok.eos_token_id)
    json.dump(info, open(os.path.join(out, "merge_info.json"), "w"), indent=1)
    print(out, json.dumps(info), flush=True)
if OUT32:
    merged.config.torch_dtype = torch.float32; save(merged, OUT32)
merged = merged.to(torch.bfloat16); merged.config.torch_dtype = torch.bfloat16
save(merged, OUT)
