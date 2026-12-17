"""Wrapper around the unmodified SimLingo agent (jp 11-20): commentary generation with a KV cache.
B2D_USE_COT (1/0) sets use_cot. B2D_KV_CHECK=N: for the first N model calls, also run the original
greedy_sample on the same input and log whether the generated tokens match (correctness check, verify once).
Per call, logs generated tokens and generation time to B2D_GEN_CSV."""
import os, time, csv, torch
import torch.nn.functional as F
from team_code.agent_simlingo import LingoAgent

def get_entry_point():
    return "KvProbeAgent"

def make_cached_greedy(lm):
    @torch.no_grad()
    def cached_greedy(input_embeds, inputs_mask=None, max_new_tokens=100, temperature=0.0, top_k=None, top_p=None,
                      eos_token_id=None, cache_offset=0, input_embed_matrix=None, logit_matrix=None,
                      restrict_tokens=None, attention_mask=None, position_ids=None):
        assert input_embeds.size(0) == 1 and position_ids is None
        out = lm.model(inputs_embeds=input_embeds, attention_mask=attention_mask, use_cache=True,
                       output_hidden_states=True, return_dict=True)
        past = out.past_key_values; last = out.hidden_states[-1][:, -1]
        toks = []
        for i in range(max_new_tokens):
            logits = F.linear(last, logit_matrix)
            nxt = lm.sample_categorical(logits, temperature=temperature, top_k=top_k, top_p=top_p, restrict_tokens=restrict_tokens)
            x = F.embedding(nxt.unsqueeze(1), input_embed_matrix)
            input_embeds = torch.cat([input_embeds, x], dim=1)
            attention_mask = torch.cat([attention_mask, torch.ones((1, 1), device=input_embeds.device)], dim=1)
            toks.append(nxt)
            if eos_token_id is not None and int(nxt[0]) == eos_token_id:
                break
            if i + 1 < max_new_tokens:
                out = lm.model(inputs_embeds=x, attention_mask=attention_mask, past_key_values=past, use_cache=True,
                               output_hidden_states=True, return_dict=True)
                past = out.past_key_values; last = out.hidden_states[-1][:, -1]
        return torch.stack(toks, dim=1), input_embeds
    return cached_greedy

class KvProbeAgent(LingoAgent):
    def setup(self, path_to_conf_file, route_index=None):
        super().setup(path_to_conf_file, route_index)
        self.config.use_cot = os.environ.get("B2D_USE_COT", "1") == "1"
        lm = self.model.language_model
        orig, cached = lm.greedy_sample, make_cached_greedy(lm)
        nchk = [int(os.environ.get("B2D_KV_CHECK", "0"))]
        f = open(os.environ["B2D_GEN_CSV"], "a", newline=""); w = csv.writer(f)
        if f.tell() == 0: w.writerow(["route_index", "step", "use_cot", "kv", "gen_tokens", "gen_ms", "check"])
        agent = self
        def timed(*a, **k):
            chk = ""
            if nchk[0] > 0:
                nchk[0] -= 1
                ref = orig(*a, **k)[0]
            torch.cuda.synchronize(); t = time.perf_counter()
            out = cached(*a, **k)
            torch.cuda.synchronize(); ms = (time.perf_counter() - t) * 1000
            if chk == "" and 'ref' in locals():
                chk = "match" if (ref.shape == out[0].shape and torch.equal(ref, out[0])) else f"DIFF ref{tuple(ref.shape)} kv{tuple(out[0].shape)}"
            w.writerow([route_index, agent.step, int(agent.config.use_cot), 1, int(out[0].shape[1]), round(ms, 2), chk]); f.flush()
            return out
        lm.greedy_sample = timed
