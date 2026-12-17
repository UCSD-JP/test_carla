"""Second patch set on the overlay COPY of sglang 0.5.8.post1, applied after patch_sglang.py (jp 12-01, Codex review 1).
  P3b replaces P3: in a prefill result the hidden-state rows of every request are located by the extend lengths of all
      requests of the batch (the stock code advances the offset only for requests that asked for hidden states, so a
      driving forward batched with a generation prefill got another request's rows); SGL_HS_LAST_N=N keeps the last N rows.
      Used with chunked prefill off (sgl_engine.py), so a prefill holds whole prompts.
  P4  model_runner: input_embeds are cast to the model dtype instead of always bfloat16 (float32 parity check).
usage: patch_sglang_v2.py <copied sglang package dir>"""
import sys, os

ROOT = sys.argv[1]
assert "/venvs/" in ROOT, "refusing to patch outside a venv copy"

def patch(rel, pairs):
    p = os.path.join(ROOT, rel); s = open(p).read()
    for old, new in pairs:
        n = s.count(old)
        if n != 1: sys.exit(f"{rel}: expected 1 match, found {n}: {old[:60]!r}")
        s = s.replace(old, new)
    open(p, "w").write(s); print("patched", rel)

patch("srt/managers/scheduler_output_processor_mixin.py", [(
"""            hidden_state_offset = 0

            # Check finish conditions""",
"""            hidden_state_offset = 0
            _hs_start, _acc = [], 0  # simlingo patch P3b: row offset of every request in this extend batch
            for _r in batch.reqs:
                _hs_start.append(_acc); _acc += _r.extend_input_len

            # Check finish conditions"""), (
"""                        _hs = logits_output.hidden_states[
                            hidden_state_offset : (
                                hidden_state_offset := hidden_state_offset
                                + len(req.origin_input_ids)
                            )
                        ]
                        _n = int(os.environ.get("SGL_HS_LAST_N", "0"))  # simlingo patch P3""",
"""                        _hs = logits_output.hidden_states[
                            _hs_start[i] : _hs_start[i] + req.extend_input_len
                        ]  # simlingo patch P3b
                        _n = int(os.environ.get("SGL_HS_LAST_N", "0"))  # simlingo patch P3""")])

patch("srt/model_executor/model_runner.py", [(
"""            kwargs["input_embeds"] = forward_batch.input_embeds.bfloat16()""",
"""            kwargs["input_embeds"] = forward_batch.input_embeds.to(self.model_config.dtype)  # simlingo patch P4""")])
