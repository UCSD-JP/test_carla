"""Patch a COPY of sglang 0.5.8.post1 (never the installed package) for tensor input_embeds and last-N hidden states (jp 12-01).
Each replacement must match exactly once, or the script stops without writing that file.
usage: patch_sglang.py <copied sglang package dir>"""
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

# P1: a 2-D tensor is one request
patch("srt/managers/io_struct.py", [(
"""            if isinstance(self.input_embeds[0][0], float):
                self.is_single = True""",
"""            if (torch.is_tensor(self.input_embeds) and self.input_embeds.dim() == 2) or (
                not torch.is_tensor(self.input_embeds) and isinstance(self.input_embeds[0][0], float)
            ):  # simlingo patch P1: 2-D tensor = one request
                self.is_single = True""")])

# P2: concatenate tensors
patch("srt/managers/schedule_batch.py", [(
"""                input_embeds.extend(req.input_embeds)  # Use extend to avoid nesting""",
"""                if torch.is_tensor(req.input_embeds):  # simlingo patch P2
                    input_embeds.append(req.input_embeds)
                else:
                    input_embeds.extend(req.input_embeds)  # Use extend to avoid nesting"""), (
"""            torch.tensor(input_embeds).to(self.device, non_blocking=True)
            if input_embeds""",
"""            (torch.cat([e if torch.is_tensor(e) else torch.tensor([e]) for e in input_embeds]).float()
             if any(torch.is_tensor(e) for e in input_embeds) else torch.tensor(input_embeds)
             ).to(self.device, non_blocking=True)  # simlingo patch P2
            if input_embeds""")])

# P3: last N hidden states of a prefill
patch("srt/managers/scheduler_output_processor_mixin.py", [(
"""                        req.hidden_states.append(
                            logits_output.hidden_states[
                                hidden_state_offset : (
                                    hidden_state_offset := hidden_state_offset
                                    + len(req.origin_input_ids)
                                )
                            ]
                            .cpu()
                            .clone()
                            .tolist()""",
"""                        _hs = logits_output.hidden_states[
                            hidden_state_offset : (
                                hidden_state_offset := hidden_state_offset
                                + len(req.origin_input_ids)
                            )
                        ]
                        _n = int(os.environ.get("SGL_HS_LAST_N", "0"))  # simlingo patch P3
                        if _n > 0:
                            _hs = _hs[-_n:]
                        req.hidden_states.append(
                            _hs
                            .cpu()
                            .clone()
                            .tolist()""")])
s = open(os.path.join(ROOT, "srt/managers/scheduler_output_processor_mixin.py")).read()
if "\nimport os\n" not in s:
    open(os.path.join(ROOT, "srt/managers/scheduler_output_processor_mixin.py"), "w").write("import os\n" + s if not s.startswith("from __future__") else s.replace("from __future__ import annotations\n", "from __future__ import annotations\nimport os\n", 1))
    print("added import os")
