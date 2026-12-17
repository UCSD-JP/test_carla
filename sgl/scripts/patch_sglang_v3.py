"""Third patch set on the overlay COPY of sglang 0.5.8.post1, after patch_sglang_v2.py (jp 12-01).
The overlap scheduler may change req.extend_input_len before a prefill result is processed (SGLang's own note in
scheduler.py), so P3b must not read it then:
  P5  scheduler: the per-request extend lengths are snapshot at run time for every batch (stock: only with logprobs)
  P3c P3b uses that snapshot (falls back to req.extend_input_len only when it is missing)
usage: patch_sglang_v3.py <copied sglang package dir>"""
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

patch("srt/managers/scheduler.py", [(
"""            else:
                batch_result.extend_input_len_per_req = None
                batch_result.extend_logprob_start_len_per_req = None""",
"""            else:
                batch_result.extend_input_len_per_req = [
                    req.extend_input_len for req in batch.reqs
                ]  # simlingo patch P5: hidden-state rows (P3c)
                batch_result.extend_logprob_start_len_per_req = None""")])

patch("srt/managers/scheduler_output_processor_mixin.py", [(
"""            _hs_start, _acc = [], 0  # simlingo patch P3b: row offset of every request in this extend batch
            for _r in batch.reqs:
                _hs_start.append(_acc); _acc += _r.extend_input_len""",
"""            _hs_len = (list(extend_input_len_per_req) if extend_input_len_per_req is not None
                       else [_r.extend_input_len for _r in batch.reqs])  # simlingo patch P3c: run-time snapshot (P5)
            _hs_start, _acc = [], 0  # simlingo patch P3b: row offset of every request in this extend batch
            for _l in _hs_len:
                _hs_start.append(_acc); _acc += _l"""), (
"""                            _hs_start[i] : _hs_start[i] + req.extend_input_len
                        ]  # simlingo patch P3b""",
"""                            _hs_start[i] : _hs_start[i] + _hs_len[i]
                        ]  # simlingo patch P3b/P3c""")])
