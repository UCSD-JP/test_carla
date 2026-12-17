"""Fourth patch on the overlay COPY of sglang 0.5.8.post1, after patch_sglang_v3.py (jp 12-01, Codex review 2):
  P3d no silent fallback: a prefill result without the run-time extend-length snapshot (P5) raises instead of reading
      req.extend_input_len, which the overlap scheduler may have changed.
usage: patch_sglang_v4.py <copied sglang package dir>"""
import sys, os

ROOT = sys.argv[1]
assert "/venvs/" in ROOT, "refusing to patch outside a venv copy"
p = os.path.join(ROOT, "srt/managers/scheduler_output_processor_mixin.py"); s = open(p).read()
old = """            _hs_len = (list(extend_input_len_per_req) if extend_input_len_per_req is not None
                       else [_r.extend_input_len for _r in batch.reqs])  # simlingo patch P3c: run-time snapshot (P5)"""
new = """            if extend_input_len_per_req is None:  # simlingo patch P3d
                raise RuntimeError("simlingo patch: extend length snapshot (P5) missing for a prefill result")
            _hs_len = list(extend_input_len_per_req)  # simlingo patch P3c: run-time snapshot (P5)"""
if s.count(old) != 1: sys.exit(f"expected 1 match, found {s.count(old)}")
open(p, "w").write(s.replace(old, new)); print("patched", p)
