"""Wrapper around the unmodified SimLingo agent for the A-B-A host-interference test (jp 11-20). Default eval path (use_cot=1).
Per model call logs to B2D_GEN_CSV: generated tokens, CRC of the token ids, LM input length, CRC of the camera images that frame,
generation ms. No extra GPU sync inside the loop (the token copy happens after the loop has already synced on EOS).
B2D_TORCH_THREADS=N sets torch intra/inter-op threads (thread-pool condition).
v2 (jp 11-24): logs the model mode (shipped = no eval(), unless B2D_MODEL_MODE=eval) to stdout and B2D_MODE_LOG.
v3 (jp 11-25): gen.csv adds call start / end of greedy_sample in monotonic and realtime seconds; the thread that makes
the first model call writes its id to B2D_TID_FILE (the driver attaches per-second perf to it)."""
import os, time, csv, zlib, threading, torch
import numpy as np
from team_code.agent_simlingo import LingoAgent
from model_mode import apply_mode, log_mode

def get_entry_point():
    return "AbProbeAgent"

class AbProbeAgent(LingoAgent):
    def setup(self, path_to_conf_file, route_index=None):
        n = os.environ.get("B2D_TORCH_THREADS")
        if n:
            torch.set_num_threads(int(n))
            try: torch.set_num_interop_threads(int(n))
            except RuntimeError as e: print("[ab_probe] interop threads not set:", e)
        super().setup(path_to_conf_file, route_index)
        print(f"[ab_probe] torch threads intra={torch.get_num_threads()} interop={torch.get_num_interop_threads()} "
              f"OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')}", flush=True)
        apply_mode(self.model); log_mode(self.model, "ab_probe", os.environ.get("B2D_MODE_LOG"))
        lm = self.model.language_model; orig = lm.greedy_sample
        f = open(os.environ["B2D_GEN_CSV"], "a", newline=""); w = csv.writer(f)
        if f.tell() == 0: w.writerow(["route_index", "step", "gen_tokens", "tok_crc", "in_len", "img_crc", "gen_ms", "t0_mono", "t1_mono", "t0_real", "t1_real"])
        agent = self; self._img_crc = 0; tidf = [os.environ.get("B2D_TID_FILE")]
        def timed(*a, **k):
            emb = a[0] if a else k.get("input_embeds")
            if tidf[0]:
                with open(tidf[0], "w") as tf: tf.write(f"{threading.get_native_id()}\n")
                tidf[0] = None
            t0m, t0r = time.monotonic(), time.time()
            t = time.perf_counter(); out = orig(*a, **k); ms = (time.perf_counter() - t) * 1000
            t1m, t1r = time.monotonic(), time.time()
            toks = out[0][0].tolist()
            w.writerow([route_index, agent.step, len(toks), zlib.crc32(np.asarray(toks, dtype=np.int64).tobytes()),
                        int(emb.shape[1]), agent._img_crc, round(ms, 2), round(t0m, 4), round(t1m, 4), round(t0r, 4), round(t1r, 4)]); f.flush()
            return out
        lm.greedy_sample = timed

    def run_step(self, input_data, timestamp, sensors=None):
        c = 0
        for k in sorted(input_data):
            v = input_data[k][1] if isinstance(input_data[k], tuple) else None
            if isinstance(v, np.ndarray) and v.ndim == 3: c = zlib.crc32(v.tobytes(), c)
        self._img_crc = c
        return super().run_step(input_data, timestamp, sensors)
