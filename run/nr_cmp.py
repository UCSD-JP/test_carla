"""nr_cmp.py REC_A REC_B [REC_C] : compare the recorded first steps of one-worker SimLingo runs (B2D_REC_DIR of
simlingo_batch_client_v4.py: per step the sensor input and the control). Reads only. For every pair of recordings and for the
steps both have: camera image mean absolute difference (of 255) and share of values that differ by more than 8, plus the
control (steer, throttle, brake) difference. The runs are closed-loop, so after the first steps the ego state itself differs
between two runs; the first steps (ego standing at the route start) are the ones that compare the renderer."""
import sys, os, glob, pickle, itertools
import numpy as np
class _Stub:   # stands in for classes of modules that are not importable here (the record also holds agent objects)
    def __init__(self, *a, **k): pass
    def __setstate__(self, s): self.__dict__["state"] = s
class _U(pickle.Unpickler):
    def find_class(self, mod, name):
        try: return super().find_class(mod, name)
        except Exception: return _Stub
def load(d):
    out = {}
    for f in sorted(glob.glob(d + "/step_*.pkl")):
        r = _U(open(f, "rb")).load(); img = None
        for k in sorted(r["input_data"]):
            v = r["input_data"][k]; v = v[1] if isinstance(v, tuple) else None
            if isinstance(v, np.ndarray) and v.ndim == 3 and img is None: img = v[:, :, :3].astype(np.int16)
        out[r["step"]] = (img, r.get("control"), {k: (v[1] if isinstance(v, tuple) else v) for k, v in r["input_data"].items() if not (isinstance(v, tuple) and isinstance(v[1], np.ndarray) and v[1].ndim == 3)})
    return out
R = {os.path.basename(os.path.dirname(d.rstrip("/"))): load(d) for d in sys.argv[1:]}
for n, r in R.items():
    s = sorted(r); i0 = r[s[0]][0]
    print("%s: %d steps (%d..%d), image %s mean %.1f; other inputs at the first step: %s" % (n, len(s), s[0], s[-1], i0.shape, i0.mean(), {k: (np.round(np.asarray(v, dtype=float), 3).tolist() if isinstance(v, (np.ndarray, list, tuple, float, int)) else str(v)[:60]) for k, v in r[s[0]][2].items()}))
for a, b in itertools.combinations(R, 2):
    print("\n%s vs %s: step | image mean abs diff | share of values differing by more than 8 (%%) | control a | control b" % (a, b))
    common = sorted(set(R[a]) & set(R[b])); rows = []
    for s in common:
        ia, ca, _ = R[a][s]; ib, cb, _ = R[b][s]; d = np.abs(ia - ib)
        rows.append((s, float(d.mean()), float((d > 8).mean() * 100), ca, cb))
    for r in rows:
        if r[0] <= 6 or r[0] % 20 == 0: print("  %3d | %6.3f | %5.2f | %s | %s" % (r[0], r[1], r[2], tuple(round(x, 3) for x in r[3]), tuple(round(x, 3) for x in r[4])))
    f = [r for r in rows if r[0] <= 10]
    if f: print("  steps 1-10: mean abs diff %.3f, share > 8 %.2f %%; all %d steps: mean abs diff %.3f; steps with the same control: %d of %d" % (
        sum(r[1] for r in f) / len(f), sum(r[2] for r in f) / len(f), len(rows), sum(r[1] for r in rows) / len(rows), sum(1 for r in rows if r[3] == r[4]), len(rows)))
