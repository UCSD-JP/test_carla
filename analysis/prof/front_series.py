"""front_series.py RUN_DIR : per-minute request rate summed over all fronts (server*.csv), plus busy share per front.
Reports medians over minutes in [T0, T1] s from the first request (default 300-1800), the steady part before workers finish."""
import csv, glob, sys, statistics as st
d = sys.argv[1]; T0 = float(sys.argv[2]) if len(sys.argv) > 2 else 300; T1 = float(sys.argv[3]) if len(sys.argv) > 3 else 1800
f = lambda r, k: float(r[k]) if r.get(k) not in ("", None) else 0.0
files = sorted(glob.glob(d + "/*/srv_g*/server*.csv")); data = {}
for p in files:
    try: data[p] = list(csv.DictReader(open(p)))
    except Exception: pass
data = {p: r for p, r in data.items() if r}
tmin = min(float(r[0]["t"]) for r in data.values())
nb = int((T1 - T0) // 60); req = [0] * nb; busy = {p: [0.0] * nb for p in data}; pre_all = []; eng_all = []; bat = []
for p, rows in data.items():
    for r in rows:
        b = int((float(r["t"]) - tmin - T0) // 60)
        if not 0 <= b < nb: continue
        if r["event"] == "prefill":
            req[b] += 1; pre_all.append(f(r, "pre_ms")); busy[p][b] += f(r,"recv_ms")+f(r,"unpk_ms")+f(r,"pre_ms")+f(r,"esend_ms")
        elif r["event"] == "done":
            eng_all.append(f(r, "eng_ms")); bat.append(int(r["batch"])); busy[p][b] += f(r,"heads_ms")+f(r,"reply_ms")+f(r,"erecv_ms")
print("%s fronts=%d window=%d-%d s  req/s median %.1f (min %.1f max %.1f)  pre_ms med %.1f  eng_ms med %.1f  inflight med %d" % (
    d.rstrip("/").split("/")[-1], len(data), T0, T1, st.median(req)/60, min(req)/60, max(req)/60, st.median(pre_all), st.median(eng_all), st.median(bat)))
for p in data:
    print("   %-28s busy%% median %.0f max %.0f" % ("/".join(p.split("/")[-2:]), st.median(busy[p])/600, max(busy[p])/600))
