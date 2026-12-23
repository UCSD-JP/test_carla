import csv, sys
rows = list(csv.DictReader(open(sys.argv[1]))); W = float(sys.argv[2]) if len(sys.argv) > 2 else 60
t1 = float(rows[-1]["t"]); t0 = t1 - W
f = lambda r, k: float(r[k]) if r.get(k) not in ("", None) else 0.0
pre = [r for r in rows if r["event"] == "prefill" and float(r["t"]) >= t0]; don = [r for r in rows if r["event"] == "done" and float(r["t"]) >= t0]
busy = sum(f(r,"recv_ms")+f(r,"unpk_ms")+f(r,"pre_ms")+f(r,"esend_ms") for r in pre) + sum(f(r,"heads_ms")+f(r,"reply_ms")+f(r,"erecv_ms") for r in don)
srt = lambda xs: sorted(xs)[len(xs)//2] if xs else 0
print("last %.0f s: %d requests (%.1f/s), front busy %.0f %%, median pre_ms %.1f, median eng_ms %.1f, median queue_ms %.1f, median inflight %s" % (
  W, len(pre), len(pre)/W, busy/W/10, srt([f(r,"pre_ms") for r in pre]), srt([f(r,"eng_ms") for r in don]), srt([f(r,"queue_ms") for r in don]), srt([int(r["batch"]) for r in don])))
