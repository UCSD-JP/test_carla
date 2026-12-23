"""spy_split.py FILE... : client py-spy collapsed stacks -> share of samples by phase (policy call / CARLA tick / other)."""
import sys, collections
for fn in sys.argv[1:]:
    c = collections.Counter(); tot = 0
    for ln in open(fn):
        s, _, n = ln.rstrip().rpartition(" ")
        if not n.isdigit(): continue
        if not s.startswith("<module> (leaderboard/leaderboard_evaluator_q.py"): continue  # main thread only
        n = int(n); tot += n
        if "run_step (simlingo" in s:
            k = "policy:" + s.split(";")[-1].split(" (")[0]
        elif "tick" in s.lower() and "_tick_scenario" not in s.split(";")[-1]:
            k = "sim:" + s.split(";")[-1].split(" (")[0]
        else:
            k = "other:" + s.split(";")[-1].split(" (")[0]
        c[k] += n
    grp = collections.Counter()
    for k, v in c.items(): grp[k.split(":")[0]] += v
    print(fn.split("2026-12-20q/")[-1], "samples", tot, " ".join("%s=%.0f%%" % (k, 100*v/tot) for k, v in grp.most_common()))
    print("   top:", "; ".join("%s %.0f%%" % (k, 100*v/tot) for k, v in c.most_common(8)))
