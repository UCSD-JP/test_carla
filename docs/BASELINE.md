# Baseline runs

## The workload

- Bench2Drive 220 routes, in one fixed shuffled order (`queue220/queue.xml`, seed `b2d-queue-1213`; 104 of the 220 routes are
  in Town12, 47 in Town13). All workers of a run take routes from this one shared queue, so a faster worker drives more routes.
- CARLA 0.9.15 (our patched binary, under gdb), synchronous mode, 20 simulated ticks per second, one front camera per
  worker for SimLingo (1024 by 512 pixels in its config).
- Policy: SimLingo. The evaluator process does image preprocessing and sends each tick's input to a policy server on a GPU
  (front: vision encoder, adaptors, driving heads; engine: SGLang with the LoRA-merged Qwen2-0.5B). Commentary generation is
  off (`B2D_NO_LANG=fixed`: the engine appends the 4 tokens the official "off" setting generates).
- Crash rule: a route on which CARLA dies twice counts as score 0; a CARLA death at start-up is restarted (at most 3 times per worker).

## Two kinds of run

| Kind | What it runs | Result | Time |
|---|---|---|---|
| `cut` | the queue, stopped 660 s after the last worker launch | ticks/s in the interval where every worker has started and none has ended (`run/cut_sum.py`) | 25–35 min (gated start-up of 16–24 workers takes 9–22 min, then 660 s, then teardown) |
| `full` | the queue to its end | makespan (first launch → last route cleanup), Driving Score | about 2–3.5 h at 24 workers; `go_template.sh` stops it `QFULL` s (default 13,500) after the last launch |

A cut run ends with `status=FAILED_TIMEOUT` in `driver.log`; that is by design. Its ticks/s is a system-level number: the
interval contains route loads, and the routes each worker happens to drive differ between runs.

## Running the same routes in 4(P+R) and 2P2R with the same worker count

```
WS='YYYY-MM-DD HH:MM' WE='YYYY-MM-DD HH:MM' DAY=<result day> \
  bash run/go_template.sh first c24:0:C:24:cut d24:0:D:24:cut
```

`WS` / `WE` are the reserved window (Pacific time). The driver starts nothing new after `WE` − 40 min and kills everything at
`WE` − 15 min. It refuses to start when another GPU process is present or the CPU governor is not the expected one
(`EXPECT_GOV=schedutil`). Each SPEC is one `cbat_w3.sh` call; results go to `results/<DAY>/<name>/<L><K>_E2/`.
`go_template.sh` has not run on a GPU in this form; the dated `go_12*.sh` launchers next to it are the ones behind the numbers below.

Summaries (standard library, read-only):

```
python3 run/cut_sum.py results/<DAY>/<name>/<L><K>_E2            # cut run: ticks/s, per-tick medians
python3 sgl/scripts/q_summary.py results/<DAY>/<name>/<L><K>_E2  # full run: q_routes.tsv, q_run.json (makespan)
python3 analysis/q_scores_1216.py <run> [<reference run>]        # full run: Driving Score, per-route comparison
```

## Reference numbers (each cell is one run unless stated)

Full 220 routes, 24 workers, commentary off, 2026-12-16:

| Layout | Makespan | All 24 workers ticking after | ticks/s while all tick |
|---|---|---|---|
| 4(P+R)-24 | 7,242 s | 853 s | 27.77 |
| 1P3R-24 | 8,419 s (+16 %) | 1,095 s | 25.19 |
| 2P2R-24 | 11,813 s (+63 %) | 1,325 s | 17.78 |

Per tick, median ms (frame wait = time the evaluator waits for the camera frame after the world tick; policy call = evaluator's
whole policy step including its own preprocessing):

| Run | Frame wait | Policy call | Tick total |
|---|---|---|---|
| one worker alone | ≈ 50 | ≈ 155 | ≈ 250 |
| 2P2R-24 | 948 | 165 | 1,184 |
| 1P3R-24 | 485 | 203 | 775 |
| 4(P+R)-24 | 250 | 400 | 738 |

Inside the policy call, median ms:

| Run | Evaluator preprocessing | Send | Wait for reply | Engine batch size |
|---|---|---|---|---|
| one worker | 72 | 3 | 71–75 | 1 |
| 2P2R-24 | 70 | 3 | 79 | 1 |
| 1P3R-24 | 73 | 9 | 103 | 3 |
| 4(P+R)-24 | 70 | 28 | 248 | 3 |

GPU busy share and power while all workers tick (idle 72–74 W): render-only GPUs 99–100 % at 108–111 W in 1P3R and 2P2R;
policy-only GPU 40 % (1P3R), 12–14 % (2P2R); shared GPUs in 4(P+R) 94–97 % at 126–131 W.

Cut runs of 2026-12-17 (the spectator-viewport switch and the engine thread limit) are in the results page Jinpyo shares
separately; the launchers are `run/go_1217n.sh` and `run/go_1217o.sh`.
