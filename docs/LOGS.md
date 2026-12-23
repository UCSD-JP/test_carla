# What a run already logs

Run directory: `results/<day>/<tag>/<L><K>_E2/`. One sub-directory per worker (`victim`, `int_1` … `int_<K-1>`; a restarted
worker's earlier attempt is kept as `<worker>_crash<n>`), one per policy server (`srv_g<gpu>`).
All `t`, `t_end`, `*_real` columns are Unix epoch seconds of the same host; `*_mono` are CLOCK_MONOTONIC of the same host.

## Against the logging list

| Wanted | Where it is today |
|---|---|
| Timestamp, route ID, tick number per tick | `<worker>/ticks.csv`: `route, tick, t_end` + ms columns `world_tick, carla_tick, sensor_wait, run_step, agent_total, apply_control, tree_tick, spectator, total` |
| Worker ID, GPU assignment | directory name; `mk_workers.tsv` (`render_gpu`); first line of `<worker>/phases.jsonl` (`server_spawn`: CARLA GPU, port, command); policy server GPU = `srv_g<gpu>` whose `server.csv` holds the worker's `rid`. In queue runs take route outcomes from `q_routes.tsv` and `q_run.json`, not from the route fields of `mk_workers.tsv` |
| Distance along the route | **not logged** |
| Sensor wait, total tick duration | `ticks.csv` (`sensor_wait`, `total`) |
| GPU rendering time | **not logged**; `sensor_wait` (world tick → camera frame in the evaluator) is the only proxy |
| Policy request / response timestamps | `<worker>/gen.csv`: `t0_real, t1_real, t0_mono, t1_mono, rtt_ms`, key `rid` = `<evaluator pid>-<route load>-<step>`; client-side segments of the same `rid` in `<worker>/seg.csv` (`seg, wall_ms, tcpu_ms`) |
| Server queue time, batch size (see the three definitions below the table) | `srv_g<g>/server.csv`, two rows per request (`prefill`, `done`) with the same `rid`: `t_rx, queue_ms, batch, recv_ms, unpk_ms, pre_ms, esend_ms, eng_ms, drv_ms, heads_ms, reply_ms`; engine side `srv_g<g>/engine.csv` (`rid` = `erid` of `server.csv`; `inflight`, `gen_ms`, `drv_ms`) |
| GPU execution time of the policy | **not separated**: `pre_ms` (vision + adaptors + copy to host), `eng_ms`, `heads_ms` are wall times of stages that include host work and waiting for the GPU |
| Launch time, map load start / end, first tick | `launch_start.txt` (run start), `gate.tsv` (launch time of each worker and what released it), `<worker>/t_launch`, `<worker>/phases.jsonl` (one line per phase with epoch `t`: `start_rpc_ok`, `connect_ok`, `queue_claim`, `route_start`, `town_loaded`, `route_scenario_built`, `agent_setup`, `sensors_setup`, `drive_end`, `route_cleanup`), first row of `ticks.csv`; per-worker totals in `mk_workers.tsv`, per-route in `q_routes.tsv` |
| Time since the previous launch | difference of consecutive `gate.tsv` rows |
| CPU utilization | `samp/machine.csv` (host idle %, 1 s), `samp/procs.csv` (per process CPU seconds, run-queue delay, threads; mainly CARLA and evaluator processes), `samp/carla_threads.csv`, `srv_pidstat.txt` (policy front and engine processes) |
| GPU utilization, memory | `dmon.txt` (`nvidia-smi dmon`, 1 s: busy %, power), `samp/gpu.csv` (busy %, memory, 1 s), `gpuq.csv` (clock, power, temperature) |

Three columns of `server.csv` are narrower than their names suggest (code: `sgl/scripts/simlingo_sgl_front_v2.py`):

- `queue_ms` = from the front sending a request to the engine process reading it. Waiting inside the SGLang scheduler is not
  in it; that part is inside `gen_ms` of the `done` row.
- `batch` = number of requests in flight in the front when this one was submitted. It is not the batch size of a GPU forward pass.
- `eng_ms` = wall time from the front sending to the engine until the reply is read (not GPU execution time).

Joining a tick to its policy call: by time (`gen.csv` `t0_real … t1_real` lies inside the tick interval
`t_end − total/1000 … t_end`); `gen.csv` `step` restarts at every route load (`load` column), so check `load` and `rid` too.

## Profiling runs (12-20, `run/prof_f.sh`)

These add, per run, under `prof/`: nsys reports of the GPU-2 policy engine and front (CUDA + NVTX ranges with `B2D_NVTX=1`:
front `f_recv`, `f_prefill`, `f_esend`, `f_erecv`, `f_heads`, `f_reply`; engine `e_req rid=N`, `e_drv rid=N`; scheduler
`b2d <MODE> bs=<n>` per forward batch) and of one CARLA (Vulkan + OS runtime), each with 10 kHz GPU metrics of its GPU;
perf data of one policy process and one CARLA; `pidstat_t.txt` (policy server threads). py-spy: `srv_g<g>/spy_engine.txt`,
`<worker>/spy_client.txt`. Analysis scripts: `analysis/prof/`. The NVTX ranges and GPU metrics partly close gaps 2 and 3
below for profiled runs (kernel time per front stage, GPU state per 100 µs), not for normal runs.

## Gaps, in the order we would close them

1. Distance along the route: the evaluator has the ego transform and the route at every tick; one more column in the per-tick
   timer that `run/tools/patch_inst.py` adds to `scenario_manager.py`.
2. GPU time vs waiting inside the policy stages: CUDA event timing around the front's stages, or the engine's own step timing.
3. Per-tick render time on the GPU: nothing in CARLA exposes it per client today; open.

## What the existing runs already say about the three questions

**Policy call about twice as long in 4(P+R).** 400 ms vs 165 ms at 24 workers (12-16 full runs). The evaluator-side
preprocessing is the same (70 ms); the difference is the wait for the reply (248 vs 79 ms) and the send (28 vs 3 ms). Batch
size differs (3 vs 1), so batch size has to be held or matched in the comparison. One more observation, from cut runs of
12-17 at 16 workers: switching the spectator viewport off (less render work on the same GPU) shortened the front's `pre_ms`
from 48.2 to 30.5 ms and the engine time from 97.7 to 79.3 ms at unchanged batch size (1.84 → 1.78). That fits "rendering on the same
GPU lengthens the policy stages"; it is one pair of runs with different route mixes, not a confirmed cause.

**Route position and GPU demand.** Sensor wait depends strongly on the map (median ms in 1P3R-24 / 2P2R-24 / 4(P+R)-24:
Town12 688 / 1,290 / 407; Town13 447 / 963 / 232; Town02 183 / 372 / 137; Town11 134 / 231 / 66). Within a route we have not
looked, because distance is not logged.

**Launch spacing.** The runs since 12-16 do not launch every 12 s. They use a start gate (`GATED=1`): a worker starts when
the worker launched before it on the same render GPU has its sensors set up (or after 240 s), with 2 s at least between any
two launches; `gate.tsv` records each launch and its reason. `STAG=12` applies only with `GATED=0`. With the gate, 24 workers
were all ticking after 853 s (4(P+R)), 1,095 s (1P3R) and 1,325 s (2P2R); the start-up phase was 11–13 % of the full-run time.
Whether a new worker's map load slows the workers already driving can be read from `ticks.csv` against `phases.jsonl`
(`town_loaded` times); we have not done that analysis.
