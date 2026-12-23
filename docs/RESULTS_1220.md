# Profiling window 12-20: where the time goes at 24 workers

soyorin, 4 H200, window 2026-12-20 21:00 – 12-21 05:00 PST. SimLingo on the patched SGLang 0.5.8 policy server, commentary off
(`B2D_NO_LANG=fixed`), route queue as in `BASELINE.md`, 24 workers. **n=1 per run.** The first ~2 h of the window were lost to
a GPU fault (Xid 109, every CARLA died with `VK_ERROR_DEVICE_LOST`) that needed a GPU reset; all runs below are after the reset.

Each run is cut by a deadline after about 2,350 s, so `ticks` is work done in a fixed time, not a makespan, and runs report
`FAILED_TIMEOUT` by design. Next steps built on these results: `RENDER_POLICY_OVERLAP_PLAN.md`.

## Configs

| Run | Layout | GPU roles | Change |
|---|---|---|---|
| p1s | one worker | CARLA alone on its GPU, policy server on GPU 2 | single-worker reference |
| u24a | 1P3R-24 | GPU 2 = policy server (one engine + one front); GPUs 0/1/3 = 8 CARLA each | baseline |
| u24c | 1P3R-24 | same | repeat of u24a later in the window |
| u24f2 | 1P3R-24 | same, plus a second front process on GPU 2 (same engine) for odd-numbered workers | `NFRONT=2` |
| c24a | 4(P+R)-24 | every GPU = one engine + one front + 6 CARLA | baseline |
| c24f2 | 4(P+R)-24 | intended: two fronts per GPU | **did not test two fronts** (see below); acts as a c24a repeat |

Profiling in every 24-worker run (`run/prof_f.sh`, `run/prof_sched.sh`): policy server of GPU 2 under nsys (CUDA + NVTX,
GPU metrics of GPU 2 at 10 kHz), one CARLA on its render GPU under nsys (Vulkan + OS runtime, GPU metrics of that GPU),
py-spy on the engine and on evaluator `int_2`, perf on one policy process and one CARLA, pidstat on the policy server.
NVTX ranges need `B2D_NVTX=1` and the instrumented `sgl/scripts/sgl_engine.py`, `simlingo_sgl_front_v2.py` plus
`sgl/scripts/patch_sglang_nvtx.py` applied to the overlay `scheduler.py`.

## 1. Throughput and the policy front

Steady window 300–1800 s from the first request (`analysis/prof/front_series.py`); client split from
`analysis/prof/spy_split.py` (main thread of `int_2`, whole run, groups: waiting for the CARLA tick / policy call / other =
route load and scenario setup).

| Run | Ticks | Req/s (all fronts) | Front busy | Prefill median | Engine median | Client: tick wait / policy / other |
|---|---|---|---|---|---|---|
| p1s | — | — | — | 39–40 ms | — | 22 / 41 / 37 % |
| u24a | 43,787 | 23.6 | 70 % | 19.4 ms | 100 ms | 33 / 38 / 29 % |
| u24c | 43,375 | 23.0 | 70 % | 19.6 ms | 98 ms | 40 / 34 / 25 % |
| u24f2 | 41,042 | 23.9 | 48 % + 38 % | 23.4 ms | 72 ms | 53 / 20 / 28 % |
| c24a | 37,527 | 27.1 | 73–77 % | 80.4 ms | 149 ms | 32 / 47 / 21 % |
| c24f2 | 41,589 | 26.0 | 64–77 % | 76.4 ms | 136 ms | 28 / 38 / 35 % |

"Front busy" = sum of the front's logged stage times per minute (`server.csv`), not GPU utilization. "Engine median" =
`eng_ms`, wall time from the front sending to the engine until the reply (see `LOGS.md`).

Readings:
- **1P3R-24 is not limited by the front.** A second front cut front busy from 70 % to 48 + 38 % and engine time per request
  from ~100 to 72 ms, but req/s stayed at ~23.5 and ticks were −6 % (the two one-front runs differ by 1 %). In the client the
  saved policy time reappears as CARLA tick wait (33–40 % → 53 %).
- **In 4(P+R)-24 the front is busy because prefill is slow, not because it has many requests** (~6.8 req/s per front;
  prefill 80 ms vs 19 ms on a policy-only GPU). Section 3 shows why.
- **c24f2 used one front per GPU.** Workers go to GPU `i mod 4` and went to the second front if `i mod 2 = 1`, so GPUs 0/2 got
  only even workers and GPUs 1/3 only odd ones; the other front logged 0 requests. Its ticks differ from c24a by +10.8 %,
  which is the run-to-run difference we have for 4(P+R)-24 (two runs).

## 2. Render GPU at 1P3R-24

nsys GPU metrics of the traced CARLA's GPU, ~30 s capture (`analysis/prof/carla_gpu.py`).

| Metric | p1s: 1 CARLA on the GPU | u24a: 8 CARLA on the GPU |
|---|---|---|
| GR Active (graphics/compute engine busy) | 30.3 % | 99.1 % |
| SMs Active | 1.0 % | 3.3 % |
| DRAM read / write bandwidth | 0.5 / 0.5 % | 1.0 / 1.0 % |
| The traced CARLA's own Vulkan GPU work, share of wall time | 29.3 % | 68.8 % |

`nvidia-smi dmon` over the run: render GPUs 94–95 % busy at ~110 W; policy GPU 38 % busy at ~174 W.

Reading: with 8 CARLA per GPU the graphics engine is full while SMs and memory are nearly idle. SMs Active ~3 % is about
4 of 132 SMs, consistent with the two graphics-capable TPCs of H100-class parts (12-18 render-only test: same 3 %).
One CARLA's GPU work stretches from 29 % to 69 % of wall time when 8 share the GPU. From 12-18: one CARLA's render thread
and RHI thread use ~20 % of a core each, so rendering is GPU-bound, not CPU-submission-bound.

## 3. Graphics and CUDA on the same GPU (4(P+R))

`analysis/prof/gr_split.py` / `gr_runs.py`: each 100 µs GPU-metric sample is classified by which warps are in flight
(graphics = pixel or vertex warps, compute = compute warps). Device-wide counters: sequential work inside one sample counts
as "both", short overlap can be missed, CARLA's own compute shaders count as compute.

| Run | GPU | Graphics only | Compute only | Both | Idle |
|---|---|---|---|---|---|
| p1s | 1 CARLA | 28.6 % | 0.2 % | 0.6 % | 70.6 % |
| u24a | 8 CARLA (render-only) | 89.2 % | 1.2 % | 2.3 % | 7.2 % |
| u24a | policy GPU 2 (engine capture) | 0.0 % | 66.4 % | 0.0 % | 33.6 % |
| c24a | 6 CARLA + engine + front | 73.1 % | 14.0 % | 1.7 % | 11.3 % |
| c24f2 | 6 CARLA + engine + front | 58.0 % | 22.9 % | 2.7 % | 16.4 % |

Per state in c24a: SMs Active 2.7 % in graphics-only samples, 36.6 % in compute-only samples; graphics-only stretches last
1.2 ms median (p90 3.5 ms), compute-only stretches 0.2 ms (p90 2.2 ms), idle gaps 0.1 ms. On the 1P3R policy GPU, SMs
Active is 23 % in compute samples.

Policy side, nsys + NVTX (nominal 30 s capture, ~40 s trace span including start and stop):

| | u24a (policy-only GPU) | c24a (GPU shared with 6 CARLA) |
|---|---|---|
| Front `f_prefill` per request, median | 23.0 ms (1,255 requests) | 87.2 ms (320 requests) |
| Front GPU kernel time per prefill | 8.3 ms | 20.9 ms |
| Engine EXTEND (prefill) step, bs=1 median | 17.6 ms | 16.5 ms |
| EXTEND steps by batch size | 636 bs=1, 85 bs=2, 23 bs=3, 16 bs=4, 11 bs≥5 | 253 bs=1 |
| Engine scheduler busy (sum of forward ranges) | 15.9 s of ~40 s | — |

Readings. The first and last are hypotheses: the counters cannot prove or rule out overlap, and E1 of
`RENDER_POLICY_OVERLAP_PLAN.md` tests it with a per-process timeline.
- Graphics and compute warps are both in flight in under 3 % of samples, and the samples alternate between graphics-only
  and compute-only stretches. Our reading: CARLA's Vulkan work and the policy's CUDA work take turns on the GPU, so the SMs
  left idle during graphics stretches (SMs Active 2.7 % there) are not used by the policy.
- The policy is light for the GPU: front vision is ~520 small kernels per request (23 ms wall for 8 ms of kernels even on
  its own GPU), and the engine rarely batches (bs=2 costs 18.4 vs 17.6 ms at bs=1, yet 82 % of steps are bs=1). In
  4(P+R), compute-only samples are 14 % of the time with SMs Active 36.6 %.
- "Idle" = no graphics and no compute warps in flight in the sample (copies or fixed-function work may still run). The
  render-only GPU already has 7.2 % of such samples; 4(P+R) has 11.3 %.
- Front prefill in c24a is 87 ms for 21 ms of kernels. Hypothesis: the front waits for its turn on the GPU at each sync
  point; not traced per sync.

## 4. Not resolved

- Front py-spy wrote an empty file (24 bytes) in every run; cause unknown. Front coverage is nsys + NVTX + perf + pidstat.
- One-worker prefill (39–40 ms) is slower than at 24 workers (19–23 ms); CPU clock behaviour under the `schedutil`
  governor is the suspected cause, not checked.
- The render-GPU state split comes from one 30 s capture of one CARLA per run.

## Files

On soyorin under `/data/users/jinpyo/b2d/results/2026-12-20q/<run>/<L>24_E2/`: `prof/*.nsys-rep` (+ `.sqlite` exports),
`prof/*.perf.data`, `prof/pidstat_t.txt`, `srv_g<g>/server*.csv`, `srv_g<g>/spy_engine.txt`, `int_2/spy_client.txt`,
`dmon.txt`. Two-front runs also write `srv_g<g>/server_b.csv` and `server_b.log`.
