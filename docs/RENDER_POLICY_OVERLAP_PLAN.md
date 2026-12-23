# Render + policy on the same H200: experiment plan

Goal: on H100/H200-only nodes, find out whether CARLA rendering and the SimLingo policy can share GPUs with less idle time,
and which layout or change gets the most ticks/s out of four GPUs. Written 2026-12-23 from the 12-20 profiling window
(soyorin, 4 H200, SimLingo + patched SGLang 0.5.8, commentary off, 24 workers, n=1 per run).

Read `README.md` first for names (worker, P, R, 1P3R, 4(P+R)) and the run chain.

## 1. What the profile showed

| What | 1P3R-24 | 4(P+R)-24 |
|---|---|---|
| GPU roles | GPU 2 = policy server; GPUs 0/1/3 = 8 CARLA each | every GPU = 1 policy server + 6 CARLA |
| Ticks in ~2,350 s | 43,787 / 43,375 (two runs) | 37,527 / 41,589 (two runs, +10.8 % apart) |
| Render GPU, graphics engine busy (GR Active) | 99 % | 94 % |
| Samples with graphics warps in flight (only / with compute) | 89 % / 2.3 % | 73 % / 1.7 % |
| SMs Active while only graphics runs | 2.7 % (about 4 of 132 SMs) | 2.7 % |
| Policy GPU busy (nvidia-smi) | 38 % | shared, see next rows |
| Time the GPU runs CUDA only | — | 14.0 % (SMs Active 36.6 % in those samples) |
| Time graphics and CUDA run at once | 2.3 % (CARLA's own compute shaders) | 1.7 % |
| Time the GPU does nothing | 7.2 % | 11.3 % (gaps of 0.1 ms median) |
| Front vision prefill per request, wall / GPU kernels | 23.0 / 8.3 ms | 87.2 / 20.9 ms |
| Engine prefill step (bs=1) | 17.6 ms, 636 of 771 steps at bs=1 | 16.5 ms, all 253 steps at bs=1 |
| Client main thread: CARLA tick wait / policy call | 33 / 38 % | 32 / 47 % |

Reading (what we think is going on; the experiments below test it):

1. **H200 graphics work runs on about 4 SMs.** H100-class parts have only two graphics-capable TPCs. With 8 CARLA on a GPU
   the graphics engine is 99 % busy while 97 % of the SMs and almost all memory bandwidth sit unused.
2. **Graphics and CUDA from different processes seem to take turns rather than overlap.** In 4(P+R) the samples alternate
   between graphics-only stretches (1.2 ms median, p90 3.5 ms) and compute-only stretches (0.2 ms median); both kinds of
   warps are in flight in under 3 % of the 100 µs samples. Limits of this evidence: the counters are device-wide, so
   sequential work inside one sample counts as "both" and short overlap can be missed; CARLA's own compute shaders count as
   compute. It is a hypothesis until E1 shows it with a per-process timeline.
3. **The policy is too light to fill the GPU even when it runs.** Front vision is ~520 small kernels per request
   (launch-bound: 23 ms wall for 8 ms of kernels at 1P3R); the engine almost never batches. SMs are 37 % active in
   CUDA-only samples.
   On the 1P3R policy GPU (u24a, engine capture with GPU metrics) compute warps are in flight in 66 % of samples with
   SMs Active 23 % in those samples, and the GPU is idle in the other 34 %; its graphics engine is unused. That spare
   graphics time is what E2 tries to use.
   Idle time on CARLA GPUs is not mainly caused by the policy: the render-only GPU in 1P3R is already idle 7.2 % of the
   time; 4(P+R) adds about 4 points (11.3 %).
4. **Graphics time may be the scarce resource.** If (2) holds, every CUDA stretch on a GPU is graphics time lost on that
   GPU. Bookkeeping from the table: 1P3R has 3 GPUs at 92 % graphics time each, about 2.7 GPUs' worth; 4(P+R) has
   4 GPUs at 75 % each, about 3.0. This assumes one GPU's 30 s capture stands for the others and says nothing yet about
   ticks/s; it is consistent with 4(P+R) being somewhat faster on full runs (12-16: 7,242 vs 8,419 s), not a proof.

So "run render and policy at the same time without idle" has two halves: (a) can graphics and CUDA overlap on H200 at all
(E1), and (b) if not, how to spend as little graphics time as possible on CUDA and on idle gaps (E2–E5).

## 2. Rules

- Run only on a node and in a time window you have reserved for all four GPUs. Check `nvidia-smi` before starting; if
  another user holds a GPU, wait.
- Kill only your own processes by PID. nsys-launched CARLA survives a process-group kill: kill it by PID.
- Anything that needs root (time-slice policy, MPS daemon for all users, persistence mode) is not yours to change: ask the
  machine owner.
- Before a window, run one CARLA for 60 s; on 12-20 a hung GPU (Xid 109) made every CARLA die with VK_ERROR_DEVICE_LOST.
- Repeats: n=1–2 per config. Two runs differed by 10.8 % at 4(P+R)-24 and 1 % at 1P3R-24, so a single-run difference
  below ~10 % in 4(P+R) is not a result.
- Report every config with its GPU roles, CARLA count per GPU, worker count, and what the comparison means.

## 3. Measurement kit

Capture (from `run/prof_sched.sh` on soyorin; same flags work elsewhere):

```
# one CARLA under nsys (Vulkan + OS runtime), started by the run driver through PFX_CARLA:
nsys launch --session-new=carla_X --trace=vulkan,osrt --wait=all <CarlaUE4.sh ...>
# 30 s capture with GPU metrics of that CARLA's GPU at 10 kHz:
nsys start --session=carla_X -o prof/carla --sample=none --cpuctxsw=process-tree \
  --gpu-metrics-devices=<gpu> --gpu-metrics-set=gh100 --gpu-metrics-frequency=10000
sleep 30; nsys stop --session=carla_X
nsys export -t sqlite -o prof/carla.sqlite prof/carla.nsys-rep
```

Policy server: run with `B2D_NVTX=1` (front ranges `f_prefill`, `f_heads`, ...; engine ranges `b2d EXTEND bs=N`).
Client: `py-spy record --nonblocking --idle -f raw` on one evaluator.

Analysis scripts in `analysis/prof/` (pass absolute paths; Python 3, standard library only):

| Script | Input | Output |
|---|---|---|
| `gr_split.py` | carla.sqlite | % of samples: graphics only / compute only / both / idle |
| `gr_runs.py` | carla.sqlite | SMs Active per state, length of each graphics / compute stretch |
| `carla_gpu.py` | carla.sqlite | GR Active, SMs Active, DRAM; this CARLA's Vulkan GPU-work share |
| `front_series.py` | run dir | per-minute req/s over all fronts, front busy %, prefill / engine medians (300–1800 s) |
| `front_duty.py` | server.csv | the same for the last W s of one front |
| `spy_split.py` | spy_client.txt | client main thread: CARLA tick wait / policy call / other |

Headline metric for every experiment: **ticks/s over the common steady interval** (`run/cut_sum.py`), plus the
state split from `gr_split.py` on at least one GPU that hosts CARLA.

## 4. Experiments

Order matters: E1 decides whether the "overlap" direction exists at all.

### E1. Can graphics and CUDA overlap on one H200? (microbenchmark, 1 GPU, ~2 h)

Setup: one GPU, no evaluator. Graphics load = 4 CARLA driven by the render-only loop `run/fr_drive.py` (Town12).
Compute load = a separate Python process running a steady CUDA loop (e.g. a 4096 by 4096 `torch.matmul` in a loop, or the
SimLingo front replaying a fixed request).

| Variant | What changes |
|---|---|
| G | graphics only |
| C | compute only |
| G / C split | graphics on one GPU, compute on another GPU (no-sharing reference for both throughputs) |
| C+C, MPS | two CUDA processes under MPS: a case known to overlap, to check that the counters and timeline show overlap at all |
| G+C | both, defaults |
| G+C, stream priority | compute on a high-priority CUDA stream |
| G+C, MPS | compute process under an MPS daemon you start as your own user (CARLA stays outside MPS) |
| G+C, small kernels | compute loop of many small kernels (like the front) instead of one large matmul |

Measure: one nsys capture that traces both processes, e.g. `nsys profile --trace=vulkan,cuda,osrt --gpu-metrics-devices=<gpu>
--gpu-metrics-set=gh100 --gpu-metrics-frequency=10000 --duration=60 bash -c "<start 4 CARLA + fr_drive.py> & python <your CUDA loop>.py; wait"`
(nsys follows child processes, so Vulkan workloads and CUDA kernels come with their PIDs in one report); CARLA ticks/s (`fr_sum.py`) and compute iterations/s, each compared with the G / C split.
Judge two things separately: (a) do Vulkan GPU work and CUDA kernels of the two PIDs intersect in time, and (b) is the sum
of the two throughputs, each normalised to its split value, clearly above 1. Do not decide from the "both" % alone.
Notes: stream priority is a scheduling hint inside CUDA, it does not preempt graphics; MPS only merges CUDA clients, CARLA
stays outside it. If no variant overlaps, drop the overlap direction and go to E2–E5. If one does, use it in E3–E5.

### E2. Put renderers on the policy GPU: 1(P+kR) + 3R (24 workers)

Question: the 1P3R policy GPU is 38 % busy. Does moving k CARLA onto it add rendering capacity faster than it slows the policy?

Configs: k = 0 (= 1P3R-24), 2, 4, 6, 8; the other 24−k CARLA spread over GPUs 0/1/3. Compare with 4(P+R)-24.
Needs new code: `lay_e` in `cbat_w3.sh` has no option for an uneven CARLA placement yet; add one and print the final
CARLA-to-GPU map at run start. Same route queue and start order as the baseline; interleave configs (k=0, 4, 8, 4, 0)
rather than running one config twice in a row.
Measure: ticks/s; on the policy GPU `gr_split.py`, prefill wall vs kernel time; client split.
Expectation (hypothesis): ticks/s rises with k while the policy GPU still has idle time, then falls once prefill stretches
as in 4(P+R).

### E3. Make the policy denser: fewer, larger CUDA stretches

Question: in 4(P+R) the front spends 87 ms per request for 21 ms of kernels. Does cutting the number of launches and sync
points shorten the policy call and give graphics time back?

Variants (each first checked at one worker for identical outputs, then at 4(P+R)-24):
- E3a. CUDA Graph capture of the front vision encoder (fixed input shape). Note: SGLang piecewise CUDA graph is not usable,
  because its runner feeds `input_embeds` only for multimodal models and would ignore our embeddings.
- E3b. Batch vision in the front: process all requests waiting in the front queue in one vision call instead of one at a time.
- E3c. Remove host syncs in the front path (`.item()`, `.cpu()`, `.tolist()` inside the prefill) found with nsys.

Measure: front f_prefill wall, kernel time and CUDA queue wait (launch-to-start gap from the nsys CUDA trace), engine bs
distribution, `gr_split.py` compute-only %, ticks/s. Compare each variant with a baseline run of the same layout in the same
window. For E3b also check outputs per worker stay the same at several workers. Run the best variant at 1P3R-24 too.

### E4. Time-slice length (needs root: the machine owner decides)

Question: does a different GPU time slice reduce the policy's wait per stretch, and at what cost to rendering?
`nvidia-smi compute-policy` has a time-slice setting for compute contexts (check `--help` and driver support). It applies
to contexts created after the change, so restart the policy server after setting it; there is no evidence it changes how
Vulkan work is scheduled, which is part of what this measures. Device-wide: only in a reserved window, the old value read
first and restored right after, and done by the machine owner.
Configs: default vs shortest vs longest at 4(P+R)-24. Measure as E3.

### E5. Use the unused SMs of render GPUs for other compute

Question: at 1P3R-24 the render GPUs are 97 % SM-idle. Can an unrelated compute job (a second policy server for another
evaluation, or offline batch inference) run there without lowering rendering?
Configs: 1P3R-24 alone vs 1P3R-24 + a steady compute job at two or three load levels on one render GPU; repeat with the
job on a different render GPU. GPUs without the job are not an independent control (they share the host CPU and the
policy server), so compare against the run without the job.
Measure: CARLA ticks/s of the workers on the loaded GPU, compute job throughput, `gr_split.py` on that GPU.
Expectation: if E1 showed no overlap, rendering on GPU 0 drops by about the compute job's share of time. This experiment
puts a number on that cost.

### E6 (only if a graphics-class GPU is available)

Same 24-worker run with CARLA on a graphics-class GPU (e.g. L40S / RTX 6000 Ada, all TPCs graphics-capable) and the policy
on one H200. Tells how much a graphics-class GPU changes rendering throughput; it cannot separate the TPC count from the
other differences between the GPUs.

## 5. Scripts to start from

- `run/prof_f.sh` + `run/prof_sched.sh`: the 12-20 profiling launcher and capture schedule (copied from soyorin as run;
  paths are soyorin's). `sgl/scripts/cbat_w3f.sh`: run driver with the `NFRONT=2` second-front option.
- NVTX ranges: `sgl_engine.py` and `simlingo_sgl_front_v2.py` in this repo already carry them (no-ops unless
  `B2D_NVTX=1`). For the scheduler range: build the overlay with `sgl/scripts/make_overlay.sh`, then run
  `python sgl/scripts/patch_sglang_nvtx.py <overlay venv>/lib/python3.10/site-packages/sglang/srt/managers/scheduler.py`,
  then do a one-worker smoke run with `B2D_NVTX=1` and check `nsys stats -r nvtx_sum` shows `b2d EXTEND bs=1`.
- `run/prof_f.sh` has the 12-20 window times (`WS`, `WE`) and queue path (`Q220`) written in; edit them before use.
- `run/cut_sum.py` sums the workers it finds: check it found all 24 before comparing runs.
- The analysis scripts in `analysis/prof/` assume one GPU per GPU-metrics export and do not flag missing counters.

## 6. What to hand back

For each run: config line (GPU roles, CARLA per GPU, workers, variant), ticks/s, the `gr_split.py` line for one CARLA GPU,
front prefill wall / kernel, engine bs distribution, client split, and any CARLA deaths. Put results in a dated table in
`docs/LOGS.md`, and keep raw `*.nsys-rep` files, not only the summaries.

Open questions we already know of:
- Front py-spy produced empty files in every 12-20 run (cause unknown); use nsys + NVTX for the front.
- c24f2 (two fronts per GPU at 4(P+R)) never tested two fronts: worker→GPU is index mod 4 and worker→front was index mod 2,
  so each GPU used one front. Use a mapping that does not align (e.g. second front for `(i // 4) % 2 == 1`).
