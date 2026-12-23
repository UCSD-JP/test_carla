# b2d-eval-testbed

Scripts and environment records for our Bench2Drive closed-loop evaluation measurements (SimLingo on CARLA 0.9.15,
4 NVIDIA H200, host `soyorin`). The question behind them: where does the wall-clock time of a 220-route evaluation go, and how
should render and policy work be placed on the GPUs.

Experiment scripts, not a product: they guard against the failures that stop a run, nothing more. Paths are absolute
(`/data/users/jinpyo/...`); `setup/relocate.sh` rewrites the prefix.

## Latest results

- 12-20 profile (nsys + py-spy, 1P3R-24 vs 4(P+R)-24): `docs/RESULTS_1220.md`. Short version: at 1P3R-24 the three render
  GPUs are 99 % busy in the graphics engine with SMs ~3 % active, and a second policy front does not raise ticks/s; at
  4(P+R)-24 graphics and compute warps rarely appear in the same sample (under 3 %) and the policy prefill takes ~80 ms
  instead of ~20 ms. Whether graphics and CUDA can overlap at all is the first planned experiment.
- Next experiments: `docs/RENDER_POLICY_OVERLAP_PLAN.md`.

## Names

One **worker** = one evaluator process + one CARLA server driving one route at a time. P = a GPU that runs a policy server,
R = a GPU that runs CARLA rendering.

| Name | Meaning | `ORDER` in `cbat_w3.sh` | Other names |
|---|---|---|---|
| 1P3R | policy server on GPU 2, all CARLA on GPU 0/1/3 | `UE2` | |
| 2P2R | policy servers on GPU 2 and 3, all CARLA on GPU 0 and 1 | `E2` | "2R+2P" |
| 4(P+R) | every GPU has one policy server and a quarter of the CARLA servers | `CE2` | "Mixed" |

`4(P+R)-24` = that layout with 24 workers.

## How a run is wired

### 1. Script chain

<img src="docs/fig/chain.svg" alt="go_template.sh calls cbat_w3.sh, which runs srv_on, lay_e, gate_wait, launch and q_run" width="100%">

### 2. One worker and one policy server (SimLingo on SGLang)

<img src="docs/fig/wiring.svg" alt="evaluator and CARLA of one worker, front and SGLang engine of one policy server, and the six steps of one tick" width="100%">

One tick: CARLA renders the frame on GPU r -> the agent sends the model input to the front of its policy GPU p -> front
(vision) -> engine (language model) -> front (driving heads) -> reply -> PID control in the agent -> next `world.tick()`.
Each front serves every worker mapped to its GPU. Its main loop runs vision one request at a time, but it does not wait
for the engine, so requests from several workers are in the engine at once.

`B2D_NO_LANG=fixed` (all runs since 12-15, and `go_template.sh`): commentary off, the engine appends the trained answer
"Waypoints:" + EOS without a generation request. With `B2D_NO_LANG=0` it generates greedily (EOS or at most 100 tokens).

### 3. Layouts

<img src="docs/fig/layouts.svg" alt="which GPU runs CARLA and which runs the policy server in 1P3R, 2P2R and 4(P+R)" width="100%">

Details the figures leave out: before each SPEC the launcher waits up to 120 s for free GPUs and stops the chain if they are not free; a dead worker is restarted up to 3 times (start gate again), its route runs once more and a second death leaves it failed; the route claim is in the evaluator (shared counter under `flock`).

## What is here

| Path | Content |
|---|---|
| `sgl/scripts/` | run driver `cbat_w3.sh` (generated: `cbat_e.sh` → `mk_cbat_w2.py` → `mk_cbat_w3.py`), policy server (SGLang engine `sgl_engine.py` + front `simlingo_sgl_front_v2.py`, NVTX ranges with `B2D_NVTX=1`), SGLang patches (`patch_sglang_nvtx.py` for the scheduler NVTX range), two-front driver `cbat_w3f.sh`, route queue, summaries |
| `run/` | launchers (`go_12*.sh` as run; `go_template.sh` for new windows; `prof_f.sh` + `prof_sched.sh` = 12-20 profiling launcher), evaluator client `agents/simlingo_batch_client_v4.py`, evaluator patch `tools/patch_inst.py`, render-only loop `fr_*.py`, TFv6 scripts `tf6_*` |
| `analysis/` | CARLA binary patch, score comparison, fixed-route queue; `analysis/prof/` = scripts for the 12-20 nsys / py-spy profile |
| `carla_gdb3/` | CARLA start wrapper that runs the server under gdb and prints stacks on a crash |
| `patches/` | our one change to the SimLingo checkout |
| `setup/` | `build_local.sh` (builds what git does not carry), `relocate.sh`, environment freeze lists, install scripts as run, reference queue order |
| `docs/` | `SETUP.md` → `BASELINE.md` → `LOGS.md` → `RESULTS_1220.md` (profile: where the time goes at 24 workers) → `RENDER_POLICY_OVERLAP_PLAN.md` (next experiments) |

## Prerequisites

CARLA 0.9.15, Bench2Drive `55831bf`, SimLingo `743b243` + checkpoint `RenzKa/simlingo`, and two Python stacks: env 1 (Python 3.8, torch 2.2.0) for the evaluator and the policy front, env 3 (Python 3.10, torch 2.9.1, SGLang 0.5.8.post1 with our patches) for the engine. Host: NVIDIA driver with Vulkan, conda, at least 65 GB of disk. Versions and install order: `docs/SETUP.md`, "Prerequisites and versions".

## What is not here, and why

No third-party code, binaries, weights or route files: CARLA, the SimLingo and Bench2Drive checkouts (Bench2Drive is
CC BY-NC-ND), model checkpoints, the SGLang package, result directories. `docs/SETUP.md` lists where each comes from;
`setup/build_local.sh` rebuilds our patched copies from them and prints their md5 next to the values of the copies we measured with (compare by eye; a mismatch does not stop the script).
