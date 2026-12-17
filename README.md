# b2d-eval-testbed

Scripts and environment records for our Bench2Drive closed-loop evaluation measurements (SimLingo on CARLA 0.9.15,
4 NVIDIA H200, host `soyorin`). The question behind them: where does the wall-clock time of a 220-route evaluation go, and how
should render and policy work be placed on the GPUs.

Experiment scripts, not a product: they guard against the failures that stop a run, nothing more. Paths are absolute
(`/data/users/jinpyo/...`); `setup/relocate.sh` rewrites the prefix.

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

```
run/go_template.sh LOG name:nr:L:K:kind ...        one launcher per reserved window
  │  L = U | D | C   ->  ORDER = UE2 | E2 | CE2     (1P3R | 2P2R | 4(P+R))
  │  one SPEC at a time; before each, waits up to 120 s for the GPUs to be free, stops the chain if not
  ▼
sgl/scripts/cbat_w3.sh                              run driver (generated: cbat_e.sh -> mk_cbat_w2.py -> mk_cbat_w3.py)
  │
  ├─ srv_on     one policy server per P GPU (front + engine, section 2); waits for "ready"
  ├─ lay_e      worker i -> (policy GPU, render GPU), table in section 3
  ├─ gate_wait  start gate: wait until the previous worker on the same render GPU reached
  │             sensors_setup (or died, or 240 s passed); waits go to gate.tsv
  ├─ launch     one evaluator process per worker (it starts its own CARLA server)
  ├─ q_run      watches workers, deadline and end of the 220-route queue; a dead worker is
  │             restarted up to 3 times (gate again); its route runs once more, a second death
  │             leaves it failed. The route claim itself is in the evaluator (flock counter).
  └─ monitors   nvidia-smi dmon, gpuq.csv, run/tools/sampler.py (CPU), pidstat (servers)
```

### 2. One worker and one policy server (SimLingo on SGLang)

```
 one worker  (K of them)                            one policy server per P GPU  (p = 2, or 2/3, or 0-3)
┌───────────────────────────────────────────┐       ┌───────────────────────────────────────────────────┐
│ leaderboard_evaluator_q.py                │       │ simlingo_sgl_front_v2.py              GPU p       │
│   CPU only (CUDA_VISIBLE_DEVICES="")      │ Unix  │   vision encoder + adaptors -> prompt embeddings  │
│   claims the next route (queue/next)      │socket │   driving heads -> waypoints, route               │
│   agent simlingo_batch_client_v4.py ──────┼──────▶│        │ Unix socket esock_g<p>    ▲              │
│     model input (camera, speed, route)    │◀──────┼─ reply │                           │              │
│     waypoints -> PID -> control           │bsock_ │        ▼                           │              │
│   starts CARLA: -graphicsadapter=<r>      │ g<p>  │ sgl_engine.py -> SGLang scheduler     GPU p       │
│        │ RPC port                         │       │   SGLang 0.5.8.post1 + our patches                │
│        ▼                                  │       │   Qwen2-0.5B (LoRA merged), continuous batching   │
│ CarlaUE4 server                 GPU r     │       │   appends "Waypoints:" + EOS (no generation),     │
│   synchronous 20 Hz, renders the camera   │       │   driving forward -> last 30 hidden states        │
└───────────────────────────────────────────┘       └───────────────────────────────────────────────────┘
```

One tick: CARLA renders the frame on GPU r -> the agent sends the model input to the front of its policy GPU p -> front
(vision) -> engine (language model) -> front (driving heads) -> reply -> PID control in the agent -> next `world.tick()`.
Each front serves every worker mapped to its GPU. Its main loop runs vision one request at a time, but it does not wait
for the engine, so requests from several workers are in the engine at once.

`B2D_NO_LANG=fixed` (all runs since 12-15, and `go_template.sh`): commentary off, the engine appends the trained answer
"Waypoints:" + EOS without a generation request. With `B2D_NO_LANG=0` it generates greedily (EOS or at most 100 tokens).

### 3. Layouts

```
              GPU 0          GPU 1          GPU 2          GPU 3
1P3R  (U)     R  ~K/3 CARLA  R  ~K/3 CARLA  P  server      R  ~K/3 CARLA   every worker -> server on GPU 2
2P2R  (D)     R  ~K/2 CARLA  R  ~K/2 CARLA  P  server      P  server       worker i: CARLA GPU i mod 2, server GPU 2 + i mod 2
4(P+R)(C)     P+R            P+R            P+R            P+R             worker i: CARLA and server both on GPU i mod 4
```

P = policy server (front + engine), R = CARLA rendering. Workers go round-robin, so per-GPU counts differ by at most one
when K does not divide evenly. The evaluator processes run on the CPU in all three layouts.

## What is here

| Path | Content |
|---|---|
| `sgl/scripts/` | run driver `cbat_w3.sh` (generated: `cbat_e.sh` → `mk_cbat_w2.py` → `mk_cbat_w3.py`), policy server (SGLang engine `sgl_engine.py` + front `simlingo_sgl_front_v2.py`), SGLang patches, route queue, summaries |
| `run/` | launchers (`go_12*.sh` as run; `go_template.sh` for new windows), evaluator client `agents/simlingo_batch_client_v4.py`, evaluator patch `tools/patch_inst.py`, render-only loop `fr_*.py`, TFv6 scripts `tf6_*` |
| `analysis/` | CARLA binary patch, score comparison, fixed-route queue |
| `carla_gdb3/` | CARLA start wrapper that runs the server under gdb and prints stacks on a crash |
| `patches/` | our one change to the SimLingo checkout |
| `setup/` | `build_local.sh` (builds what git does not carry), `relocate.sh`, environment freeze lists, install scripts as run, reference queue order |
| `docs/` | `SETUP.md` → `BASELINE.md` → `LOGS.md` |

## What is not here, and why

No third-party code, binaries, weights or route files: CARLA, the SimLingo and Bench2Drive checkouts (Bench2Drive is
CC BY-NC-ND), model checkpoints, the SGLang package, result directories. `docs/SETUP.md` lists where each comes from;
`setup/build_local.sh` rebuilds our patched copies from them and prints their md5 next to the values of the copies we measured with (compare by eye; a mismatch does not stop the script).
