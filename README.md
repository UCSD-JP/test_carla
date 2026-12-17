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
