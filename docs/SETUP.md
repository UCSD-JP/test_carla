# Setup

## Machine we measured on

soyorin: 4 NVIDIA H200 NVL (driver 620.70.06), Intel Xeon Platinum 8558 (192 logical CPUs), about 1 TB RAM,
Ubuntu 26.04.1, kernel 7.0.0-44, CPU governor schedutil, shared with other users. GPUs are used only inside reserved windows.

## Prerequisites and versions

Versions read on soyorin on 2026-12-17 (installed packages and `git log`). Full package lists: `setup/freeze/`.

### Host

| Item | Version on soyorin | Why it is needed |
|---|---|---|
| NVIDIA GPU + driver | 4 H200 NVL, driver 620.70.06 (CUDA UMD 13.5) | CARLA renders through Vulkan; policy server through CUDA |
| Vulkan loader | `libvulkan1` 1.4.341, `nvidia_icd.json` present | CARLA `-RenderOffScreen` needs the NVIDIA Vulkan ICD |
| OS | Ubuntu 26.04.1, kernel 7.0.0-44 | |
| conda | miniconda in `~/miniconda3` (conda 25.7.0 created the engine env, 26.9.4 the SimLingo env) | environments 1, 2, 4 |
| uv | 0.12.13 | TFv6 only |
| CUDA toolkit | 13.4 in `/usr/local/cuda` | not called by our scripts; whether the flash-attn install used it was not recorded |
| system tools | `git`, `tar`, `nvidia-smi`, `pidstat` (sysstat), GNU coreutils, diffutils (`cmp`), util-linux (`setsid`, `flock`) | checkouts, CARLA unpack, driver, monitors, `build_local.sh` checks |
| disk | CARLA 30 GB, SimLingo checkpoint 9.1 GB, env 1 6.9 GB, env 2 13 GB, SimLingo checkout 2.4 GB, merged models 1.2 + 2.4 GB, Bench2Drive 0.2 GB | at least 65 GB, plus package caches, temporary build space and results |

### Simulator, benchmark, model

| Component | Version | Source | Notes |
|---|---|---|---|
| CARLA server | 0.9.15 + AdditionalMaps 0.9.15 | upstream tarballs (`setup/as_run/d0_env.sh`) | `build_local.sh` writes `carla0915_p1`, the binary with our 30-byte EndPlay patch (`analysis/patch_endplay_1215.py`) |
| CARLA Python client | `carla==0.9.15` (PyPI) | in env 1, pinned by SimLingo's `environment.yaml` | client and server versions must match |
| Bench2Drive | commit `55831bf` | github.com/Thinklab-SJTU/Bench2Drive | leaderboard + scenario_runner; `build_local.sh` builds our evaluator copy `run/inst` from it. CC BY-NC-ND |
| SimLingo code | commit `743b243` + `patches/simlingo_agent_metric_dump.diff` | github.com/RenzKa/simlingo | |
| SimLingo checkpoint | `epoch=013.ckpt/pytorch_model.pt` | Hugging Face `RenzKa/simlingo` | |
| Engine model | Qwen2-0.5B with SimLingo's LoRA merged | built from the checkpoint by `sgl/scripts/merge_lora.py` (CPU) | `sgl/qwen2_simlingo_merged` (bf16) and `_fp32` |

### Python environments

Two Python stacks, because the official SimLingo code needs Python 3.8 / torch 2.2 and SGLang needs Python 3.10 / torch 2.9.
The front (env 1) and the engine (env 3) are separate processes that talk over a Unix socket (`esock_g<p>`); env 3 takes
its packages from env 2 through `--system-site-packages`.

| Env | Python | Main packages | Used by |
|---|---|---|---|
| 1 `conda_envs/simlingo` | 3.8.18 | torch 2.2.0+cu121 (cuDNN 8.9.2), torchvision 0.17.0, transformers 4.46.3, flash-attn 2.7.0.post2, peft 0.13.2, lightning 2.3.3, deepspeed 0.16.2, numpy 1.23.0, carla 0.9.15, py-trees 0.8.3, opencv-python 4.2.0.32 | evaluator + agent (`simlingo_batch_client_v4.py`), policy front (`simlingo_sgl_front_v2.py`), `merge_lora.py`, `build_local.sh` |
| 2 `conda_envs/vllm` | 3.10.18 | sglang 0.5.8.post1, sgl-kernel 0.3.21, torch 2.9.1+cu128 (cuDNN 9.10.2), flashinfer-python 0.6.1, triton 3.5.1, transformers 4.57.1; vllm 0.15.1 is also installed (the env's name), our scripts do not import it | base of env 3 only |
| 3 `venvs/sgl_simlingo` | 3.10.18 (env 2's) | venv with `--system-site-packages` on env 2 plus a patched copy of `sglang` (patches P1–P5, `sgl/scripts/make_overlay.sh`) | SGLang engine (`sgl_engine.py`) |
| 4 `conda_envs/gdb` | | gdb 18.1 (conda-forge) | CARLA under gdb (`CARLA_GDB=3`) |
| TFv6 `b2d/lead151/venv` (uv) | 3.10.21 | lead 1.5.1, torch 2.8.0+cu128, numba 0.61.2; with `TF6_CLIENT=0915` an unpacked carla 0.9.15 wheel is put first on `PYTHONPATH` at run time, in front of the venv's 0.9.16 client | second model only, see the end of this file |

Install order: CARLA → checkouts → env 1 → checkpoint → merged model → env 2 → env 3 → env 4 → `build_local.sh` (steps below).
Not recorded: the install commands of env 2 (only its freeze list) and the compiler used by the flash-attn install in env 1;
a fresh install of those two may need trial and error.

## Directory layout

The clone is the `b2d` root. Environments sit next to it.

```
<prefix>/b2d/                  this repository, plus the ignored directories below
    carla0915/                 CARLA 0.9.15 + AdditionalMaps (upstream tarballs)
    simlingo/                  github.com/RenzKa/simlingo @ 743b243, plus patches/simlingo_agent_metric_dump.diff
    Bench2Drive/               github.com/Thinklab-SJTU/Bench2Drive @ 55831bf
    ckpt/simlingo/             Hugging Face RenzKa/simlingo
    sgl/qwen2_simlingo_merged{,_fp32}/   built by merge_lora.py
    carla0915_p1/ run/inst/ run/pyshim/ run/routes/ queue220/      built by setup/build_local.sh
    results/<day>/<tag>/       run output
<prefix>/conda_envs/simlingo   evaluator, policy front (Python 3.8.18)
<prefix>/conda_envs/vllm       base of the SGLang engine env (Python 3.10.18)
<prefix>/venvs/sgl_simlingo    overlay venv with our patched SGLang copy
<prefix>/conda_envs/gdb        gdb 18.1 for the CARLA wrapper
```

Our prefix is `/data/users/jinpyo`. On another prefix or machine: `bash setup/relocate.sh <prefix>` right after the clone.
On soyorin, `/data/users/jinpyo` is readable only by its owner today, so a second user either installs their own copies or
asks Jinpyo for read access and links the large directories (`carla0915`, `ckpt`, the environments).

## Steps

1. **CARLA.** Unpack `CARLA_0.9.15.tar.gz` and `AdditionalMaps_0.9.15.tar.gz` into `b2d/carla0915`
   (URLs in `setup/as_run/d0_env.sh`).
2. **Checkouts.** Clone the two repositories at the commits above. In `simlingo`: `git apply ../patches/simlingo_agent_metric_dump.diff`
   (the agent rewrote `metric_info.json` at every step; the patch writes it once at the end unless `B2D_METRIC_EVERY_STEP=1`).
3. **SimLingo environment.** As in `setup/as_run/d0_env.sh`: conda env from `simlingo/environment.yaml`, then `torch==2.2.0`,
   `flash-attn==2.7.0.post2 --no-build-isolation`, `carla==0.9.15`. Reference: `setup/freeze/simlingo_conda_env.txt`.
   The scripts under `setup/as_run/` are a record of what ran on our machine; read them, do not run them blindly.
4. **Checkpoint.** `RenzKa/simlingo` → `b2d/ckpt/simlingo` (the driver expects
   `ckpt/simlingo/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt`).
5. **Merged language model for the engine** (CPU only):
   `cd b2d/simlingo && CUDA_VISIBLE_DEVICES="" <prefix>/conda_envs/simlingo/bin/python ../sgl/scripts/merge_lora.py <CKPT> ../sgl/qwen2_simlingo_merged ../sgl/qwen2_simlingo_merged_fp32`
   with `<CKPT>` = `<prefix>/b2d/ckpt/simlingo/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt`.
6. **Engine environment.** Base env `conda_envs/vllm` with `sglang==0.5.8.post1`, `torch==2.9.1`, `transformers==4.57.1`
   (reference `setup/freeze/sglang_base_conda_env.txt`; the install commands of this env were not recorded). Then
   `bash sgl/scripts/make_overlay.sh`: a venv on top of it with a patched copy of the SGLang package (what each patch does is in
   that script's header). Reference: `setup/freeze/sgl_simlingo_overlay_venv.txt`.
7. **gdb.** conda package `gdb` 18.1 at `conda_envs/gdb` (creation command not recorded; `conda create -p <prefix>/conda_envs/gdb -c conda-forge gdb` should give it).
   Runs use `CARLA_GDB=3`: CARLA starts under gdb so that a crash leaves a stack in `carla.log`.
8. **Derived pieces.** `PY=<prefix>/conda_envs/simlingo/bin/python bash setup/build_local.sh` builds the patched CARLA tree,
   the evaluator copy `run/inst`, the single-route file and the 220-route queue, and prints the md5 of the patched CARLA binary
   and of the queue next to ours (compare by eye; it does not stop on a mismatch). It also adds the `import time` line that
   `run/tools/patch_inst.py` needs in `scenario_manager.py` and does not add itself.
9. System tools used by the driver: `nvidia-smi`, `pidstat` (sysstat), GNU coreutils.

Not part of a fresh install: the parity gate of the driver (`GATE=1`) replays 30 recorded policy inputs from
`results/2026-11-24w/dump` (70 MB, recorded on our machine, not in this repository). The launchers here pass `GATE=0`, and the
`cbat_w3.sh` of this repository asks for the dump only when `GATE=1` (one line changed against the file we ran).

## What was checked, and what was not

Checked on soyorin on 2026-12-17, CPU only: `build_local.sh`, run on a copy of this repository with links to our `carla0915`,
`simlingo` and `Bench2Drive`, gives an evaluator copy identical to the one in use, a patched CARLA binary and tree identical
to ours, and the same route and queue files.

Not checked: a from-scratch install of the environments (steps 3, 6, 7), any GPU run from a fresh clone, `relocate.sh` on a
second machine, `run/go_template.sh` on a GPU.

## TFv6 (second model, model inside the evaluator process)

`setup/as_run/lead_build_env.sh` (uv venv, Python 3.10, `kesai-labs/lead`), freeze `setup/freeze/lead151_venv.txt`, weights
`ln2697/transfuser-carla-123d` (`setup/as_run/dl_models_1216.sh`). Two things are needed for it to run here:

- `TF6_CLIENT=0915`: the LEAD venv ships carla client 0.9.16, which segfaults against the 0.9.15 server. The PyPI
  `carla==0.9.15` cp310 wheel has to be unpacked into `b2d/tmp/tf6_carla0915` (command not recorded).
- Thread limits, always: `WENV="OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 NUMBA_NUM_THREADS=1"`.
  Without `NUMBA_NUM_THREADS=1` every evaluator starts a Numba pool over all CPUs.

Route paths given to `run/tf6_one.sh` must be absolute.
