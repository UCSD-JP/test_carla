# Setup

## Machine we measured on

soyorin: 4 NVIDIA H200 NVL (driver 620.70.06), Intel Xeon Platinum 8558 (192 logical CPUs), about 1 TB RAM,
Ubuntu 26.04.1, kernel 7.0.0-44, CPU governor schedutil, shared with other users. GPUs are used only inside reserved windows.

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
