#!/usr/bin/env bash
# soyorin conda like paladin: ~/miniconda3, envs and pkgs under /data/users/jinpyo. No GPU.
set -eo pipefail
B=/data/users/jinpyo/b2d
CONDA=$HOME/miniconda3
ENV=/data/users/jinpyo/conda_envs/simlingo
export CONDA_PKGS_DIRS=/data/users/jinpyo/conda_pkgs PIP_CACHE_DIR=/data/users/jinpyo/pip_cache TMPDIR=$B/tmp HF_HOME=$B/hf
mkdir -p $CONDA_PKGS_DIRS $PIP_CACHE_DIR $TMPDIR $HF_HOME
log(){ echo "$(date '+%F %T') $*"; }
log "== miniconda at $CONDA"
[ -x $CONDA/bin/conda ] || bash $B/dl/miniconda.sh -b -p $CONDA
source $CONDA/etc/profile.d/conda.sh
conda config --set auto_activate_base false
conda config --add pkgs_dirs /data/users/jinpyo/conda_pkgs
conda config --add envs_dirs /data/users/jinpyo/conda_envs
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1 || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >/dev/null 2>&1 || true
# (handoff copy: line removed here) it deleted a partial install of our first attempt under $B/miniconda3 and $B/envs/simlingo
log "== env from environment.yaml"
[ -x $ENV/bin/python ] || conda env create -p $ENV -f $B/simlingo/environment.yaml
conda activate $ENV
export PYTHONNOUSERSITE=1 PIP_USER=0
log "== torch"; pip install torch==2.2.0
log "== flash-attn"; pip install flash-attn==2.7.0.post2 --no-build-isolation || log "WARN flash-attn install failed"
log "== simlingo checkpoint"
python -c "from huggingface_hub import snapshot_download as s; s('RenzKa/simlingo', local_dir='$B/ckpt/simlingo')"
log "ckpt: $(du -sh $B/ckpt/simlingo | cut -f1)"; find $B/ckpt/simlingo -type f | grep -v "/\.cache/" | head -30
python -c "import torch,sys; print('torch',torch.__version__,'py',sys.version.split()[0])"
log "/data avail $(df -h /data | tail -1 | awk '{print $4}'), / avail $(df -h / | tail -1 | awk '{print $4}')"
log "D0 env done"
