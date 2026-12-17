#!/usr/bin/env bash
# Overlay venv for the SimLingo SGLang engine process (jp 12-01). No GPU.
# venv with --system-site-packages on top of conda_envs/vllm (sglang 0.5.8.post1, torch 2.9.1); a patched copy of the sglang
# package in the venv shadows the installed one, which stays unchanged. Patches (patch_sglang.py):
#   P1 io_struct: a 2-D torch tensor as input_embeds counts as one request (no Python float lists)
#   P2 schedule_batch: tensor input_embeds are concatenated with torch.cat instead of torch.tensor(nested lists)
#   P3 scheduler output: with SGL_HS_LAST_N=N, a prefill returns only the hidden states of its last N input positions
# then patch_sglang_v2.py (Codex review 1):
#   P3b hidden-state rows located by the extend lengths of all requests of the batch (stock offset skips non-requesting ones)
#   P4  model_runner casts input_embeds to the model dtype (stock: always bfloat16)
# then patch_sglang_v3.py: P5 extend lengths snapshot at run time for every batch; P3c P3b uses the snapshot (overlap scheduler)
# then patch_sglang_v4.py: P3d raise if the snapshot is missing (no silent fallback)
set -euo pipefail
BASE=/data/users/jinpyo/conda_envs/vllm
V=/data/users/jinpyo/venvs/sgl_simlingo
SRC=$BASE/lib/python3.10/site-packages
[ -e $V ] && { echo "$V exists; remove it by hand first"; exit 1; }
$BASE/bin/python -m venv --system-site-packages $V
DST=$V/lib/python3.10/site-packages
cp -a $SRC/sglang $DST/
cp -a $SRC/sglang-0.5.8.post1.dist-info $DST/
$V/bin/python "$(dirname "$0")/patch_sglang.py" $DST/sglang
$V/bin/python "$(dirname "$0")/patch_sglang_v2.py" $DST/sglang
$V/bin/python "$(dirname "$0")/patch_sglang_v3.py" $DST/sglang
$V/bin/python "$(dirname "$0")/patch_sglang_v4.py" $DST/sglang
$V/bin/python -c "import sglang, sys; print('sglang', sglang.__version__, sglang.__file__)"
