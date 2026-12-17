#!/bin/bash
# build_env.sh : python 3.10 venv for LEAD 1.5.1 (TFv6) under /data/users/jinpyo, CPU only. README steps with uv instead of micromamba.
set -ex
export UV_CACHE_DIR=/data/users/jinpyo/.uv_cache UV_PYTHON_INSTALL_DIR=/data/users/jinpyo/uv_python
W=/data/users/jinpyo/b2d/lead151
uv venv --python 3.10 $W/venv
cd $W/lead
VIRTUAL_ENV=$W/venv uv pip install -e "." --reinstall-package lead
$W/venv/bin/python -c "import torch, lead; print(torch.__version__, torch.version.cuda)"
echo BUILD_OK
