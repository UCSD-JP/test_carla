#!/bin/bash
# dl_models_1216.sh : download candidate second models (untrusted code and weights; nothing is run). TFv6 (LEAD), BridgeDrive, BLUE.
cd /data/users/jinpyo/b2d/dl; P=/data/users/jinpyo/conda_envs/simlingo/bin/python
[ -d lead/lead ] || git clone -q --depth 1 https://github.com/kesai-labs/lead lead/lead
[ -d blue/BLUE ] || git clone -q --depth 1 https://github.com/George-Ling3/BLUE blue/BLUE
[ -d bridgedrive/BridgeDrive ] || git clone -q --depth 1 https://github.com/shuliu-ethz/BridgeDrive bridgedrive/BridgeDrive
nice -n 19 $P -I -c "
from huggingface_hub import snapshot_download as s
s(\"ln2697/transfuser-carla-123d\", local_dir=\"lead/ckpt\"); print(\"tfv6 done\")
s(\"liushu-ethz/BridgeDrive\", local_dir=\"bridgedrive/ckpt\"); print(\"bridgedrive done\")
s(\"George-Ling/blue_gate\", local_dir=\"blue/gate\"); print(\"blue gate done\")"
echo "end $(date)"; du -sh lead/* blue/* bridgedrive/*
