#!/bin/bash
# go_1217.sh : frame-path analysis chain (run/fr_drive.py), window Thu 2026-12-17 00:00-08:00 PST, soyorin GPU 0-3 (jp reserved).
# Started by hand after jp's "시작". Does not wait: outside the window, or with a GPU process on a selected GPU, it prints why and exits.
# FR_GPUS=0,1 limits the chain to those GPUs (only on jp's word). FR_ONLY=name,name runs single launches again under a new root:
#   FR_ROOT=fr2 FR_ONLY=V12k1 bash go_1217.sh
export TZ=America/Los_Angeles
B=/data/users/jinpyo/b2d; R=$B/results/2026-12-17/${FR_ROOT:-fr}; PY=/data/users/jinpyo/conda_envs/simlingo/bin/python
GPUS=${FR_GPUS:-0,1,2,3}
now=$(date +%s); s=$(date -d "2026-12-17 00:00" +%s); e=$(date -d "2026-12-17 07:45" +%s)
if [ $now -lt $s ] || [ $now -ge $e ]; then echo "outside the window ($(date)); not started"; exit 1; fi
if [ -e $R/started ]; then echo "$R already started ($(cat $R/started)); use FR_ROOT for another root"; exit 1; fi
busy=0
while IFS=, read -r idx uuid; do
  case ",$GPUS," in *",$idx,"*) ;; *) continue;; esac
  while IFS=, read -r u pid mem; do
    [ "$(echo $u)" = "$(echo $uuid)" ] || continue
    echo "GPU $idx: pid $pid $mem $(ps -o user=,etimes=,comm= -p $pid)"; busy=1
  done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader)
done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=",$GPUS," 'index(g, "," $1 ",") && $2 > 200 {print "GPU " $1 ": " $2 " MiB in use"}')
if [ $busy = 1 ] || [ -n "$used" ]; then echo "$used"; echo "a selected GPU is in use; not started"; exit 1; fi
mkdir -p $R; date > $R/started; ulimit -c 0
cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort | uniq -c > $R/governor.txt
FR_END=$e FR_GPUS=$GPUS nohup $PY -u $B/run/fr_drive.py $R > $R/chain.log 2>&1 &
echo "chain pid $! root $R governor: $(tr -s ' \n' ' ' < $R/governor.txt)"
