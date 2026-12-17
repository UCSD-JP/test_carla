#!/bin/bash
# tf6_one.sh : one TFv6 worker (LEAD 1.5.1 TransFuser) on our queue evaluator, window Thu 2026-12-17 00:00-08:00 PST, soyorin (jp reserved).
# Started by hand after jp's word. Does not wait: outside the window, or with a process on a selected GPU, it prints why and exits.
#   bash tf6_one.sh POLICY_GPU RENDER_GPU PORT ROUTES NAME
#     POLICY_GPU  GPU of the evaluator process. The TFv6 model runs inside that process on cuda:0 (no policy server): this is "P".
#     RENDER_GPU  GPU of the CARLA server the evaluator starts (-graphicsadapter): "R". Same number as POLICY_GPU = (P+R).
#     ROUTES      a route file (.xml), or a queue directory that holds queue.xml (routes are then claimed in file order)
#     NAME        output directory: results/2026-12-17/${TF6_ROOT:-tf6}/NAME (must not exist)
# Options (environment):
#   TF6_CKPT=dir         checkpoint directory with config.yaml and exactly one model*.pth (default resnet34_v1.5.0/seed0)
#   TF6_CLIENT=venv      carla client 0.9.16 of the LEAD venv (LEAD's own combination with a 0.9.15 server);
#                        0915 = client 0.9.15 (cp310 wheel unpacked in tmp/tf6_carla0915) first on PYTHONPATH
#   TF6_METRIC=0         1 = IS_BENCH2DRIVE=1: the agent rewrites viz/metric_info.json every tick (time grows with route length)
#   TF6_TYPECHECK=false  LEAD_RUNTIME_TYPE_CHECKING; LEAD's default is true (jaxtyping checks on every call)
#   TF6_CARLA=dir        CARLA directory (default carla0915_p1)
#   MAXT=0               tick cap per route (0 = whole route)
#   TF6_QSTATE=dir       queue state directory (default NAME/queue; one shared directory if several workers take one queue)
#   WENV="A=1 B=2"       extra environment of the evaluator
#   TF6_NOGATE=1, TF6_NOMON=1   set by tf6_multi.sh only: it checks the GPUs once and runs one dmon for all workers
# Written files: NAME/{arm.txt,eval.log,carla.log,phases.jsonl,ticks.csv,results.json,dmon.txt,gpu_apps.csv,driver.log,outcome.txt}.
# ticks.csv is the per-tick timing of our scenario_manager.py (sensor_wait, run_step, ... in ms).
export TZ=America/Los_Angeles CUDA_DEVICE_ORDER=PCI_BUS_ID
B=/data/users/jinpyo/b2d; RUN=$B/run; T=$B/tmp
if [ $# -ne 5 ]; then sed -n 2,20p "$0"; exit 1; fi
pg=$1; rg=$2; port=$3; routes=$4; name=$5
R=$B/results/2026-12-17/${TF6_ROOT:-tf6}; out=$R/$name
PY=$B/lead151/venv/bin/python
EVALQ=$RUN/inst/leaderboard/leaderboard/leaderboard_evaluator_q.py
AGENT=$B/lead151/lead/src/lead/evaluation/agents/transfuser/transfuser_agent.py
CKPT=${TF6_CKPT:-$B/dl/lead/ckpt/resnet34_v1.5.0/seed0}
CARLA=${TF6_CARLA:-$B/carla0915_p1}
CLIENT=${TF6_CLIENT:-venv}

die() { echo "$*; not started"; exit 1; }
case "$pg$rg" in [0-3][0-3]) ;; *) die "GPU numbers must be 0-3 (got $pg $rg)";; esac
case "$port" in ''|*[!0-9]*) die "PORT must be a number";; esac
case "$name" in ''|*[!A-Za-z0-9_.-]*) die "NAME: letters, digits, _ . - only";; esac
if [ -d "$routes" ]; then rf=$routes/queue.xml; queue=1; else rf=$routes; queue=0; fi
[ -f "$rf" ] || die "no route file $rf"
for f in $PY $EVALQ $AGENT $CKPT/config.yaml $CARLA/CarlaUE4.sh $T/tf6_bin/ffmpeg; do [ -e $f ] || die "missing $f"; done
[ "$(ls $CKPT/model*.pth 2>/dev/null | wc -l)" = 1 ] || die "$CKPT must hold exactly one model*.pth"
[ -d $T/tf6_hf/hub/models--timm--resnet34.a1_in1k ] || die "missing ResNet-34 weights in $T/tf6_hf/hub (the backbone asks for them at construction)"
PP=$RUN/inst/leaderboard:$RUN/inst/scenario_runner:$CARLA/PythonAPI/carla
case "$CLIENT" in
  venv) ;;
  0915) [ -d $T/tf6_carla0915/carla ] || die "missing $T/tf6_carla0915/carla"; PP=$T/tf6_carla0915:$PP;;
  *) die "TF6_CLIENT must be venv or 0915";;
esac
[ -e $out ] && die "$out exists"

# window gate and GPU gate (as go_1217.sh)
now=$(date +%s); s=$(date -d "2026-12-17 00:00" +%s); e=$(date -d "2026-12-17 07:45" +%s)
if [ $now -lt $s ] || [ $now -ge $e ]; then die "outside the window ($(date))"; fi
hard=$(( e - now ))
GPUS=$pg; [ $rg != $pg ] && GPUS=$pg,$rg
busy=0
while IFS=, read -r idx uuid; do
  case ",$GPUS," in *",$idx,"*) ;; *) continue;; esac
  while IFS=, read -r u pid mem; do
    [ "$(echo $u)" = "$(echo $uuid)" ] || continue
    echo "GPU $idx: pid $pid $mem $(ps -o user=,etimes=,comm= -p $pid)"; busy=1
  done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader)
done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=",$GPUS," 'index(g, "," $1 ",") && $2 > 200 {print "GPU " $1 ": " $2 " MiB in use"}')
if [ "${TF6_NOGATE:-0}" != 1 ] && { [ $busy = 1 ] || [ -n "$used" ]; }; then echo "$used"; die "a selected GPU is in use"; fi

mkdir -p $out || die "cannot create $out"
date > $out/started; ulimit -c 0
qenv="B2D_WORKER=$name"
if [ $queue = 1 ]; then qs=${TF6_QSTATE:-$out/queue}; mkdir -p $qs; qenv="$qenv B2D_ROUTE_QUEUE=$qs"; fi
cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort | uniq -c > $out/governor.txt
cat > $out/arm.txt <<EOF
model=TFv6 (LEAD 1.5.1 TransFuser, in-process on cuda:0) checkpoint=$CKPT
policy_gpu=$pg render_gpu=$rg port=$port routes=$rf queue=$queue max_ticks=${MAXT:-0}
carla=$CARLA client=$CLIENT is_bench2drive=${TF6_METRIC:-0} type_checking=${TF6_TYPECHECK:-false} extra_env=${WENV:-}
EOF

(
  trap '' HUP
  cd $out
  dm=; ga=
  if [ "${TF6_NOMON:-0}" != 1 ]; then
    nvidia-smi dmon -s pucm -d 1 -o T -i $GPUS > $out/dmon.txt 2>&1 & dm=$!
    ( while :; do nvidia-smi --query-compute-apps=timestamp,gpu_uuid,pid,used_memory --format=csv,noheader >> $out/gpu_apps.csv; sleep 20; done ) & ga=$!
  fi
  setsid timeout -k 30 $hard env $qenv ${WENV:-} PATH=$T/tf6_bin:$PATH PYTHONPATH=$PP \
      CARLA_ROOT=$CARLA WORK_DIR=$B/Bench2Drive SCENARIO_RUNNER_ROOT=$RUN/inst/scenario_runner \
      HF_HUB_CACHE=$T/tf6_hf/hub HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg LEAD_RUNTIME_TYPE_CHECKING=${TF6_TYPECHECK:-false} \
      CUDA_VISIBLE_DEVICES=$pg SAVE_PATH=$out/viz IS_BENCH2DRIVE=${TF6_METRIC:-0} BENCHMARK_ROUTE_ID=$name ROUTES=$rf \
      B2D_PHASE_LOG=$out/phases.jsonl B2D_TICK_CSV=$out/ticks.csv B2D_CARLA_LOG=$out/carla.log B2D_MAX_TICKS=${MAXT:-0} \
      B2D_START_WAIT=poll B2D_START_CAP=240 \
      $PY -u $EVALQ --routes=$rf --repetitions=1 --track=SENSORS \
      --checkpoint=$out/results.json --timeout=600 --agent=$AGENT --agent-config=$CKPT --traffic-manager-seed=0 \
      --port=$port --traffic-manager-port=$((port+10000)) --gpu-rank=$rg > $out/eval.log 2>&1 &
  ep=$!; echo $ep > $out/eval.pid
  echo "$(date) evaluator group $ep, wall limit $hard s"
  wait $ep; rc=$?
  echo "$(date) evaluator ended rc=$rc"
  # cleanup: only our own process groups (the evaluator's, and the CARLA groups it recorded in phases.jsonl)
  kill -TERM -- -$ep 2>/dev/null
  for sp in $(grep -o '"server_pid": [0-9]*' $out/phases.jsonl 2>/dev/null | grep -o '[0-9]*$'); do
    if [ -n "$(pgrep -g $sp -u $(id -u) -f "carla-rpc-port=")" ]; then
      echo "CARLA group $sp still alive: TERM, then KILL"; kill -TERM -- -$sp 2>/dev/null; sleep 5; kill -KILL -- -$sp 2>/dev/null
    fi
  done
  kill $dm $ga 2>/dev/null
  if grep -q -E "B2D_START_POLL_FAIL|Program received signal SIG(SEGV|ABRT|BUS|FPE|ILL)|Signal=11|Signal 11|timed out waiting|VK_ERROR|LowLevelFatalError|Fatal error" $out/carla.log 2>/dev/null; then oc=carla_crash
  elif [ $rc = 124 ] || [ $rc = 137 ]; then oc=wall_limit
  elif [ $rc != 0 ]; then oc=evaluator_rc_$rc
  else oc=done; fi
  echo $oc > $out/outcome.txt; echo "outcome $oc"
  [ -f $out/ticks.csv ] && awk -F, 'NR > 1 && $2 > 20 {n++; s += $6; r += $7; t += $12} END {if (n) printf "ticks %d (after tick 20), mean ms per tick: sensor_wait %.1f run_step %.1f total %.1f\n", n, s / n, r / n, t / n}' $out/ticks.csv
  sleep 10
  echo "GPU memory at the end (MiB): $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
  date > $out/ended
) > $out/driver.log 2>&1 < /dev/null &
echo "tf6 worker $name started (driver pid $!, wall limit $hard s); log $out/driver.log"
