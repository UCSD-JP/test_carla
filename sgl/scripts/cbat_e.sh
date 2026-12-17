#!/bin/bash
# cbat_e = cbat_sgl2 (12-01 driver) for the question: does the client's CUDA use on the render GPU cost evaluation time?
# Closed loop, route 25378, eval, SGLang-based servers on GPU 2/3, renderers on GPU 0/1 (the D layout of 12-01), K workers
# (default 16). The conditions differ only in the client (the evaluator process):
#   E0   client tensors on the render GPU, SimLingo model built in the client at every route load (as on 12-01)  layout pg:rg
#   E0n  render GPU, no model build in the client                                                                 layout pg:rg
#   E1n  GPU of the client's policy server, no model build                                                        layout pg:rg:pg
#   E2   host memory, no CUDA in the client: layout pg:rg:cpu -> CUDA_VISIBLE_DEVICES="" and B2D_CLIENT_DEVICE=cpu for the
#        evaluator process only (the evaluator starts CARLA with env -u CUDA_VISIBLE_DEVICES; servers have their own env)
#   E1   (not in the default ORDER) server GPU with the model build
# A C prefix on an ORDER token (CE0, CE0n, CE2; not in the default ORDER) runs that client condition in the C layout of 12-01:
# server and renderer of a worker on the same GPU (0-3), servers on all four GPUs. The run is named C<K>_<condition>.
# Readings: E0n vs E0 = not building the unneeded model; E1n vs E0n = where the client tensors are; E2 vs E0n = no CUDA path.
# Same in all conditions: client v4 with the segment log (B2D_SEG_CSV), front v2, thread limits T1, no MPS, MAXT, STAG, the
# evaluator's fixed 60 s wait after the CARLA start, server settings, servers restarted per condition, the work assignment.
# MODE=mk (default): fixed work. Every worker drives REPS routes of MAXT ticks (route 25378 ends by itself at 167 - 181 ticks,
#   so MAXT=160 gives every route the same number of ticks). No common start: workers start STAG s apart and drive as soon as
#   they are ready. Main result = makespan (first worker launch -> last route cleanup; start spacing, the 60 s wait, loads,
#   cleanups and restarts are inside). mk_summary.py writes per run mk_run.json and mk_workers.tsv (state timeline per worker)
#   and at the end attempts.tsv (every attempt, failed ones included) and summary_mk.tsv (valid runs only).
#   Failure rules, fixed before the run: a CARLA with a known crash line is started again with the routes its worker still
#   owes (2 times per worker at most; the time stays in the makespan). An attempt fails at once (FAILED_*) when a worker is
#   over that limit (FAILED_CRASH), when a route ends with an agent error or with fewer than MAXT ticks (FAILED_ROUTE: the
#   evaluator would go on to its next repetition and the worker could never reach REPS), when an evaluator ends without a
#   crash line or a server dies (FAILED_EXIT), at the deadline (FAILED_TIMEOUT), or when the servers do not start. A failed
#   attempt is tried once more under <name>_retry; after FAIL_MAX failed attempts in the main runs nothing more is started
#   (a CARLA stack trace comes first). An E2 attempt that fails the E2 check is FAILED_E2_CUDA (e2_flag E2_CUDA_STATE, E2_NO_SAMPLE or E2_NO_LOAD_LINE): tried once
#   more, counted on its own (not in FAIL_MAX); after 2 such attempts no further E2 run is started.
#   CUT_HARD_STOP = the attempt was cut by the window end (the servers took so long that the run could not finish, or the
#   hard stop came first): not valid, not a failure, no retry.
#   A run is valid only with status OK, every worker with exactly REPS completed routes and no e2_flag; the other attempts
#   stay in attempts.tsv with their reason and time.
# MODE=win: the 12-01 measurement (all workers driving, then a WIN_S window); for cause analysis only.
# Gate first (GATE=1; always in the win form, one worker): G1 as E0 with B2D_REC_DIR (120 steps of the first route load);
# G2 client_equiv.py replay on cuda (must reproduce its own recording), on cuda without the model build, and on cpu with
# CUDA_VISIBLE_DEVICES=""; G3 one worker as E2 in the closed loop; G4 one worker as E1n in the closed loop.
# E2 runs only when G2 (cuda, cpu) and G3 pass (E2_FORCE=1 overrides); E0n and E1n only when G2 (cuda, cuda without the model
# build) and G4 pass (N_FORCE=1 overrides); a forced run carries that in driver.log.
# Required env: EXPECT_GOV, RES_DAY (results/<RES_DAY>/<TAG>), WIN_START and WIN_END ('YYYY-MM-DD HH:MM', Pacific time).
# New work starts until WIN_END - 40 min (retry grace - 28 min); every process is killed at WIN_END - 15 min; a makespan run
# starts only when its deadline lies before that (checked before the server start with 180 s kept for it, and again after
# it). The deadline is mk_dl s after the last launch plus one STAG (the launch loop waits STAG s after every worker).
# Optional env: MODE=mk, K=16, REPS=4, MAXT=160 (win: 1200), STAG=12, FAIL_MAX=3, ORDER="E0 E0n E1n E2 E2 E1n E0n E0" (the
# second occurrence of an arm is named <name>_p2), GATE=1, SEG=1, WIN_S=60, FRONT_VER=v2|v1, E2_FORCE=0, N_FORCE=0, RESPAWN=1.
# ORDER tokens: E0 E0n E1n E2 E1 and CE0 CE0n CE2, each with an optional _ns suffix (that run without the segment log, to see
# what the log costs).
# MODE=win with RESPAWN=1: a CARLA with a known crash line before the measurement window is started again (2 times per
# worker at most; an evaluator that exits without such a line still fails the condition) and the window starts only after
# every worker has 80 ticks. In both modes the dead worker's files are in <worker>_crash<n>, respawn.txt lists them.
# client_cuda_end.txt (every condition): per worker, NVIDIA device files held by the evaluator's python process and its
# memory in nvidia-smi (win: at the end of the window; mk: once the worker has 20 ticks, again after a restart);
# an E2 condition with anything but 0 / 0 (or a worker without a sample, or a v4 log line with CUDA state) is flagged
# (e2_flag, status FAILED_E2_CUDA) and is not a valid E2 run.
set -uo pipefail
export TZ=America/Los_Angeles CUDA_DEVICE_ORDER=PCI_BUS_ID
: "${EXPECT_GOV:?set EXPECT_GOV=performance|schedutil}"; PIN=${PIN:-0}
: "${RES_DAY:?set RES_DAY, e.g. 2026-12-03e}" "${WIN_START:?set WIN_START='YYYY-MM-DD HH:MM' (Pacific time)}" "${WIN_END:?set WIN_END='YYYY-MM-DD HH:MM' (Pacific time)}"
B=/data/users/jinpyo/b2d; RUN=$B/run; RES=$B/results/$RES_DAY/${TAG:-e}; mkdir -p $RES; PY=/data/users/jinpyo/conda_envs/simlingo/bin/python
export CARLA_ROOT=$B/carla0915 WORK_DIR=$B/Bench2Drive SCENARIO_RUNNER_ROOT=$RUN/inst/scenario_runner HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$RUN/pyshim:$RUN/inst/leaderboard:$RUN/inst/scenario_runner:$CARLA_ROOT/PythonAPI/carla:$B/simlingo:$B/simlingo/team_code:$RUN/agents
CKPT=$B/ckpt/simlingo/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt
AGENT_PROBE=$RUN/agents/simlingo_ab_probe_v3.py; AGENT_CLIENT=$RUN/agents/simlingo_batch_client_v4.py
SERVER=$RUN/tools/simlingo_batch_server_v3.py; DUMP=$B/results/2026-11-24w/dump
AGENT=$AGENT_PROBE
SGL=$B/sgl/scripts; SGLPY=/data/users/jinpyo/venvs/sgl_simlingo/bin/python; MODEL=$B/sgl/qwen2_simlingo_merged; MODEL_FP32=$B/sgl/qwen2_simlingo_merged_fp32; SRV_IMPL=${SRV_IMPL:-sgl}
FRONT_VER=${FRONT_VER:-v2}; WIRE=; FRONT=$SGL/simlingo_sgl_front_v2.py; [ $FRONT_VER = v1 ] && { FRONT=$SGL/simlingo_sgl_front.py; WIRE=v3; }
WIN_S=${WIN_S:-60}; SEG=${SEG:-1}; REC=0; XENV=""; LAST_O=
MODE=${MODE:-mk}; REPS=${REPS:-4}; FAIL_MAX=${FAIL_MAX:-3}; STAG_E=${STAG:-12}; MAXT_E=${MAXT:-}; NFAIL=0; E2BAD=0; REPS_NOW=; ARM=; PASS=; CE=
case $MODE in mk|win) ;; *) echo "MODE=$MODE: mk or win"; exit 1;; esac
WSTART=$(date -d "$WIN_START" +%s) && WEND=$(date -d "$WIN_END" +%s) || { echo "bad WIN_START / WIN_END"; exit 1; }
[ $(( WEND - WSTART )) -ge 3600 ] && [ $(( WEND - WSTART )) -le 43200 ] || { echo "window length outside 1 - 12 h; exit"; exit 1; }
LAST=$(( WEND - 2400 )); LAST2=$(( WEND - 1680 )); HARD=$(( WEND - 900 ))
RESPAWN=${RESPAWN:-1}; PREP_TICKS=${PREP_TICKS:-$([ $RESPAWN = 1 ] && echo 80 || echo 20)}; PREP_S=$([ $RESPAWN = 1 ] && echo 900 || echo 600)
CORES=(${PIN_CORES:-$(seq 2 23)})
log(){ echo "$(date '+%F %T %Z') $*" | tee -a $RES/driver.log
  case "${ARM:-}:$*" in ?*:SKIP\ *) printf '%s\t%s\t%s\t%s\n' "$(date +%s.%N)" "$ARM" "${PASS:-}" "$*" >> $RES/skipped.tsv;; esac; }
now(){ date +%s; }
[ $(now) -ge $WSTART ] && [ $(now) -lt $LAST ] || { echo "outside the window ($WIN_START - $(date -d @$LAST "+%F %H:%M %Z") for new work); exit"; exit 1; }
LK=$B/results/.cbat_e.pid; op=$(cat $LK 2>/dev/null)
[ -n "$op" ] && grep -q "cbat_e" /proc/$op/cmdline 2>/dev/null && { echo "another cbat_e runs (pid $op); exit"; exit 1; }
echo $$ > $LK
for f in $SGL/mk_summary.py $RUN/tools/cpuwatch.sh $RUN/tools/client_equiv.py $FRONT $AGENT_PROBE $AGENT_CLIENT $RUN/agents/model_mode.py $SERVER $RUN/tools/kv_replay.py $RUN/agents/simlingo_kv_probe.py \
         $RUN/tools/sampler.py $CKPT $RUN/routes/r25378.xml $SGL/sgl_engine.py $SGL/simlingo_sgl_front.py $SGL/sgl_common.py $SGL/sgl_bench.py $SGL/sgl_gate.py $SGLPY $MODEL/model.safetensors $MODEL_FP32/model.safetensors; do [ -e $f ] || { echo "missing $f; exit"; exit 1; }; done
gov(){ cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort | uniq -c; }
gov_ok(){ [ "$(cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor | sort -u)" = "$EXPECT_GOV" ]; }
declare -a PGIDS=() SRVPIDS=() PERFS=(); DM=; GQ=; SRVDIRS=""
declare -A LA_CG=() LA_RG=() LA_PORT=() LA_WENV=() RS_N=()
gpu_ok(){ local g used apps; for g in "$@"; do used=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  apps=$(nvidia-smi -i $g --query-compute-apps=pid,process_name --format=csv,noheader | grep -v nvidia-cuda-mps-server | grep -c .); [ "$used" -lt 1000 ] && [ $apps -eq 0 ] || return 1; done; }
others(){ ps -eo user:16,pid,pcpu,rss,etime,comm --no-headers --sort=-pcpu | awk -v me=$(id -un) '$1!=me && $3>5' | head -20; uptime; free -g | head -2; }
mine(){ [ "$(stat -c %U /proc/$1 2>/dev/null)" = "$(id -un)" ]; }
killcarla(){ local d=$1 sp; for sp in $(grep -o '"server_pid": [0-9]*' $d/phases.jsonl 2>/dev/null | awk '{print $2}'); do
    pgrep -g $sp -u $(id -u) -f "CarlaUE4" > /dev/null 2>&1 && kill -KILL -- -$sp 2>/dev/null; done; }
launch(){ # out cuda_gpu render_gpu port reps [env...]; per-worker extra env in WENV
  local out=$1 g=$2 rg=$3 port=$4 reps=$5 sx=""; shift 5; mkdir -p $out/viz; date +%s.%N > $out/t_launch
  [ $SEG = 1 ] && sx="B2D_SEG_CSV=$out/seg.csv"; [ $REC = 1 ] && sx="$sx B2D_REC_DIR=$out/rec B2D_REC_STEPS=120"
  ( cd $B/simlingo && exec setsid timeout -k 30 $(( HARD - $(now) )) env "$@" ${WENV:-} $sx B2D_GEN_CSV=$out/gen.csv \
      B2D_MODE_LOG=$CUR_O/mode.jsonl B2D_MAX_TICKS=${MAXT:-400} B2D_TID_FILE=$out/tid \
      CUDA_VISIBLE_DEVICES=$g SAVE_PATH=$out/viz/ ROUTES=$RUN/routes/r25378.xml B2D_PHASE_LOG=$out/phases.jsonl B2D_TICK_CSV=$out/ticks.csv B2D_CARLA_LOG=$out/carla.log \
      $PY -u $RUN/inst/leaderboard/leaderboard/leaderboard_evaluator.py --routes=$RUN/routes/r25378.xml --repetitions=$reps --track=SENSORS \
      --checkpoint=$out/results.json --timeout=600 --agent=$AGENT --agent-config=$CKPT --traffic-manager-seed=0 \
      --port=$port --traffic-manager-port=$((port+10000)) --gpu-rank=$rg > $out/eval.log 2>&1 ) &
  LAST_PID=$!; PGIDS+=($LAST_PID); echo $LAST_PID > $out/eval.pid; }
respawn(){ # O worker [env...] : the dead worker's files move to <worker>_crash<n>; the new one gets port + 10 n
  local O=$1 w=$2 n; shift 2; n=$(( ${RS_N[$w]:-0} + 1 )); RS_N[$w]=$n
  killgrp $O/$w; mv $O/$w $O/${w}_crash$n
  WENV=${LA_WENV[$w]}; launch $O/$w "${LA_CG[$w]}" ${LA_RG[$w]} $(( ${LA_PORT[$w]} + 10 * n )) ${REPS_NOW:-30} "$@"; WENV=""
  [ $w = victim ] && VS=$LAST_PID
  echo "$w $n tick=$(ticks $O/${w}_crash$n) $(date +%s)" >> $O/respawn.txt
  log "  respawn $w (CARLA died after $(ticks $O/${w}_crash$n) ticks of that process), attempt $n${REPS_NOW:+, $REPS_NOW routes left}"; }
ticks(){ local n; n=$(wc -l < $1/ticks.csv 2>/dev/null || echo 0); echo $(( n > 0 ? n - 1 : 0 )); }
lasttick(){ tail -1 $1/ticks.csv 2>/dev/null | awk -F, -v c=$(head -1 $1/ticks.csv 2>/dev/null | tr ',' '\n' | grep -n '^t_end$' | cut -d: -f1) '{print (c ? $c : 0)}'; }
crashed(){ grep -qsE "Signal=11|Signal 11|timed out waiting|VK_ERROR|LowLevelFatalError|Fatal error" $1/carla.log; }
cuda_state(){ # O workers... : "<worker> <NVIDIA device files of the evaluator's python process> <its MiB in nvidia-smi>" per worker
  local O=$1 w p n m apps; shift; apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null)
  for w in "$@"; do p=$(mainpid $(cat $O/$w/eval.pid 2>/dev/null) 2>/dev/null); [ -n "$p" ] || { echo "$w nopid nopid"; continue; }
    n=$(ls -l /proc/$p/fd 2>/dev/null | grep -c "/dev/nvidia"); m=$(echo "$apps" | awk -F', *' -v p=$p '$1 == p {s += $2} END {print s + 0}')
    echo "$w $n $m"; done; }
cuda_clean(){ # O : every worker "0 0" in client_cuda_end.txt, and every v4 line of every eval.log (route loads and route ends) without CUDA state
  local O=$1 f; [ -s $O/client_cuda_end.txt ] && ! awk '$2 != "0" || $3 != "0" {b = 1} END {exit !b}' $O/client_cuda_end.txt || return 1
  for f in $O/victim/eval.log $O/victim_crash*/eval.log $O/int_*/eval.log; do [ -e $f ] || continue
    case $f in *_crash*) ;; *) grep -q "\[batch_client\] v4 load=" $f || return 1;; esac   # a respawned worker's old log may end before its first load line
    v4_cuda $f && return 1; done; return 0; }
v4_cuda(){ # eval.log : true when a v4 line (route load, route end, step sample) shows CUDA state in the client; one process, so pipefail and SIGPIPE cannot hide a line
  awk '/\[batch_client\] v4 (load|destroy|step)/ && !/cuda_initialized=0 nvidia_fds=0/ {f = 1; exit} END {exit !f}' "$1"; }
mainpid(){ pgrep -s $1 -f "leaderboard_evaluator.py" | while read p; do [ "$(cat /proc/$p/comm 2>/dev/null)" = python ] && echo $p; done | head -1; }
killgrp(){ local out=$1 p; p=$(cat $out/eval.pid 2>/dev/null)
  [ -n "$p" ] && mine $p && { kill -TERM -- -$p 2>/dev/null; sleep 5; kill -KILL -- -$p 2>/dev/null; }
  killcarla $out; }
MPSDIR=/data/users/jinpyo/mps; mkdir -p $MPSDIR/pipe $MPSDIR/log
MPSENV="CUDA_MPS_PIPE_DIRECTORY=$MPSDIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPSDIR/log"
MPS_OK=
mps_on(){ # with ONLY set, only when it names an R or X pair
  [ -z "${ONLY:-}" ] || [[ " $ONLY " =~ \ [RX][0-9]+b?\  ]] || return 0
  CUDA_VISIBLE_DEVICES=${1:-0} CUDA_MPS_PIPE_DIRECTORY=$MPSDIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPSDIR/log nvidia-cuda-mps-control -d; sleep 3
  MPS_CTL=$(pgrep -n -u $(id -u) -f '[n]vidia-cuda-mps-control -d')
  if [ -n "$MPS_CTL" ]; then MPS_MINE=1; MPS_OK=1; log "  MPS daemon on: pid $MPS_CTL $(tr '\0' ' ' < /proc/$MPS_CTL/cmdline)"
  else MPS_OK=; log "  MPS daemon did not start; MPS conditions skipped"; fi; }
mps_off(){ [ -n "${MPS_MINE:-}" ] || return 0; local kids=""; [ -n "${MPS_CTL:-}" ] && kids=$(pgrep -P $MPS_CTL)
  echo quit | CUDA_MPS_PIPE_DIRECTORY=$MPSDIR/pipe nvidia-cuda-mps-control; sleep 5
  local p; for p in ${MPS_CTL:-} $kids; do mine $p && grep -qa "nvidia-cuda-mps" /proc/$p/cmdline 2>/dev/null && kill -KILL $p 2>/dev/null; done; sleep 1
  local left=""; for p in ${MPS_CTL:-} $kids; do [ -e /proc/$p ] && left="$left $p"; done
  MPS_MINE=; MPS_OK=; MPS_CTL=; log "  MPS daemon off${left:+ (still alive:$left)}"; }
srv_on(){ # outdir mode gpu... : one policy server per GPU, client socket $RUN/bsock_g<gpu>; SRV_IMPL=v3 (batch server v3) | sgl (engine + front)
  local O=$1 md=$2 g t0 ok=1 mk; shift 2; SRVPIDS=(); SRVDIRS=""
  [ $SRV_IMPL = sgl ] && [ $md != eval ] && { log "  sgl needs eval mode (merged LoRA)"; return 1; }
  for g in "$@"; do mkdir -p $O/srv_g$g; rm -f $RUN/bsock_g$g $RUN/esock_g$g $O/srv_g$g/server.log $O/srv_g$g/tid
    if [ $SRV_IMPL = sgl ]; then
      ( cd $B/sgl && exec setsid timeout -k 10 $(( HARD - $(now) )) env -u PYTHONPATH CUDA_VISIBLE_DEVICES=$g SGL_MEM=${SGL_MEM:-0.2} SGL_HS_LAST_N=30 \
          $SGLPY -u $SGL/sgl_engine.py $MODEL $RUN/esock_g$g $O/srv_g$g/engine.csv > $O/srv_g$g/engine.log 2>&1 ) &
      SRVPIDS+=($!)
      ( cd $B/simlingo && exec setsid timeout -k 10 $(( HARD - $(now) )) env $T1 B2D_MODEL_MODE=$md B2D_MODE_LOG=$O/mode.jsonl CUDA_VISIBLE_DEVICES=$g \
          B2D_TID_FILE=$O/srv_g$g/tid $PY -u $FRONT $CKPT $RUN/bsock_g$g $O/srv_g$g/server.csv $RUN/esock_g$g > $O/srv_g$g/server.log 2>&1 ) &
    else
      ( cd $B/simlingo && exec setsid timeout -k 10 $(( HARD - $(now) )) env $T1 B2D_MODEL_MODE=$md B2D_MODE_LOG=$O/mode.jsonl CUDA_VISIBLE_DEVICES=$g \
          B2D_TID_FILE=$O/srv_g$g/tid $PY -u $SERVER $CKPT $RUN/bsock_g$g $O/srv_g$g/server.csv > $O/srv_g$g/server.log 2>&1 ) &
    fi
    SRVPIDS+=($!); SRVDIRS="$SRVDIRS $O/srv_g$g"; done
  [ $SRV_IMPL = sgl ] && mk="sgl_front\] ready" || mk="batch_server\] ready"
  t0=$(now); for g in "$@"; do
    while ! grep -q "$mk" $O/srv_g$g/server.log 2>/dev/null && [ $(( $(now) - t0 )) -lt 600 ] && srv_alive; do sleep 2; done
    grep -q "$mk" $O/srv_g$g/server.log && [ -s $O/srv_g$g/tid ] || ok=0; done
  [ $ok = 1 ] || { log "  srv ($SRV_IMPL) failed on some GPU (see $O/srv_g*/server.log, engine.log)"; srv_off; return 1; }
  echo "$SRV_IMPL $(basename $FRONT)" > $O/srv_impl.txt
  local pl=""; for g in "${SRVPIDS[@]}"; do pl="$pl $(pgrep -s $g | tr '\n' ' ')"; done
  pidstat -u -h -p $(echo $pl | tr ' ' ',') 1 > $O/srv_pidstat.txt 2>&1 & SPS=$!
  SRV_UP=1; AGENT=$AGENT_CLIENT; log "  servers ($SRV_IMPL) up on GPU [$*] pgids [${SRVPIDS[*]}] after $(( $(now) - t0 ))s"; }
srv_alive(){ local p; for p in "${SRVPIDS[@]:-}"; do [ -n "$p" ] && kill -0 $p 2>/dev/null || return 1; done; }
srv_off(){ local p; for p in "${SRVPIDS[@]:-}"; do [ -n "$p" ] && mine $p && kill -TERM -- -$p 2>/dev/null; done; sleep 3
  for p in "${SRVPIDS[@]:-}"; do [ -n "$p" ] && mine $p && kill -KILL -- -$p 2>/dev/null; done; kill ${SPS:-} 2>/dev/null; SPS=; rm -f $RUN/bsock_g? $RUN/esock_g?; SRVPIDS=(); SRVDIRS=""; SRV_UP=; AGENT=$AGENT_PROBE; }
perf_off(){ local p; for p in "${PERFS[@]:-}"; do [ -n "$p" ] && kill -INT $p 2>/dev/null; done
  for p in "${PERFS[@]:-}"; do [ -n "$p" ] && wait $p 2>/dev/null; done; PERFS=(); }
cleanup_all(){ local p d; perf_off; for p in "${PGIDS[@]:-}" "${SRVPIDS[@]:-}"; do [ -n "$p" ] && mine $p && kill -KILL -- -$p 2>/dev/null; done
  [ -n "${CUR_O:-}" ] && for d in $CUR_O/*/; do killcarla $d; done
  PGIDS=(); SRVPIDS=(); rm -f $RUN/bsock_g? $RUN/esock_g?; kill ${SPS:-} 2>/dev/null; pkill -u $(id -u) -f "[s]ampler.py $RES" ; kill ${DM:-} ${GQ:-} ${CW:-} 2>/dev/null; }
trap 'log "signal; cleaning own processes"; cleanup_all; [ -n "${MPS_MINE:-}" ] && mps_off; exit 1' TERM INT HUP
tgid(){ awk '/^Tgid/{print $2}' /proc/$1/status 2>/dev/null; }
perf_on(){ # dir tid : per-second counters on one thread until perf_off
  local d=$1 T=$2; python3 -c 'import time;print(time.time(),time.monotonic())' > $d/perf_t0.txt
  perf stat -I 1000 --no-inherit -t $T -x, -e task-clock,cycles,ref-cycles,instructions,context-switches,cpu-migrations -o $d/perf.csv &
  PERFS+=($!); }
pin_model_threads(){ # O dirs... : pin tid in <dir>/tid to CORES[i]; check every thread of its process
  local O=$1 d i=0 T P a bad=0 tp t; shift
  for d in "$@"; do T=$(cat $d/tid 2>/dev/null); [ -n "$T" ] || { bad=1; continue; }
    taskset -pc ${CORES[$i]} $T >> $O/pin_check.txt 2>&1; echo "pinned $(basename $d) tid $T -> ${CORES[$i]}" >> $O/pin_check.txt; i=$((i+1)); done
  sleep 1; i=0
  for d in "$@"; do T=$(cat $d/tid 2>/dev/null); P=$(tgid $T); [ -n "$P" ] || { bad=1; continue; }
    for tp in /proc/$P/task/*; do t=${tp##*/}; a=$(awk '/Cpus_allowed_list/{print $2}' $tp/status 2>/dev/null)
      echo "$(basename $d) pid=$P tid=$t comm=$(cat $tp/comm 2>/dev/null) allowed=$a" >> $O/pin_check.txt
      if [ $t = $T ]; then [ "$a" = "${CORES[$i]}" ] || bad=1; else [ "$a" = "${CORES[$i]}" ] && bad=1; fi; done; i=$((i+1)); done
  return $bad; }
probe(){ # outdir pid
  local o=$1 P=$2; mkdir -p $o
  ps -L -p $P -o pid,tid,psr,pcpu,stat,comm,wchan:32 --sort=-pcpu > $o/ps_L_start.txt 2>&1
  pidstat -t -p $P 1 $WIN_S > $o/pidstat.txt 2>&1
  ps -L -p $P -o pid,tid,psr,pcpu,stat,comm,wchan:32 --sort=-pcpu > $o/ps_L_end.txt 2>&1; }
mk_py(){ env -u PYTHONPATH $PY $SGL/mk_summary.py "$@"; }
mk_dl(){ echo $(( 2 * (60 + REPS * (40 + MAXT * 6 / 10)) )); }   # s after the last launch: 2 x (60 s start wait + REPS x (load about 40 s + MAXT ticks at 0.6 s))
fits(){ # workers [seconds kept for the server start, default 180] : MODE=mk, the launches (STAG s after every worker) and the deadline must end before the hard stop
  [ $MODE != mk ] || [ $(( $(now) + ${2:-180} + STAG * $1 + 20 + $(mk_dl) )) -le $(( HARD - 60 )) ]; }
mk_run(){ # O "workers" [env...] : MODE=mk, every worker drives REPS routes of MAXT ticks (fixed work, the same in all conditions); sets STATUS
  local O=$1 ws="$2" w n b dn why="" ok t0 dl cs cr cut=0; shift 2; t0=$(now); dl=$(( t0 + $(mk_dl) )); [ $dl -le $(( HARD - 60 )) ] || { dl=$(( HARD - 60 )); cut=1; }
  local -A CS=(); : > $O/client_cuda_end.txt
  while :; do ok=1; dn=$(mk_py --done $O $MAXT 2>> $O/mk_summary.err)
    for w in $ws; do n=$(echo "$dn" | awk -v w=$w '$1 == w {print $2}'); n=${n:-0}; b=$(echo "$dn" | awk -v w=$w '$1 == w && $3 > 0 {print $4}')
      [ -n "${CS[$w]:-}" ] || [ $(ticks $O/$w) -lt 20 ] || { cs=$(cuda_state $O $w); case "$cs" in *nopid*) ;; *) echo "$cs" >> $O/client_cuda_end.txt; CS[$w]=1;; esac; }
      [ $n -ge $REPS ] && [ -z "$b" ] && continue; ok=0; cr=0   # a route error counts even beside REPS completed routes
      if crashed $O/$w; then cr=1; dn=$(mk_py --done $O $MAXT 2>> $O/mk_summary.err)   # count again: the list above may be older than the crash line
        n=$(echo "$dn" | awk -v w=$w '$1 == w {print $2}'); n=${n:-0}; b=$(echo "$dn" | awk -v w=$w '$1 == w && $3 > 0 {print $4}'); fi
      if [ -n "$b" ]; then why="$why route_error:$w:$b$([ $cr = 1 ] && echo +carla_died)"   # a route ended with an agent error or short (in any process of this worker): this worker can no longer reach REPS; a CARLA crash line beside it does not turn the attempt into a restart
      elif [ $n -ge $REPS ]; then :   # finished between the two counts
      elif [ $cr = 1 ]; then   # a known CARLA crash line: start again with the routes this worker still owes
        if [ $RESPAWN = 1 ] && [ ${RS_N[$w]} -lt 2 ]; then REPS_NOW=$(( REPS - n )); respawn $O $w "$@"; REPS_NOW=; CS[$w]=; else why="$why crash:$w"; fi
      elif ! kill -0 $(cat $O/$w/eval.pid) 2>/dev/null; then   # the evaluator ended without a crash line: finished since the count above, or an unknown failure
        n=$(mk_py --done $O $MAXT 2>> $O/mk_summary.err | awk -v w=$w '$1 == w {print $2}'); [ ${n:-0} -ge $REPS ] || why="$why exited:$w"; fi; done
    [ -n "${SRV_UP:-}" ] && ! srv_alive && why="$why server_dead"
    [ -n "$why" ] && { case "$why" in *crash:*) STATUS=FAILED_CRASH;; *route_error:*) STATUS=FAILED_ROUTE;; *) STATUS=FAILED_EXIT;; esac; break; }
    [ $ok = 1 ] && { STATUS=OK; break; }
    [ $(now) -ge $dl ] && { if [ $cut = 1 ]; then STATUS=CUT_HARD_STOP; why="cut by the hard stop $(( $(now) - t0 ))s after the last launch, before the deadline of $(mk_dl) s"
      else STATUS=FAILED_TIMEOUT; why="work not finished $(( $(now) - t0 ))s after the last launch"; fi; break; }
    sleep 5; done
  for w in $ws; do [ -n "${CS[$w]:-}" ] || echo "$w nosample nosample" >> $O/client_cuda_end.txt; done   # no live process seen after 20 ticks: not a clean E2 sample
  date +%s.%N > $O/mk_end.txt; nvidia-smi > $O/nvidia_smi_end.txt 2>&1
  log "  mk run: $STATUS${why:+ ($why)}, $(( $(now) - t0 ))s after the last launch; completed routes per worker [$(mk_py --done $O $MAXT 2>> $O/mk_summary.err | awk '{printf "%s ", $2}')] of $REPS"; }
cond_once(){ # O "pg:rg ..." [env...] ; sets STATUS
  local O=$1 lay="$2"; shift 2; mkdir -p $O; CUR_O=$O; STATUS=
  local gs; gs=$(echo $lay | tr ' :' '\n\n' | grep -E '^[0-9]+$' | sort -u | tr '\n' ' ')
  [ -n "${SRV_UP:-}" ] || gpu_ok $gs || { log "SKIP $(basename $O): GPU(s) $gs not free"; STATUS=SKIP; return; }
  log "COND $(basename $O) layout(model:render[:client])=[$lay] agent=$(basename $AGENT) pin=$PIN env=[$*]"
  others > $O/others_start.txt 2>&1; gov > $O/gov.txt
  nvidia-smi dmon -s puct -d 1 -o DT > $O/dmon.txt 2>&1 & DM=$!
  nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks_event_reasons.active,power.draw,temperature.gpu --format=csv -lms 1000 > $O/gpuq.csv 2>&1 & GQ=$!
  rm -f $O/samp/STOP; mkdir -p $O/samp; nohup setsid $PY $RUN/tools/sampler.py $O/samp > $O/samp/sampler.out 2>&1 < /dev/null & local SP=$!
  local i=0 pr pg rg cg w ws="" VS
  local rest cc reps_l=30; [ $MODE = mk ] && { reps_l=$REPS; echo "reps=$REPS maxt=$MAXT stag=$STAG k=$(echo $lay | wc -w)" > $O/mk_params.txt; }
  date +%s.%N > $O/launch_start.txt
  for pr in $lay; do pg=${pr%%:*}; rest=${pr#*:}; rg=${rest%%:*}; cc=${rest#*:}; cg=$pg; WENV=""
    [ -n "${SRV_UP:-}" ] && { WENV="B2D_BATCH_SOCK=$RUN/bsock_g$pg${WIRE:+ B2D_WIRE=$WIRE}"; cg=$cc; }   # client CUDA work on its client GPU (default: render GPU)
    [ "$cg" = cpu ] && { cg=""; WENV="$WENV B2D_CLIENT_DEVICE=cpu"; }                                          # E2: no GPU visible to the evaluator process
    w=$([ $i = 0 ] && echo victim || echo int_$i); LA_CG[$w]=$cg; LA_RG[$w]=$rg; LA_PORT[$w]=$((27000+i*100)); LA_WENV[$w]=$WENV; RS_N[$w]=0
    launch $O/$w "$cg" $rg ${LA_PORT[$w]} $reps_l "$@"; [ $i = 0 ] && VS=$LAST_PID; ws="$ws $w"; i=$((i+1)); sleep ${STAG:-8}; done
  WENV=""
  if [ $MODE = mk ]; then mk_run $O "$ws" "$@"; else
  local t0=$(now) ok=0 why=""
  while :; do ok=1; [ $(ticks $O/victim) -ge 30 ] || ok=0
    for w in $ws; do [ $(ticks $O/$w) -ge $PREP_TICKS ] || ok=0
      if crashed $O/$w && [ $RESPAWN = 1 ] && [ ${RS_N[$w]} -lt 2 ]; then respawn $O $w "$@"; ok=0; continue; fi
      crashed $O/$w && why="$why crash:$w"; kill -0 $(cat $O/$w/eval.pid) 2>/dev/null || why="$why exited:$w"; done
    [ -n "${SRV_UP:-}" ] && ! srv_alive && why="$why server_dead"
    [ -n "$why" ] && { STATUS=FAILED_CRASH; break; }
    [ $ok = 1 ] && break
    [ $(( $(now) - t0 )) -ge $PREP_S ] && { STATUS=FAILED_TIMEOUT; why="not all driving after ${PREP_S}s"; break; }
    sleep 5; done
  log "  prep $(( $(now) - t0 ))s: ${STATUS:-all driving}${why:+ ($why)}"
  if [ -z "$STATUS" ]; then
    # model threads: agent model threads in R/X, server main threads in C/D
    local mdirs="" d
    if [ -n "${SRV_UP:-}" ]; then mdirs="$SRVDIRS"; else for w in $ws; do mdirs="$mdirs $O/$w"; done; fi
    if [ $PIN = 1 ]; then pin_model_threads $O $mdirs || { STATUS=FAILED_PIN; log "  pin check FAILED (pin_check.txt)"; }; fi
  fi
  if [ -z "$STATUS" ]; then
    sleep 10
    for d in $mdirs; do [ -s $d/tid ] && perf_on $d $(cat $d/tid); done
    nvidia-smi > $O/nvidia_smi_mid.txt 2>&1; date +%s.%N > $O/window_start.txt
    local P; P=$(mainpid $VS); log "  window: victim ticks=$(ticks $O/victim) pid=$P perf on [$(echo $mdirs | wc -w)] threads"
    [ -n "$P" ] && probe $O/probe $P || sleep $WIN_S
    date +%s.%N > $O/window_end.txt; perf_off; cuda_state $O $ws > $O/client_cuda_end.txt
    local we rend=""; we=$(cat $O/window_end.txt); why=""
    for w in $ws; do crashed $O/$w && why="$why crash:$w"; kill -0 $(cat $O/$w/eval.pid) 2>/dev/null || why="$why exited:$w"
      if awk -v a=$(lasttick $O/$w) -v b=$we 'BEGIN{exit !(a < b - 10)}'; then
        # a worker that finished its route reloads the next repetition (>10 s without ticks): not a stall
        if grep -q "Stopping the route" $O/$w/eval.log 2>/dev/null; then rend="$rend route_end:$w"; else why="$why stalled:$w"; fi; fi; done
    [ -n "${SRV_UP:-}" ] && ! srv_alive && why="$why server_dead"
    [ -n "$why" ] && STATUS=FAILED_CRASH_WINDOW || STATUS=OK; [ $STATUS = OK ] && [ -n "$rend" ] && { STATUS=OK_ROUTE_END; echo "$rend" > $O/route_end.txt; }
    if [ $STATUS = OK ]; then for d in $mdirs; do grep -q ",cycles," $d/perf.csv 2>/dev/null || STATUS=OK_PERF_MISSING; done; fi
    log "  window done: $STATUS${why:+ ($why)}; victim ticks=$(ticks $O/victim); mode: $(sort -u $O/mode.jsonl 2>/dev/null | cut -c1-120 | tr '\n' ' ')"
  fi
  fi
  echo $STATUS > $O/status
  for w in $ws; do killgrp $O/$w; done
  touch $O/samp/STOP; sleep 2; kill $SP ${DM:-} ${GQ:-} 2>/dev/null; DM=; GQ=
  PGIDS=()
  [ -n "${SRV_UP:-}" ] || for i in $(seq 1 24); do gpu_ok $gs && break; sleep 5; done
  log "  end $(basename $O) $STATUS; GPU $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; }
precheck(){ # name ; after 09:20 only the second mode (or retry) of a pair already started, until 09:35
  if [ $(now) -ge $LAST ]; then [ "${PAIR_OPEN:-0}" = 1 ] && [ $(now) -lt $LAST2 ] || { log "SKIP $1: past the last start time ($(date -d @$LAST +%H:%M), retry grace to $(date -d @$LAST2 +%H:%M))"; return 1; }; fi
  gov_ok || { log "STOP: governor is not $EXPECT_GOV: $(gov | tr -s ' \n' ' ')"; cleanup_all; [ -n "${MPS_MINE:-}" ] && mps_off; exit 1; }; }
newdir(){ local n=$1; [ -e $RES/$n ] && n=${n}_r$(date +%H%M); echo $RES/$n; }
cond(){ # name layout [env...]  (R/X, no servers) ; retried once on failure
  local name=$1 lay="$2"; shift 2; precheck $name || return
  cond_once $(newdir $name) "$lay" "$@"
  case $STATUS in FAILED_*) precheck $name || return; log "  retry $name once"; cond_once $(newdir ${name}_retry) "$lay" "$@";; esac; }
mcond(){ [ -n "$MPS_OK" ] && cond "$@" || log "SKIP $1: MPS not on"; }
srv_cond(){ # name layout mode servergpus... ; servers restarted for the retry
  local name=$1 lay="$2" md=$3 try O; shift 3
  for try in 1 2; do precheck $name || return
    fits $(echo $lay | wc -w) || { log "SKIP $name: the run could not finish before the hard stop ($(date -d @$HARD +%H:%M))"; return; }
    gpu_ok 0 1 2 3 || { log "SKIP $name: GPU0-3 not free"; return; }
    O=$(newdir $name$([ $try = 2 ] && echo _retry)); LAST_O=$O; [ $try = 2 ] && log "  retry $name once"
    mkdir -p $O; echo "${ARM:-gate} ${PASS:-p0} $try" > $O/arm.txt; date +%s.%N > $O/srv_start.txt
    if ! srv_on $O $md "$@"; then STATUS=FAILED_SERVER_START; echo $STATUS > $O/status
    elif ! fits $(echo $lay | wc -w) 0; then STATUS=CUT_HARD_STOP; echo $STATUS > $O/status
      log "  $name: no worker launched; after the server start ($(( $(now) - $(cut -d. -f1 $O/srv_start.txt) )) s) the run could not finish before the hard stop"
    else CW=; [ -d $O/srv_g2 ] && [ -d $O/srv_g3 ] && { bash $RUN/tools/cpuwatch.sh $O $([ $MODE = mk ] && echo $(( STAG * $(echo $lay | wc -w) + $(mk_dl) + 60 )) || echo 900) > $O/cpuwatch.err 2>&1 & CW=$!; }
      cond_once $O "$lay" $T1 $XENV; [ -n "$CW" ] && { kill $CW 2>/dev/null; wait $CW 2>/dev/null; }; CW=
      [ -d $O/srv_g2 ] && log "  cpuwatch rows: $(( $(wc -l < $O/cpuwatch.csv 2>/dev/null || echo 1) - 1 ))"
      if [ -n "$ARM" ] && [ "$CE" = E2 ]; then case "$STATUS" in OK*)   # E2: a client with CUDA state makes the attempt a failed one
        if cuda_clean $O; then log "  E2 check: no CUDA state in any client ($(wc -l < $O/client_cuda_end.txt) lines)"
        else STATUS=FAILED_E2_CUDA; echo $STATUS > $O/status; ef=E2_NO_LOAD_LINE   # what failed: a live eval.log without a v4 load line < a worker without a sample < CUDA state seen
          { [ ! -s $O/client_cuda_end.txt ] || grep -q nosample $O/client_cuda_end.txt; } && ef=E2_NO_SAMPLE
          awk '$2 != "nosample" && ($2 != "0" || $3 != "0") {c = 1} END {exit !c}' $O/client_cuda_end.txt 2>/dev/null && ef=E2_CUDA_STATE
          for e2f in $O/victim*/eval.log $O/int_*/eval.log; do [ -e $e2f ] && v4_cuda $e2f && ef=E2_CUDA_STATE; done
          echo $ef > $O/e2_flag; log "  E2 check FAILED ($ef; client_cuda_end.txt, eval.log): this attempt is not an E2 run"; fi;; esac; fi
    fi
    srv_off; echo 0 > $O/gpus_free_end.txt; for i in $(seq 1 24); do gpu_ok 0 1 2 3 && { echo 1 > $O/gpus_free_end.txt; break; }; sleep 5; done   # the wait ends after 120 s either way
    date +%s.%N > $O/cond_end.txt
    [ $MODE = mk ] && [ -e $O/launch_start.txt ] && log "  $(mk_py --run $O --write-window 2>&1 | tail -1)"
    case $STATUS in FAILED_E2_CUDA) E2BAD=$(( E2BAD + 1 )); [ $E2BAD -lt 2 ] || { [ $try = 2 ] || log "SKIP retry of $name: the E2 check failed in $E2BAD E2 attempts"; return; };;
      FAILED_*) [ -n "$ARM" ] && NFAIL=$(( NFAIL + 1 ));; *) return;; esac
    [ -z "$ARM" ] || [ $NFAIL -lt $FAIL_MAX ] || { [ $try = 2 ] || log "SKIP retry of $name: $NFAIL failed attempts in the main runs (FAIL_MAX=$FAIL_MAX)"; return; }; done; }
spread(){ local k=$1 i l=""; for i in $(seq 0 $((k-1))); do l="$l $((i%4)):$((i%4))"; done; echo $l; }
split(){ local k=$1 i l=""; for i in $(seq 0 $((k-1))); do l="$l $((2+i%2)):$((i%2))"; done; echo $l; }
menv(){ [ $1 = eval ] && echo B2D_MODEL_MODE=eval || echo B2D_MODEL_MODE=shipped; }
mdn(){ [ $1 = eval ] && echo eval || echo shipped; }
pairok(){ # name: a pair may need two 600 s timeouts + retry; start it only with 35 min left; ONLY filters pairs.
  # PAIR_OPEN lets the rest of this pair start until 09:35, so a pair is not cut after its first mode.
  PAIR_OPEN=0
  [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]] || return 1
  [ $(( LAST - $(now) )) -ge 2100 ] || { log "SKIP pair $1: less than 35 min before 12:30"; return 1; }
  PAIR_OPEN=1; }
T1="OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 B2D_TORCH_THREADS=1"
STAG=8; LAST_REF=0
ref(){ # R1 ship drift reference (needs MPS on)
  PAIR_OPEN=0; [ -z "${ONLY:-}" ] || return 0
  [ $(( $(now) - LAST_REF )) -ge 7200 ] || return 0
  local was=${MPS_OK:-}; [ -n "$was" ] || mps_on 0,1,2,3
  mcond REF_R1_mps_t1_ship "$(spread 1)" $MPSENV $T1 $(menv ship); LAST_REF=$(now)
  [ -n "$was" ] || mps_off; }

log "cbat_e driver pid $$ host $(hostname) EXPECT_GOV=$EXPECT_GOV PIN=$PIN TAG=${TAG:-e} window $WIN_START - $WIN_END (last start $(date -d @$LAST +%H:%M), hard stop $(date -d @$HARD +%H:%M)) front=$(basename $FRONT) client=$(basename $AGENT_CLIENT) SEG=$SEG WIN_S=$WIN_S"
gov > $RES/gov_start.txt; gov_ok || { log "governor is not $EXPECT_GOV: $(gov | tr -s ' \n' ' '); stop (nothing started)"; exit 1; }
others > $RES/others_preflight.txt 2>&1
pgrep -u $(id -u) -f "[n]vidia-cuda-mps" >/dev/null && { log "an MPS daemon of ours already runs; stop (nothing started)"; exit 1; }
pgrep -u $(id -u) -f "[C]arlaUE4|[l]eaderboard_evaluator|[s]imlingo_batch_server|[g]en_loop.py|[s]gl_engine.py|[s]imlingo_sgl_front|[s]gl_bench.py|[c]lient_equiv.py" >/dev/null && { log "own CARLA/evaluator/server processes already run; stop"; exit 1; }
gpu_ok 0 1 2 3 || { log "GPU0-3 not free; stop (nothing started)"; nvidia-smi >> $RES/driver.log; exit 1; }
[ $(ls $DUMP/step_*.pt 2>/dev/null | wc -l) -eq 30 ] || { log "input dump incomplete; stop"; exit 1; }
OV=/data/users/jinpyo/venvs/sgl_simlingo/lib/python3.10/site-packages/sglang/srt
for pm in "P1:managers/io_struct.py" "P2:managers/schedule_batch.py" "P3d:managers/scheduler_output_processor_mixin.py" \
          "P3c:managers/scheduler_output_processor_mixin.py" "P4:model_executor/model_runner.py" "P5:managers/scheduler.py"; do
  grep -q "simlingo patch ${pm%%:*}" $OV/${pm#*:} || { log "overlay patch ${pm%%:*} missing in ${pm#*:}; stop"; exit 1; }; done

tleft(){ echo $(( LAST - $(now) )); }
lay_t(){ local k=$1 i l=""; for i in $(seq 0 $((k-1))); do l="$l $((1+i%3)):0"; done; echo $l; }   # servers GPU 1/2/3, all renderers GPU 0
run_l(){ # name impl layout servergpus...
  local name=$1 impl=$2 lay="$3"; shift 3
  PAIR_OPEN=0; [ $MODE = mk ] || [ $(tleft) -ge 900 ] || { log "SKIP $name: less than 15 min before the last start time"; return; }   # MODE=mk: fits() in srv_cond
  SRV_IMPL=$impl; srv_cond $name "$lay" eval "$@"; SRV_IMPL=sgl; }
bench(){ # name dtype : CARLA-free check on GPU 3 (engine + sgl_bench.py); a fresh dir per run (BDIR)
  local O dt=$2 EP BP rc ex="" bx="" t0; O=$(newdir $1); BDIR=$O; mkdir -p $O
  [ $(tleft) -ge 1800 ] || { log "SKIP $1: less than 30 min before the last start time"; return 1; }
  gpu_ok 3 || { log "SKIP $1: GPU3 not free"; return 1; }
  gov_ok || { log "STOP: governor is not $EXPECT_GOV"; cleanup_all; exit 1; }
  local mdl=$MODEL; [ $dt = float32 ] && { ex="SGL_DTYPE=float32 SGL_ATTN=torch_native SGL_NO_CUDA_GRAPH=1"; bx="BENCH_FP32=1"; mdl=$MODEL_FP32; }
  log "BENCH $(basename $O) ($dt) on GPU3"; rm -f $RUN/esock_b
  ( cd $B/sgl && exec setsid timeout -k 10 3000 env -u PYTHONPATH CUDA_VISIBLE_DEVICES=3 SGL_MEM=0.2 SGL_HS_LAST_N=30 $ex \
      $SGLPY -u $SGL/sgl_engine.py $mdl $RUN/esock_b $O/engine.csv > $O/engine.log 2>&1 ) & EP=$!; PGIDS+=($EP)
  t0=$(now); while ! grep -q "sgl_engine\] ready" $O/engine.log 2>/dev/null && kill -0 $EP 2>/dev/null && [ $(( $(now) - t0 )) -lt 600 ]; do sleep 2; done
  if ! grep -q "sgl_engine\] ready" $O/engine.log; then
    log "  engine did not start: $(tail -3 $O/engine.log | tr '\n' ' ' | cut -c1-300)"; kill -KILL -- -$EP 2>/dev/null; PGIDS=(); echo FAILED_ENGINE > $O/status; return 1; fi
  log "  engine up after $(( $(now) - t0 ))s"
  ( cd $B/simlingo && exec setsid timeout -k 10 2400 env $bx CUDA_VISIBLE_DEVICES=3 $PY -u $SGL/sgl_bench.py $CKPT $DUMP $RUN/esock_b $O > $O/bench.log 2>&1 ) & BP=$!; PGIDS+=($BP)
  wait $BP; rc=$?
  kill -TERM -- -$EP 2>/dev/null; sleep 5; kill -KILL -- -$EP 2>/dev/null; rm -f $RUN/esock_b; PGIDS=()
  for i in $(seq 1 24); do gpu_ok 3 && break; sleep 5; done
  [ $rc = 0 ] && echo OK > $O/status || echo FAILED_BENCH > $O/status
  log "  end $1 rc=$rc $(grep -o 'parity [0-9/]*' $O/bench.log | head -1); GPU3 $(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader)"
  return $rc; }

MAXT=${MAXT_E:-$([ $MODE = mk ] && echo 160 || echo 1200)}; STAG=$STAG_E; K=${K:-16}; ORDER=${ORDER:-"E0 E0n E1n E2 E2 E1n E0n E0"}
log "MODE=$MODE K=$K REPS=$REPS MAXT=$MAXT STAG=$STAG FAIL_MAX=$FAIL_MAX ORDER=[$ORDER]$([ $MODE = mk ] && echo "; a run's deadline is $(mk_dl) s after its last launch (+ $STAG s)")"
lay_e(){ # workers condition [D|C] : D = servers GPU 2/3, renderers GPU 0/1; C = server and renderer of a worker on the same GPU (0-3)
  local k=$1 c=$2 L=${3:-D} i pg rg l=""; for i in $(seq 0 $((k-1))); do pg=$((2+i%2)); rg=$((i%2)); [ $L = C ] && { pg=$((i%4)); rg=$pg; }
    case $c in
    E0|E0n) l="$l $pg:$rg";;
    E1|E1n) l="$l $pg:$rg:$pg";;
    E2)     l="$l $pg:$rg:cpu";;
    esac; done; echo $l; }
run_e(){ # name condition workers [D|C]
  local name=$1 c=$2 k=$3 L=${4:-D}; STATUS=; LAST_O=   # a run that is skipped must not leave the previous run's status and directory behind
  case $c in E0|E1) XENV="B2D_CLIENT_DEVICE=cuda B2D_CLIENT_NOMODEL=0";; E0n|E1n) XENV="B2D_CLIENT_DEVICE=cuda B2D_CLIENT_NOMODEL=1";;
    E2) XENV="B2D_CLIENT_NOMODEL=1";; *) log "SKIP $name: unknown condition $c"; return;; esac
  CE=$c; if [ $L = C ]; then run_l $name sgl "$(lay_e $k $c C)" 0 1 2 3; else run_l $name sgl "$(lay_e $k $c)" 2 3; fi; CE=; XENV=""; }
replay(){ # device cuda_visible rec [nomodel] : CARLA-free, no server; rc 0 = every message and every control equal (cpu: and no CUDA state)
  local o=$RES/gate_replay_$1${4:+_nomodel}; mkdir -p $o
  ( cd $B/simlingo && exec timeout 900 env $T1 B2D_CLIENT_DEVICE=$1 ${4:+B2D_CLIENT_NOMODEL=1} CUDA_VISIBLE_DEVICES=$2 $PY -u $RUN/tools/client_equiv.py replay $CKPT $3 $o/out.json > $o/replay.log 2>&1 )
  local rc=$?; log "  replay on $1${4:+ without the model build} (CUDA_VISIBLE_DEVICES='$2'): rc=$rc $(tr -d '\n' < $o/out.json 2>/dev/null | grep -o '"steps": [0-9]*\|"nomodel": [0-9]*\|"sent_equal": [0-9]*\|"sent_differs": [0-9]*\|"control_equal": [0-9]*\|"control_differs": [0-9]*\|"cuda_initialized_end": [a-z]*\|"nvidia_fds_end": [0-9]*' | tr '\n' ' ')"
  return $rc; }
E2_OK=0; N_OK=0
if [ "${GATE:-1}" = 1 ]; then   # the gate runs are one-worker runs in the win form, with the route's own end (MAXT=1200) as on 12-01
  ws_=$WIN_S; sg_=$SEG; pt_=$PREP_TICKS; md_=$MODE; mt_=$MAXT; WIN_S=20; SEG=0; MODE=win; MAXT=1200
  PREP_TICKS=125; REC=1; run_e G1_rec_E0 E0 1; REC=0; PREP_TICKS=$pt_; RECD=$LAST_O/victim/rec   # the 120 recorded steps are complete before the window starts
  if [ -s $RECD/plan.pkl ] && [ $(ls $RECD/step_*.pkl 2>/dev/null | wc -l) -ge 100 ]; then
    g2a=1; g2b=1; g2c=1
    gpu_ok 0 && { replay cuda 0 $RECD; g2a=$?; for i in $(seq 1 12); do gpu_ok 0 && break; sleep 5; done; }
    gpu_ok 0 && { replay cuda 0 $RECD nomodel; g2c=$?; for i in $(seq 1 12); do gpu_ok 0 && break; sleep 5; done; }
    replay cpu "" $RECD; g2b=$?
    [ $g2a = 0 ] || log "  G2: the replay on cuda does not reproduce its own recording (harness or run-to-run difference): equality undecided for E0n, E1n and E2"
    if [ $g2a = 0 ] && [ $g2b = 0 ]; then
      SEG=1; run_e G3_one_E2 E2 1; SEG=0
      case $STATUS in OK*) if grep -q "v4 load=1 device=cpu nomodel=1 " $LAST_O/victim/eval.log && cuda_clean $LAST_O; then E2_OK=1
          else log "  G3: the E2 evaluator process shows CUDA state (or no v4 line): end of window [$(tr '\n' ';' < $LAST_O/client_cuda_end.txt 2>/dev/null)] log [$(grep -o 'v4 \(load\|destroy\|step\)[^ ]* .*nvidia_fds=[0-9]*' $LAST_O/victim/eval.log | grep -v 'cuda_initialized=0 nvidia_fds=0' | head -2 | tr '\n' ';')]"; fi;;
        *) log "  G3: E2 closed loop with one worker ended $STATUS";; esac
    fi
    if [ $g2a = 0 ] && [ $g2c = 0 ]; then
      SEG=1; run_e G4_one_E1n E1n 1; SEG=0
      case $STATUS in OK*) if grep -q "v4 load=1 device=cuda nomodel=1 " $LAST_O/victim/eval.log; then N_OK=1; else log "  G4: no 'v4 load=1 device=cuda nomodel=1' line in the E1n evaluator log"; fi;;
        *) log "  G4: E1n closed loop with one worker ended $STATUS";; esac
    fi
  else log "  G1: no complete recording in $RECD ($(ls $RECD 2>/dev/null | wc -l) files)"; fi
  WIN_S=$ws_; SEG=$sg_; MODE=$md_; MAXT=$mt_
  log "GATE: E2_OK=$E2_OK N_OK=$N_OK (G2 cuda rc=${g2a:-not run}, cuda without the model build rc=${g2c:-not run}, cpu rc=${g2b:-not run})"
fi
[ "${E2_FORCE:-0}" = 1 ] && [ $E2_OK = 0 ] && { E2_OK=1; log "E2_FORCE=1: E2 runs without a passed gate"; }
[ "${N_FORCE:-0}" = 1 ] && [ $N_OK = 0 ] && { N_OK=1; log "N_FORCE=1: E0n and E1n run without a passed gate"; }
declare -A SEEN=(); NFAIL=0; E2BAD=0
for c in $ORDER; do c0=${c%_ns}; sg_=$SEG; [ $c = $c0 ] || SEG=0; L=D; case $c0 in C*) L=C; c0=${c0#C};; esac
  SEEN[$c]=$(( ${SEEN[$c]:-0} + 1 )); ARM=$c; PASS=p${SEEN[$c]}; nm=$L${K}_${c#C}; [ ${SEEN[$c]} -gt 1 ] && nm=${nm}_p${SEEN[$c]}
  if [ $NFAIL -ge $FAIL_MAX ]; then log "SKIP $nm: $NFAIL failed attempts in the main runs (FAIL_MAX=$FAIL_MAX); a CARLA stack trace comes before more runs"
  elif [ $c0 = E2 ] && [ $E2_OK = 0 ]; then log "SKIP $nm: gate not passed"
  elif [ $c0 = E2 ] && [ $E2BAD -ge 2 ]; then log "SKIP $nm: the E2 check failed in $E2BAD E2 attempts"
  elif { [ $c0 = E0n ] || [ $c0 = E1n ]; } && [ $N_OK = 0 ]; then log "SKIP $nm: gate for the client without the model build not passed"
  elif [ $L = C ] && { [ $c0 = E1 ] || [ $c0 = E1n ]; }; then log "SKIP $nm: in the C layout the server GPU is the render GPU (same as ${c0/E1/E0})"
  else run_e $nm $c0 $K $L
  fi; SEG=$sg_
done
ARM=; PASS=
cleanup_all
[ $MODE = mk ] && log "$(mk_py --results $RES 2>&1 | tail -1)"
log "cbat_e driver end; governor $(gov | tr -s ' \n' ' '); GPU $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"
