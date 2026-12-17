#!/bin/bash
# go_template.sh LOG SPEC... : template launcher for SimLingo runs on the 220-route queue; go_1217n.sh with the window, the result
# day and the queue directory taken from the environment and the 2P2R layout added. NOT yet run on a GPU in this form (bash -n only);
# the dated go_12*.sh files next to it are the launchers that produced our numbers.
# Required environment:  WS, WE = start / end of YOUR reserved window, 'YYYY-MM-DD HH:MM' Pacific;  DAY = result directory name
# SPEC = name:nr:L:K:kind
#   nr   = 0|1  CARLA no-rendering mode (B2D_NO_RENDER; spectator viewport off, cameras still deliver frames). Baseline = 0.
#   L    = U  1P3R   : policy server on GPU 2, CARLA on GPU 0/1/3
#          D  2P2R   : policy servers on GPU 2/3, CARLA on GPU 0/1          ("2R+2P")
#          C  4(P+R) : one policy server and K/4 CARLA on every GPU         ("Mixed")
#   K    = number of workers (one worker = one evaluator process + one CARLA server)
#   kind = one  : route 25378 twice, cut at 300 ticks
#          cut  : 220-route queue, stopped QDL s (default 660) after the last launch -> ticks/s while all workers run (run/cut_sum.py)
#          full : 220-route queue to its natural end -> makespan and Driving Score (sgl/scripts/q_summary.py, analysis/q_scores_1216.py);
#                 deadline QFULL s after the last launch (default 13500; our 2P2R-24 run took 11,813 s in all), and the window must hold it
# Example (same worker count in both layouts, cut runs):
#   WS='2027-01-05 20:00' WE='2027-01-06 04:00' DAY=2027-01-05 bash run/go_template.sh first c24:0:C:24:cut d24:0:D:24:cut
# One cbat_w3.sh call per SPEC, one at a time, in the order given. FAIL_MAX=1: a cut run ends FAILED_TIMEOUT by design, no retry.
set -u; export TZ=America/Los_Angeles
LOG=${1:?log name}; shift
B=/data/users/jinpyo/b2d; SGL=$B/sgl/scripts; DAY=${DAY:?result day}; F=$B/results/$DAY; mkdir -p $F
WS=${WS:?window start}; WE=${WE:?window end}; QDL=${QDL:-660}; QFULL=${QFULL:-13500}; Q220=${Q220:-$B/queue220}
now(){ date +%s; }
[ $(now) -ge $(date -d "$WS" +%s) ] && [ $(now) -lt $(( $(date -d "$WE" +%s) - 2400 )) ] || { echo "outside the window for new work"; exit 1; }
[ -e $F/$LOG.out ] && { echo "$F/$LOG.out exists"; exit 1; }
[ -s $Q220/queue.xml ] || { echo "$Q220/queue.xml missing (setup/build_local.sh writes it)"; exit 1; }
ulimit -c 0
gfree(){ for i in $(seq 1 24); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && return 0; sleep 5; done; return 1; }
chain(){
  local s name nr L K kind ord x
  for s in "$@"; do IFS=: read -r name nr L K kind <<< "$s"
    case $L in U) ord=UE2;; D) ord=E2;; C) ord=CE2;; *) echo "skip $s: layout"; continue;; esac
    [ -e $F/$name ] && { echo "$(date '+%F %T %Z') skip $name: exists"; continue; }
    gfree || { echo "$(date '+%F %T %Z') stop: GPU processes present before $name"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; return; }
    case $kind in
      one)  x="MODE=mk REPS=2 MAXT=300 STAG=12";;
      cut)  x="MODE=mk REPS=1 MAXT=0 STAG=12 QDIR=$Q220 Q_DL=$QDL";;
      full) x="MODE=mk REPS=1 MAXT=0 STAG=12 QDIR=$Q220 Q_DL=$QFULL";;
      *) echo "skip $s: kind"; continue;; esac
    echo "$(date '+%F %T %Z') $name start: B2D_NO_RENDER=$nr ORDER=$ord K=$K $kind"
    env ${XENV:-} B2D_NO_RENDER=$nr B2D_NO_LANG=fixed CARLA_GDB=3 RES_DAY=$DAY TAG=$name WIN_START="$WS" WIN_END="$WE" EXPECT_GOV=schedutil K=$K FAIL_MAX=1 \
      GATE=0 E2_FORCE=1 B2D_PILOT=1 GATED=1 START_WAIT=poll ORDER="$ord" $x bash $SGL/cbat_w3.sh > $F/cbat_$name.out 2>&1
    echo "$(date '+%F %T %Z') $name end: $(grep -h "status=" $F/$name/driver.log 2>/dev/null | tail -1)"
  done; }
{ chain "$@"; gfree; echo "$(date '+%F %T %Z') chain end; GPU $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; } > $F/$LOG.out 2>&1 < /dev/null &
echo "started; log $F/$LOG.out"
