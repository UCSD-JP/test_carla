#!/bin/bash
# go_1217o.sh LOG SPEC... : copy of go_1217n.sh with XENV (extra environment of the cbat_w3.sh call; the SGLang engine inherits it, e.g. XENV="OMP_NUM_THREADS=1"): SimLingo runs with CARLA no-rendering mode off / on (B2D_NO_RENDER, see sgl/scripts/mk_eval_q.py),
# window Thu 2026-12-17 00:00-08:00 PST, soyorin GPU 0-3. One cbat_w3.sh call per SPEC, in the order given, one at a time.
# SPEC = name:nr:L:K:kind   nr = 0|1 (B2D_NO_RENDER), L = U (1P3R: policy GPU 2, CARLA on GPU 0/1/3) | C (4(P+R)), K = workers
#   kind one  : route 25378 twice, cut at 300 ticks, first 120 steps recorded (sensor input, message, reply, control) -> <name>/rec
#   kind cut  : 220-route queue of 12-16, cut QDL s (default 660) after the last launch (as go_1216e.sh): ticks/s with all workers ticking
#   kind full : 220-route queue to its natural end (Q_DL 9000)
# Same settings as go_1216e.sh otherwise (commentary off = B2D_NO_LANG=fixed, patched CARLA under gdb, gated starts). FAIL_MAX=1: a
# cut run ends FAILED_TIMEOUT by design and must not be retried.
set -u; export TZ=America/Los_Angeles
LOG=${1:?log name}; shift
B=/data/users/jinpyo/b2d; SGL=$B/sgl/scripts; DAY=2026-12-17n; F=$B/results/$DAY; mkdir -p $F
WS='2026-12-17 00:00'; WE='2026-12-17 08:00'; QDL=${QDL:-660}; Q220=$B/results/2026-12-16b/queue220
now(){ date +%s; }
[ $(now) -ge $(date -d "$WS" +%s) ] && [ $(now) -lt $(( $(date -d "$WE" +%s) - 2400 )) ] || { echo "outside the window for new work"; exit 1; }
[ -e $F/$LOG.out ] && { echo "$F/$LOG.out exists"; exit 1; }
[ -s $Q220/queue.xml ] || { echo "$Q220/queue.xml missing"; exit 1; }
ulimit -c 0
gfree(){ for i in $(seq 1 24); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && return 0; sleep 5; done; return 1; }
chain(){
  local s name nr L K kind ord x
  for s in "$@"; do IFS=: read -r name nr L K kind <<< "$s"
    case $L in U) ord=UE2;; C) ord=CE2;; *) echo "skip $s: layout"; continue;; esac
    [ -e $F/$name ] && { echo "$(date '+%F %T %Z') skip $name: exists"; continue; }
    gfree || { echo "$(date '+%F %T %Z') stop: GPU processes present before $name"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; return; }
    case $kind in
      one)  x="MODE=mk REPS=2 MAXT=300 STAG=12 B2D_REC_DIR=$F/$name/rec B2D_REC_STEPS=120";;
      cut)  x="MODE=mk REPS=1 MAXT=0 STAG=12 QDIR=$Q220 Q_DL=$QDL";;
      full) x="MODE=mk REPS=1 MAXT=0 STAG=12 QDIR=$Q220 Q_DL=9000";;
      *) echo "skip $s: kind"; continue;; esac
    echo "$(date '+%F %T %Z') $name start: XENV=[${XENV:-}] B2D_NO_RENDER=$nr ORDER=$ord K=$K $kind"
    env ${XENV:-} B2D_NO_RENDER=$nr B2D_NO_LANG=fixed CARLA_GDB=3 RES_DAY=$DAY TAG=$name WIN_START="$WS" WIN_END="$WE" EXPECT_GOV=schedutil K=$K FAIL_MAX=1 \
      GATE=0 E2_FORCE=1 B2D_PILOT=1 GATED=1 START_WAIT=poll ORDER="$ord" $x bash $SGL/cbat_w3.sh > $F/cbat_$name.out 2>&1
    echo "$(date '+%F %T %Z') $name end: $(grep -h "status=" $F/$name/driver.log 2>/dev/null | tail -1)"
    echo "   no_render phase lines: $(cat $F/$name/*/*/phases.jsonl 2>/dev/null | grep -c '"no_render"') readback true: $(cat $F/$name/*/*/phases.jsonl 2>/dev/null | grep '"no_render"' | grep -c '"readback": true')"
  done; }
{ chain "$@"; gfree; echo "$(date '+%F %T %Z') chain end; GPU $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; } > $F/$LOG.out 2>&1 < /dev/null &
echo "started; log $F/$LOG.out"
