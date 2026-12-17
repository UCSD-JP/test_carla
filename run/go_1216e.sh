#!/bin/bash
# go_1216e.sh GOV : short runs with fewer workers in the time left of the 12-16 window (jp 12-16: the 20 min launch of 30 workers
# is a burden; what else than 1P3R-30?). analysis/active_curve_1216.py on the 24-worker runs: total ticks/s stops growing at about
# 16 ticking workers in 1P3R and 4(P+R). That reading comes from the launch ramp (CARLA processes still loading), so these runs
# measure it directly: PAIRS (default "U:15 C:16"; U = 1P3R, D = 2P2R, C = 4(P+R)) run the same 220-route queue, same settings
# as go_1216b.sh, and each is cut QDL s (default 660) after its last launch. The result is launch time and ticks/s with all
# workers ticking, not a 220-route time.
set -u; export TZ=America/Los_Angeles
GOV=${1:?governor of this window: performance or schedutil}; PAIRS=${PAIRS:-"U:15 C:16"}; QDL=${QDL:-660}; export B2D_NO_LANG=${NL:-fixed}
B=/data/users/jinpyo/b2d; SGL=$B/sgl/scripts; DAY=${DAY:-2026-12-16b}; F=$B/results/$DAY; WS='2026-12-15 23:00'; WE='2026-12-16 11:00'
WSC='2026-12-15 23:30'; WEC='2026-12-16 11:13'
PY=/data/users/jinpyo/conda_envs/simlingo/bin/python
now(){ date +%s; }
[ $(now) -ge $(date -d "$WS" +%s) ] && [ $(now) -lt $(( $(date -d "$WE" +%s) - 1800 )) ] || { echo "hold: outside the window ($WS - $WE, last start 10:30)"; exit 1; }
[ -e $F/go_1216e.out ] && { echo "hold: $F/go_1216e.out exists (already started)"; exit 1; }
grep -q "chain end" $F/go_1216c.out 2>/dev/null || { echo "hold: go_1216c.sh has not ended ($F/go_1216c.out)"; exit 1; }
[ -s $F/queue220/queue.xml ] || { echo "hold: $F/queue220/queue.xml missing"; exit 1; }
nap=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
[ $nap = 0 ] || { echo "hold: $nap GPU processes present (another user?):"; for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user=,pid=,etime=,comm= -p $p; done; exit 1; }
ulimit -c 0
chain(){
  local SA="GATED=1 START_WAIT=poll" p L K ord nr per o M need
  gfree(){ for i in $(seq 1 24); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && return 0; sleep 5; done; return 1; }
  tl(){ echo $(( $(date -d "$WEC" +%s) - 900 - $(now) )); }   # seconds before the hard stop (10:58)
  echo "$(date '+%F %T %Z') runs [$PAIRS], cut $QDL s after the last launch, B2D_NO_LANG=$B2D_NO_LANG, governor given $GOV"
  for p in $PAIRS; do L=${p%%:*}; K=${p##*:}
    case $L in U) ord=UE2; nr=3;; D) ord=E2; nr=2;; C) ord=CE2; nr=4;; *) echo "skip unknown layout $L"; continue;; esac
    per=$(( (K + nr - 1) / nr )); need=$(( 240 + 145 * per + QDL + 240 ))   # servers + gated launch + cut + teardown
    [ -e $F/q220/${L}${K}_E2 ] && { echo "$(date '+%F %T %Z') skip $L$K: run directory exists"; continue; }
    [ $(tl) -ge $need ] || { echo "$(date '+%F %T %Z') skip $L$K: $(tl) s left, needs about $need s"; continue; }
    o=$F/cbat_k_$L$K.out; M=$F/mon_$L$K
    echo "$(date '+%F %T %Z') $L$K start: queue220 K=$K ORDER=$ord Q_DL=$QDL [$SA]"
    bash $B/run/mon_1215.sh $M > /dev/null 2>&1 & local MP=$!
    env CARLA_GDB=3 RES_DAY=$DAY TAG=q220 WIN_START="$WSC" WIN_END="$WEC" EXPECT_GOV=$GOV MODE=mk K=$K REPS=1 MAXT=0 STAG=12 FAIL_MAX=2 \
      GATE=0 E2_FORCE=1 B2D_PILOT=1 $SA QDIR=$F/queue220 Q_DL=$QDL ORDER="$ord" bash $SGL/cbat_w3.sh > $o 2>&1
    kill $MP 2>/dev/null; wait $MP 2>/dev/null
    echo "$(date '+%F %T %Z') $L$K end: $(grep -h "status=" $F/q220/driver.log 2>/dev/null | tail -1)"
    gfree || { echo "stop: GPU processes left after $L$K"; return; }; done
  $PY -I $SGL/carla_bt.py $F/q220 > $F/q220.carla_bt_k3.out 2>&1; }
{ chain; echo "$(date '+%F %T %Z') chain end; GPU $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; } > $F/go_1216e.out 2>&1 < /dev/null &
echo "started; log $F/go_1216e.out"
