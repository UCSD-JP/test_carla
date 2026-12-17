#!/bin/bash
# go_1216c.sh GOV : worker count after go_1216b.sh (jp 12-16: "3 config가 금방 끝나면 worker 개수도 증가", "24 30 36").
# go_1216b.sh ran the 220-route queue with 24 workers in 1P3R, 2P2R and 4(P+R) (patched CARLA, B2D_NO_LANG=fixed). This script
# takes the layouts in the order of their 24-worker time tonight (shortest first; LAY="U D C" overrides, U = 1P3R, D = 2P2R,
# C = 4(P+R)) and runs the same queue with KS workers (default "30 36") in each. Same directory and settings as go_1216b.sh, so
# the 24 / 30 / 36 runs of one layout differ only in the worker count.
#   CARLA per render GPU: 1P3R 10 / 12, 2P2R 15 / 18, 4(P+R) 8 / 9 (+ the engine). One CARLA holds 6.5-7.7 GB of GPU memory, so
#   a run with more than MAXPER (15) CARLA on one GPU is skipped (2P2R-36).
#   A run starts only if 0.9 x the layout's 24-worker time fits before the hard stop (10:58); a run that still gets cut gives
#   only its finished routes.
set -u; export TZ=America/Los_Angeles
GOV=${1:?governor of this window: performance or schedutil}; KS=${KS:-"30 36"}; MAXPER=${MAXPER:-15}; export B2D_NO_LANG=${NL:-fixed}
B=/data/users/jinpyo/b2d; SGL=$B/sgl/scripts; DAY=${DAY:-2026-12-16b}; F=$B/results/$DAY; WS='2026-12-15 23:00'; WE='2026-12-16 11:00'
WSC='2026-12-15 23:30'; WEC='2026-12-16 11:13'
PY=/data/users/jinpyo/conda_envs/simlingo/bin/python
now(){ date +%s; }
[ $(now) -ge $(date -d "$WS" +%s) ] && [ $(now) -lt $(( $(date -d "$WE" +%s) - 5400 )) ] || { echo "hold: outside the window ($WS - $WE, last start 09:30)"; exit 1; }
[ -e $F/go_1216c.out ] && { echo "hold: $F/go_1216c.out exists (already started)"; exit 1; }
grep -q "chain end" $F/go_1216.out 2>/dev/null || { echo "hold: the three-layout chain has not ended ($F/go_1216.out)"; exit 1; }
[ -s $F/queue220/queue.xml ] || { echo "hold: $F/queue220/queue.xml missing"; exit 1; }
nap=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
[ $nap = 0 ] || { echo "hold: $nap GPU processes present (another user?):"; for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user=,pid=,etime=,comm= -p $p; done; exit 1; }
# layouts by their 24-worker elapsed_s tonight, shortest first: "U:9800.1 C:9900.2 D:10010.3"
rank(){ grep -h "status=OK" $F/q220/driver.log 2>/dev/null | awk '{ nm=""; el=""; for (i = 1; i <= NF; i++) { if ($i ~ /^[DCU]24_E2$/) nm = $i; if ($i ~ /^elapsed_s=/) el = substr($i, 11) }
    if (nm != "" && el != "") print el, substr(nm, 1, 1) }' | sort -n | awk '!s[$2]++ { printf "%s:%s ", $2, $1 }'; }
if [ -n "${LAY:-}" ]; then LAYS=$(for l in $LAY; do echo -n "$l:0 "; done); else LAYS=$(rank); fi
[ -n "$LAYS" ] || { echo "hold: no completed 24-worker run in $F/q220/driver.log"; exit 1; }
ulimit -c 0
chain(){
  local SA="GATED=1 START_WAIT=poll" l L e24 K ord nr per dl o M need
  gfree(){ for i in $(seq 1 24); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && return 0; sleep 5; done; return 1; }
  tl(){ echo $(( $(date -d "$WEC" +%s) - 900 - $(now) )); }   # seconds before the hard stop (10:58)
  echo "$(date '+%F %T %Z') layouts by 24-worker time [$LAYS], workers [$KS], B2D_NO_LANG=$B2D_NO_LANG, governor given $GOV"
  for l in $LAYS; do L=${l%%:*}; e24=${l##*:}; e24=${e24%.*}
    case $L in U) ord=UE2; nr=3;; D) ord=E2; nr=2;; C) ord=CE2; nr=4;; *) echo "skip unknown layout $L"; continue;; esac
    for K in $KS; do per=$(( (K + nr - 1) / nr ))
      [ $per -le $MAXPER ] || { echo "$(date '+%F %T %Z') skip $L$K: $per CARLA on one GPU (limit $MAXPER)"; continue; }
      dl=$(( $(tl) - 60 - 180 - 20 * K - 20 - 120 )); need=$(( e24 * 9 / 10 )); [ $need -ge 3600 ] || need=3600
      [ $dl -ge $need ] || { echo "$(date '+%F %T %Z') skip $L$K: $dl s left, 0.9 x the 24-worker time is $need s"; continue; }
      [ $dl -le 13500 ] || dl=13500
      o=$F/cbat_k_$L$K.out; M=$F/mon_$L$K
      echo "$(date '+%F %T %Z') $L$K start: queue220 K=$K ORDER=$ord Q_DL=$dl [$SA]"
      bash $B/run/mon_1215.sh $M > /dev/null 2>&1 & local MP=$!
      env CARLA_GDB=3 RES_DAY=$DAY TAG=q220 WIN_START="$WSC" WIN_END="$WEC" EXPECT_GOV=$GOV MODE=mk K=$K REPS=1 MAXT=0 STAG=12 FAIL_MAX=2 \
        GATE=0 E2_FORCE=1 B2D_PILOT=1 $SA QDIR=$F/queue220 Q_DL=$dl ORDER="$ord" bash $SGL/cbat_w3.sh > $o 2>&1
      kill $MP 2>/dev/null; wait $MP 2>/dev/null
      echo "$(date '+%F %T %Z') $L$K end: $(grep -h "status=" $F/q220/driver.log 2>/dev/null | tail -1)"
      gfree || { echo "stop: GPU processes left after $L$K"; return; }; done; done
  $PY -I $SGL/carla_bt.py $F/q220 > $F/q220.carla_bt_k.out 2>&1; }
{ chain; echo "$(date '+%F %T %Z') chain end; GPU $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; } > $F/go_1216c.out 2>&1 < /dev/null &
echo "started; log $F/go_1216c.out"
