#!/bin/bash
# go_1216b.sh (12-16): go_1216.sh with the commentary mode from NL (default fixed = engine appends the 4 official-off tokens, no generation request), order 1P3R -> 2P2R -> 4(P+R), results in 2026-12-16b. The header below is the 12-16a text.
# soyorin window B 2026-12-15 23:00 - 2026-12-16 11:00 PST (all four GPUs, booked by jp). Step 3 of the window, jp 12-15 night:
# "어제 비교하려고 했던 Config들을 다시 다하자: 1p3r, 2p2r, mixed":
#   bash /data/users/jinpyo/b2d/run/go_1216.sh schedutil
# Question: whole Bench2Drive 220-route evaluation with SimLingo (natural end, no tick cap, shared route queue, commentary on) in
# three layouts of the same 24 workers on four GPUs, on the EndPlay-patched CARLA (carla0915_p1 under gdb = CARLA_GDB=3, no
# instruction trace; 12-15 was carla_gdb2 = the unpatched binary under the same gdb wrapper):
#   R1. 2P2R-24   (ORDER E2,  K=24): SGLang engines on GPU 2 and 3, 24 CARLA on GPU 0 and 1. No 220-route run of it before.
#   R2. 4(P+R)-24 (ORDER CE2, K=24): one engine and 6 CARLA on each of GPU 0-3. 12-15: 10,745 s.
#   R3. 1P3R-24   (ORDER UE2, K=24): one engine on GPU 2, 24 CARLA on GPU 0/1/3 (8 each). 12-15: 10,941 s.
# Order: the layout without a 220-route run first; then the 12-15 pair in the reverse of its 12-15 order. A run's deadline is
# 13,500 s after its last launch, or what is left before the hard stop (10:58) if that is less; a run that would get less than
# 3,600 s is skipped; a cut run gives only its finished routes. RUNS overrides the list ("name:ORDER ...").
# Same as 12-15 in all runs: queue220 (mk_queue_xml.py, seed b2d-queue-1213, N=220; must be byte-equal to the 12-15 queue),
# gated start + start poll, client E2, FAIL_MAX=2, route retry after a CARLA death (scores: crash rule applied when summarizing),
# mon_1215.sh sampling the policy-server threads every 30 min.
set -u; export TZ=America/Los_Angeles
GOV=${1:?governor of this window: performance or schedutil}; RUNS=${RUNS:-"R1:UE2 R2:E2 R3:CE2"}; export B2D_NO_LANG=${NL:-fixed}
B=/data/users/jinpyo/b2d; SGL=$B/sgl/scripts; DAY=${DAY:-2026-12-16b}; F=$B/results/$DAY; WS='2026-12-15 23:00'; WE='2026-12-16 11:00'
# cbat_w3.sh: window of 12 h at most, kill at WIN_END - 15 min -> it gets 23:30 - 11:13 (hard stop 10:58, last new start 10:33)
WSC='2026-12-15 23:30'; WEC='2026-12-16 11:13'
PY=/data/users/jinpyo/conda_envs/simlingo/bin/python
now(){ date +%s; }
[ $(now) -ge $(date -d "$WS" +%s) ] && [ $(now) -lt $(( $(date -d "$WE" +%s) - 5400 )) ] || { echo "hold: outside the window ($WS - $WE, last start 09:30)"; exit 1; }
gb=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9); ino=$(df --output=iavail /data | tail -1 | tr -dc 0-9)
[ "$gb" -ge 150 ] && [ "$ino" -ge 3000000 ] || { echo "hold: /data has $gb GB and $ino inodes free (this script wants 150 GB and 3,000,000)"; exit 1; }
[ -e $F/go_1216.out ] && { echo "hold: $F/go_1216.out exists (already started for this window)"; exit 1; }
nap=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
[ $nap = 0 ] || { echo "hold: $nap GPU processes present (another user?):"; for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user=,pid=,etime=,comm= -p $p; done; exit 1; }
mkdir -p $F; ulimit -c 0
$PY -I $SGL/mk_queue_xml.py $B/Bench2Drive/leaderboard/data/bench2drive220.xml $F/queue220 220 b2d-queue-1213 > $F/queue220.out 2>&1 || { echo "hold: queue file failed: $(tail -2 $F/queue220.out)"; exit 1; }
cmp -s $F/queue220/queue.xml $B/results/2026-12-15a/queue220/queue.xml || { echo "hold: queue220 differs from the 12-15 queue"; exit 1; }
{ date '+%F %T %Z'; echo "free on /data: $gb GB, $ino inodes"; echo "governor given: $GOV"; cat $F/queue220.out; echo "queue220 = 12-15 queue220: yes"
  echo "runs [$RUNS], K=24, CARLA_GDB=3 (patched carla0915_p1 under gdb), B2D_NO_LANG=$B2D_NO_LANG; hard stop 10:58 (cbat_w3 $WSC - $WEC)"
  md5sum $SGL/cbat_w3.sh $SGL/q_summary.py $SGL/mk_queue_xml.py $B/run/mon_1215.sh $B/carla_gdb3/CarlaUE4.sh $SGL/carla_bt.py \
    $B/carla0915_p1/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping $B/simlingo/team_code/agent_simlingo.py $B/run/agents/simlingo_batch_client_v4.py \
    $SGL/sgl_engine.py $SGL/simlingo_sgl_front_v2.py $F/queue220/queue.xml; } > $F/run_config.txt
chain(){
  local SA="GATED=1 START_WAIT=poll" k nm ord dl o M
  gfree(){ for i in $(seq 1 24); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && return 0; sleep 5; done; return 1; }
  tl(){ echo $(( $(date -d "$WEC" +%s) - 900 - $(now) )); }   # seconds before the hard stop (10:58)
  for k in $RUNS; do nm=${k%%:*}; ord=${k##*:}
    dl=$(( $(tl) - 60 - 180 - 20 * 24 - 20 - 120 )); [ $dl -le 13500 ] || dl=13500
    [ $dl -ge 3600 ] || { echo "$(date '+%F %T %Z') skip $nm ($ord): deadline would be $dl s"; continue; }
    o=$F/cbat_${nm}_$ord.out; M=$F/mon_$nm
    echo "$(date '+%F %T %Z') $nm start: queue220 K=24 ORDER=$ord Q_DL=$dl [$SA]"
    bash $B/run/mon_1215.sh $M > /dev/null 2>&1 & local MP=$!
    env CARLA_GDB=3 RES_DAY=$DAY TAG=q220 WIN_START="$WSC" WIN_END="$WEC" EXPECT_GOV=$GOV MODE=mk K=24 REPS=1 MAXT=0 STAG=12 FAIL_MAX=2 \
      GATE=0 E2_FORCE=1 B2D_PILOT=1 $SA QDIR=$F/queue220 Q_DL=$dl ORDER="$ord" bash $SGL/cbat_w3.sh > $o 2>&1
    kill $MP 2>/dev/null; wait $MP 2>/dev/null
    echo "$(date '+%F %T %Z') $nm end: $(grep -h "status=" $F/q220/driver.log 2>/dev/null | tail -1)"
    gfree || { echo "stop: GPU processes left after $nm"; return; }; done
  [ -d $F/q220 ] && $PY -I $SGL/carla_bt.py $F/q220 > $F/q220.carla_bt.out 2>&1; }
{ chain; echo "$(date '+%F %T %Z') chain end; GPU $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; } > $F/go_1216.out 2>&1 < /dev/null &
disown; sleep 5; cat $F/run_config.txt; cat $F/go_1216.out
