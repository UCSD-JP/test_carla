#!/bin/bash
# prof_sched.sh TAGDIR K PG CW QDL [REV] : capture schedule for one cbat_w3p.sh run of the SimLingo profile window (12-20/21,
# docs/2026-12-18-simlingo-profile-plan.md). Runs next to the driver and only reads the run's files, except that it starts and
# stops the nsys sessions the driver opened (eng_<run>, front_<run>, carla sessions) and sends SIGINT to this run's py-spy at the end.
#   TAGDIR = results/<day>/<tag> (the run directory appears under it), K = workers, PG = traced policy GPU, CW = traced worker
#   (its CARLA runs under nsys launch), QDL = the run's Q_DL (s after the last launch).
# Order (after the Codex review of 12-19): all K workers ticking + 120 s, then four separate 30 s captures 60 s apart: policy nsys
# (front + engine sessions, CPU sampling + thread switches, GPU metrics of PG), policy perf -g (engine + children + front, native
# stacks), render nsys (CW's CARLA session: Vulkan/osrt + thread switches + GPU metrics of its render GPU), render perf -g.
# REV=1 takes the render side first. Then nsys collection off (py-spy and pidstat stay on) until the cut; the driver sends py-spy
# SIGINT right before it kills each group, so py-spy covers the whole run.
# pidstat -t on front + engine from servers up to the end.
export TZ=America/Los_Angeles; T=$1; K=$2; PG=$3; CW=$4; QDL=$5; REV=${6:-0}; N=/usr/local/bin/nsys; me=$(id -u)
lim=$(( $(date +%s) + 2400 ))
log(){ echo "$(date '+%F %T %Z') $*" >> $T/prof_sched.log; }
mkdir -p $T; log "start K=$K PG=$PG CW=$CW QDL=$QDL"
O=; until [ -n "$O" ]; do O=$(ls -td $T/*/launch_start.txt 2>/dev/null | head -1); O=${O%/launch_start.txt}; [ $(date +%s) -gt $lim ] && { log "no run dir"; exit 1; }; sleep 5; done
P=$O/prof; mkdir -p $P; log "run dir $O"
rp(){ pgrep -u $me -f "$1" | while read p; do [ "$(cat /proc/$p/comm 2>/dev/null)" = "$2" ] && echo $p; done | head -1; }
EP=$(rp "[s]gl_engine.py .*esock_g$PG" python); FP=$(rp "[s]imlingo_sgl_front.* .*bsock_g$PG" python)
log "engine pid ${EP:-none} front pid ${FP:-none}"
desc0(){ local p=$1 c; echo $p; for c in $(ps -o pid= --ppid $p); do desc0 $c; done; }
[ -n "$EP$FP" ] && { pidstat -t -h -p $( { [ -n "$EP" ] && desc0 $EP; echo $FP; } | grep . | sort -u | tr '\n' ',' | sed 's/,$//') 1 > $P/pidstat_t.txt 2>&1 & echo $! > $P/pidstat.pid; }
ticking(){ local w n=0; for w in $O/victim $O/int_*; do [ -d $w ] || continue; case $w in *_crash*) continue;; esac
  [ $(wc -l < $w/ticks.csv 2>/dev/null || echo 0) -ge 2 ] && n=$((n+1)); done; echo $n; }
until [ $(ticking) -ge $K ]; do [ $(date +%s) -gt $lim ] && { log "only $(ticking) of $K ticking; no capture"; exit 1; }; sleep 5; done
log "$(ticking) of $K ticking"; t=$(( $(date +%s) + 120 )); until [ $(date +%s) -ge $t ]; do sleep 5; done
S=$(basename $T)
gap(){ local t=$(( $(date +%s) + $1 )); until [ $(date +%s) -ge $t ]; do sleep 5; done; }
desc(){ local p=$1 c; echo $p; for c in $(ps -o pid= --ppid $p); do desc $c; done; }   # pid and all descendants
pol_nsys(){ log "policy nsys start: $($N sessions list 2>&1 | tr '\n' ' ' | cut -c1-400)"
  $N start --session=eng_$S -o $P/eng --sample=none --cpuctxsw=process-tree --gpu-metrics-devices=$PG --gpu-metrics-set=gh100 --gpu-metrics-frequency=10000 >> $P/nsys_ctl.log 2>&1; log "eng start rc=$?"
  $N start --session=front_$S -o $P/front --sample=none --cpuctxsw=process-tree >> $P/nsys_ctl.log 2>&1; log "front start rc=$?"
  sleep 30
  $N stop --session=eng_$S >> $P/nsys_ctl.log 2>&1; log "eng stop rc=$?"; $N stop --session=front_$S >> $P/nsys_ctl.log 2>&1; log "front stop rc=$? ticking $(ticking)"; }
pol_perf(){ # native stacks (Torch, CUDA runtime, OpenMP) of engine (+ its scheduler children) and front, own 30 s
  local pl=$( { [ -n "$EP" ] && desc $EP; [ -n "$FP" ] && echo $FP; } | grep . | sort -u | tr '\n' ',' | sed 's/,$//')
  log "policy perf start pids [$pl]"; [ -n "$pl" ] || return 0
  perf record -F 99 --call-graph dwarf,8192 -p $pl -o $P/policy.perf.data -- sleep 30 > $P/policy_perf.log 2>&1; log "policy perf rc=$? ticking $(ticking)"; }
carla_find(){ # the CARLA of CW, found by B2D_WORKER in its environment (a respawned worker has port + 10 n)
  CP=$(pgrep -u $me -f "[C]arlaUE4-Linux-Shipping" | while read p; do grep -qa "B2D_WORKER=$CW" /proc/$p/environ 2>/dev/null && echo $p; done | head -1)
  RG=$(tr '\0' ' ' < /proc/$CP/cmdline 2>/dev/null | grep -o 'graphicsadapter=[0-9]' | cut -d= -f2)
  local port=$(tr '\0' ' ' < /proc/$CP/cmdline 2>/dev/null | grep -o 'carla-rpc-port=[0-9]*' | cut -d= -f2)
  CS=; [ -n "$port" ] && $N sessions list 2>/dev/null | grep -qw "carla_${S}_$port" && CS=carla_${S}_$port; }
ren_nsys(){ carla_find; log "render nsys start: carla pid ${CP:-none} render GPU ${RG:-?} session ${CS:-none}"
  [ -n "$CS" ] || return 0
  $N start --session=$CS -o $P/carla --sample=none --cpuctxsw=process-tree ${RG:+--gpu-metrics-devices=$RG --gpu-metrics-set=gh100 --gpu-metrics-frequency=10000} >> $P/nsys_ctl.log 2>&1; log "carla start rc=$?"
  sleep 30; $N stop --session=$CS >> $P/nsys_ctl.log 2>&1; log "carla stop rc=$? ticking $(ticking)"; }
ren_perf(){ carla_find; log "render perf start: carla pid ${CP:-none}"; [ -n "$CP" ] || return 0
  perf record -F 99 --call-graph dwarf,8192 -p $CP -o $P/carla.perf.data -- sleep 30 > $P/carla_perf.log 2>&1; log "carla perf rc=$? ticking $(ticking)"; }
# four separate 30 s captures, 60 s apart; REV=1 (second repeat of a layout) takes the render side first
if [ "$REV" = 1 ]; then ORD="ren_nsys ren_perf pol_nsys pol_perf"; else ORD="pol_nsys pol_perf ren_nsys ren_perf"; fi
log "capture order: $ORD"; first=1
for c in $ORD; do [ $first = 1 ] || gap 60; first=0; $c; done
# nsys collection off until the cut; py-spy is flushed by the driver (cbat_w3p.sh spy_int) when it kills the groups
LL=$(cat $O/*/t_launch 2>/dev/null | sort -n | tail -1 | cut -d. -f1); cut=$(( LL + QDL - 60 )); log "nsys off until $(date -d @$cut '+%T') (last launch $(date -d @$LL '+%T'))"
until [ $(date +%s) -ge $cut ] || [ -e $O/ended ] || ! ls $O/victim > /dev/null 2>&1; do sleep 5; done
kill $(cat $P/pidstat.pid 2>/dev/null) 2>/dev/null; log "end"
