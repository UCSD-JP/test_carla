#!/bin/bash
# prof_f.sh LOG [SPEC...] : window-1 follow-up runs (12-20 night), copy of prof_1220.sh: cbat_w3f.sh (NFRONT option), SPEC field 6 = extra env (comma separated), WAIT_LOG = start after that chain ends.
# (docs/2026-12-18-simlingo-profile-plan.md, jp 12-18/12-19). One cbat_w3p.sh run per SPEC, one at a time, each with prof_sched.sh.
# The one-worker runs (S, then G = first CUDA + Vulkan capture on one GPU) are tool smoke tests: the chain stops if any report,
# perf file or py-spy file is missing or below a minimum size (nsys 1 MB, perf 200 kB, py-spy 2 kB).
# SPEC = name:L:K:qdl:rev   rev = 1 takes the render captures first (second repeat of a layout).   L = S (one worker, one server on GPU 2, CARLA GPU 0 = no sharing) | G (one worker, one server and CARLA on GPU 0); both U layout with K=1
#                           | U (1P3R: policy GPU 2, CARLA 8 each on GPU 0/1/3) | C (4(P+R): engine + 6 CARLA on each GPU)
# Settings as 12-16 / 12-17 cut runs: 220-route queue of 12-16, commentary off (B2D_NO_LANG=fixed), patched CARLA under gdb
# (CARLA_GDB=3; the traced CARLA runs the same patched binary without gdb, under nsys launch), gated starts, FAIL_MAX=1 (a cut run
# ends FAILED_TIMEOUT by design). XENV adds environment to the cbat_w3p.sh call (e.g. OMP_NUM_THREADS=1 as 12-17 c16omp1); default none.
# Traced: policy server of GPU 2 (GPU 0 in G): engine and front under nsys launch (CUDA + NVTX, CUDA Graph nodes) and py-spy
# (--nonblocking, 50 Hz, whole run); clients of the traced worker and of int_6 under py-spy; CARLA of the traced worker (int_2;
# victim in S/G) under nsys launch (Vulkan + OS runtime). Captures: see prof_sched.sh.
# py-spy sits outside nsys launch (py-spy --subprocesses -- nsys launch ... python): inside nsys, --subprocesses finds no python
# (dry check 12-19); outside, it samples the engine and its spawned scheduler, and SIGINT writes the file while the server keeps running.
# Before every run: no GPU process of anyone; if another user holds a GPU, check again every 20 min (no start after 03:40).
set -u; export TZ=America/Los_Angeles
LOG=${1:?log name}; shift; SPECS=${*:-"p1s:S:1:900:0 p1g:G:1:900:0 u24a:U:24:1500:0 c24a:C:24:1500:0 c24b:C:24:1500:1 u24b:U:24:1500:1"}
B=/data/users/jinpyo/b2d; SGL=$B/sgl/scripts; DAY=${DAY:-2026-12-20p}; F=$B/results/$DAY; mkdir -p $F
WS='2026-12-20 21:00'; WE='2026-12-21 05:00'; Q220=$B/results/2026-12-16b/queue220
N=/usr/local/bin/nsys; SPY=/data/users/jinpyo/conda_envs/simlingo/bin/py-spy; me=$(id -u)
now(){ date +%s; }
[ $(now) -ge $(date -d "$WS" +%s) ] && [ $(now) -lt $(( $(date -d "$WE" +%s) - 2400 )) ] || { echo "outside the window for new work"; exit 1; }
[ -e $F/$LOG.out ] && { echo "$F/$LOG.out exists"; exit 1; }
[ -s $Q220/queue.xml ] || { echo "$Q220/queue.xml missing"; exit 1; }
ulimit -c 0
gfree(){ for i in $(seq 1 24); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && \
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 1000' | wc -l)" = 0 ] && return 0; sleep 5; done; return 1; }   # as cbat gpu_ok: no compute app, < 1000 MiB on every GPU
leftovers(){ # name : this run's nsys-launched processes survive the driver's group kill: kill by PID (engine, front, CARLA on our ports, this run's nsys / py-spy)
  local p n=$1; for p in $(pgrep -u $me -f "[s]gl_engine.py .*esock_g") $(pgrep -u $me -f "[s]imlingo_sgl_front.*bsock_g") \
      $(pgrep -u $me -f "[C]arlaUE4-Linux-Shipping.*carla-rpc-port=2[78]") $(pgrep -u $me -f "[n]sys launch --session-new=[a-z]*_$n") $(pgrep -u $me -f "[p]y-spy record .*$F/$n/"); do
    echo "  kill leftover pid $p $(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-160)"; kill -KILL $p 2>/dev/null; done; }
chain(){
  local s name L K qdl rev ord pg cw keys x T last=$(( $(date -d "$WE" +%s) - 4800 ))
  for s in $SPECS; do IFS=: read -r name L K qdl rev xe <<< "$s"
    case $L in S) ord=UE2; ux="U_PG=2 U_RG1=0"; pg=2; cw=victim; keys="Eg2 Fg2 Wvictim Cvictim";; G) ord=UE2; ux="U_PG=0 U_RG1=0"; pg=0; cw=victim; keys="Eg0 Fg0 Wvictim Cvictim";;
      U) ord=UE2; ux=""; pg=2; cw=int_2; keys="Eg2 Fg2 Wint_2 Wint_6 Cint_2";; C) ord=CE2; ux=""; pg=2; cw=int_2; keys="Eg2 Fg2 Wint_2 Wint_6 Cint_2";; *) echo "skip $s: layout"; continue;; esac
    T=$F/$name; [ -e $T ] && { echo "$(date '+%F %T %Z') skip $name: exists"; continue; }
    until gfree; do [ $(now) -ge $last ] && { echo "$(date '+%F %T %Z') stop: GPU busy and past 03:40"; return; }
      echo "$(date '+%F %T %Z') GPU processes present before $name; check again in 20 min"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
      for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o user=,pid=,etime=,comm= -p $p; done; sleep 1200; done
    [ $(now) -lt $last ] || { echo "$(date '+%F %T %Z') stop: past 03:40, no new run"; return; }
    x="MODE=mk REPS=1 MAXT=0 STAG=12 QDIR=$Q220 Q_DL=$qdl"
    echo "$(date '+%F %T %Z') $name start: ORDER=$ord K=$K Q_DL=$qdl rev=${rev:-0} PROF_KEYS=[$keys] XENV=[${XENV:-}]"
    mkdir -p $T; bash $B/run/prof_sched.sh $T $K $pg $cw $qdl ${rev:-0} > /dev/null 2>&1 & local SP=$!
    env ${XENV:-} ${xe//,/ } $ux PROF_KEYS="$keys" \
      PFX_ENG="$SPY record --nonblocking -r 50 --idle --subprocesses --format raw -o @D@/spy_engine.txt -- $N launch --session-new=eng_$name -t cuda,nvtx --cuda-graph-trace=node --wait=all" \
      PFX_FRONT="$SPY record --nonblocking -r 50 --idle --subprocesses --format raw -o @D@/spy_front.txt -- $N launch --session-new=front_$name -t cuda,nvtx --cuda-graph-trace=node --wait=all" \
      PFX_CLI="$SPY record --nonblocking -r 50 --idle --format raw -o @D@/spy_client.txt --" \
      PFX_CARLA="$N launch --session-new=carla_${name}_{port} --trace=vulkan,osrt --wait=all env -u CUDA_VISIBLE_DEVICES $B/carla0915_p1/CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port={port} -graphicsadapter={gpu}" \
      B2D_NVTX=1 B2D_NO_RENDER=0 B2D_NO_LANG=fixed CARLA_GDB=3 RES_DAY=$DAY TAG=$name WIN_START="$WS" WIN_END="$WE" EXPECT_GOV=schedutil K=$K FAIL_MAX=1 \
      GATE=0 E2_FORCE=1 B2D_PILOT=1 GATED=1 START_WAIT=poll ORDER="$ord" $x bash $SGL/cbat_w3f.sh > $F/cbat_$name.out 2>&1
    echo "$(date '+%F %T %Z') $name end: $(grep -h "status=" $T/driver.log 2>/dev/null | tail -1)"
    sleep 20; kill $SP 2>/dev/null; leftovers $name; $N sessions list 2>&1 | sed 's/^/  nsys: /' | head -5
    gfree || { echo "$(date '+%F %T %Z') stop: our GPU processes left after $name"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; return; }
    ls -la $T/*/prof $T/*/srv_g$pg/spy_* $T/*/$cw/spy_* 2>/dev/null | sed 's/^/  /'
    if [ $L = S ] || [ $L = G ]; then local m="" f sz   # smoke gate (S, and G = first same-GPU CUDA + Vulkan capture): every report with content, or the chain stops
      for f in prof/eng.nsys-rep prof/front.nsys-rep prof/carla.nsys-rep prof/policy.perf.data prof/carla.perf.data srv_g$pg/spy_engine.txt $cw/spy_client.txt; do
        sz=$(stat -c %s $T/*/$f 2>/dev/null | head -1); case $f in *nsys-rep) mn=1000000;; *perf.data) mn=200000;; *) mn=2000;; esac
        [ "${sz:-0}" -ge $mn ] || m="$m $f(${sz:-0}B)"; done
      [ -z "$m" ] || { echo "$(date '+%F %T %Z') stop: smoke run $name lacks [$m]; see $T/prof_sched.log and */prof/nsys_ctl.log"; return; }
      echo "$(date '+%F %T %Z') smoke gate passed ($name: all reports present)"; fi; done; }
{ [ -n "${WAIT_LOG:-}" ] && { echo "$(date '+%F %T %Z') waiting for chain end in $WAIT_LOG"; until grep -q "chain end" $WAIT_LOG; do sleep 30; done; }; chain; gfree; echo "$(date '+%F %T %Z') chain end; GPU $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; } > $F/$LOG.out 2>&1 < /dev/null &
echo "started; log $F/$LOG.out"
