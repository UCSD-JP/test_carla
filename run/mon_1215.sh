#!/bin/bash
# mon_1215.sh OUT : policy-server sampler for the 220-route queue runs of window 2026-12-15 (go_1215.sh starts it next to each
# cbat_w3.sh call and kills it after). Finds my SGLang engine main processes (python running sgl_engine.py), the SGLang
# scheduler processes (comm sglang::schedul...) and the front processes (python running simlingo_sgl_front*). From 20 min after
# the engines appear (start and first loads are over), every 30 min: pidstat -t (per thread, 1 s x 30) and perf record -g
# (99 Hz, 30 s; native frames only, py-spy cannot attach here: yama ptrace_scope=1) per role, plus a ps -L snapshot.
# Read-only on the processes it samples; writes only under OUT. Ends when no engine is left or after 6 h.
set -u; export TZ=America/Los_Angeles
O=${1:?out dir}; mkdir -p $O; U=$(id -u); t0=$(date +%s); SPY=/data/users/jinpyo/conda_envs/simlingo/bin/py-spy
pids(){ # role -> comma list of my pids
  case $1 in
    eng) ps -u $U -o pid=,comm=,args= | awk '$2 ~ /^python/ && /sgl_engine\.py/ {print $1}' ;;
    sch) ps -u $U -o pid=,comm= | awk '$2 ~ /^sglang::sched/ {print $1}' ;;
    fro) ps -u $U -o pid=,comm=,args= | awk '$2 ~ /^python/ && /simlingo_sgl_front/ {print $1}' ;;
  esac | head -${MON_N:-1} | paste -sd, -; }   # one process per role (the first one): A1 has one policy stack, A2 four; equal profiling load
log(){ echo "$(date '+%F %T %Z') $*" >> $O/mon.log; }
while [ -z "$(MON_N=99 pids eng)" ]; do [ $(( $(date +%s) - t0 )) -ge 1800 ] && { log "no engine after 30 min; end"; exit 0; }; sleep 10; done
te=$(date +%s); log "engines up: eng=[$(pids eng)] sch=[$(pids sch)] fro=[$(pids fro)]; first sample at +20 min"
i=0; next=$(( te + 1200 ))
while [ -n "$(MON_N=99 pids eng)" ] && [ $(( $(date +%s) - t0 )) -lt 21600 ]; do
  [ $(date +%s) -lt $next ] && { sleep 10; continue; }
  i=$((i+1)); d=$O/s$i; mkdir -p $d; E=$(pids eng); S=$(pids sch); F=$(pids fro)
  log "sample $i: eng=[$E] sch=[$S] fro=[$F]"
  for r in eng sch fro; do p=$(pids $r); [ -n "$p" ] || continue
    pidstat -t -h -p $p 1 30 > $d/pidstat_$r.txt 2>&1 &
    perf record -q -F 99 -g -p $p -o $d/perf_$r.data -- sleep 30 > $d/perf_$r.err 2>&1 &
    ps -L -o pid,tid,psr,pcpu,stat,comm,wchan:32 -p $p --sort=-pcpu > $d/psL_$r.txt 2>&1
  done; wait
  # py-spy (Python function + line, native frames, idle threads): diagnostic runs only (MON_PYSPY=1, jp 12-14; off in the
  # comparison runs of go_1215.sh) and only when jp has set kernel.yama.ptrace_scope=0; 30 s after
  # the pidstat/perf sample so the two do not overlap (it pauses the sampled process per sample); both windows are left out of
  # throughput analysis.
  if [ "${MON_PYSPY:-0}" = 1 ] && [ "$(cat /proc/sys/kernel/yama/ptrace_scope)" = 0 ]; then
    for r in eng sch fro; do p=$(pids $r); [ -n "$p" ] || continue; p=${p%%,*}
      $SPY record -p $p -d 30 -r 50 --native --idle -t -f raw -o $d/pyspy_$r.txt > $d/pyspy_$r.err 2>&1 &
    done; wait
  else echo "MON_PYSPY=${MON_PYSPY:-0} ptrace_scope=$(cat /proc/sys/kernel/yama/ptrace_scope): no py-spy" > $d/pyspy_skipped.txt; fi
  for r in eng sch fro; do [ -s $d/perf_$r.data ] && perf report -i $d/perf_$r.data --stdio --no-children --sort comm,dso,sym 2>/dev/null | grep -v '^#' | grep -v '^$' | head -60 > $d/perf_$r.top.txt; done
  log "sample $i done"; next=$(( next + 1800 ))
done
log "end (engines left: [$(pids eng)])"
