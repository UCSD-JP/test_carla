#!/bin/bash
# cpuwatch.sh DIR SECONDS : waits for DIR/srv_g2/tid and srv_g3/tid, then every 0.5 s logs, per server model thread,
# the CPU it is on (stat field 39) and that CPU scaling_cur_freq (requested kHz) to DIR/cpuwatch.csv. Read-only.
D=$1; S=${2:-150}
for k in $(seq 300); do [ -s $D/srv_g2/tid ] && [ -s $D/srv_g3/tid ] && break; sleep 1; done
T2=$(cat $D/srv_g2/tid); T3=$(cat $D/srv_g3/tid); echo "t,gpu,tid,cpu,cur_khz" > $D/cpuwatch.csv
end=$(( $(date +%s) + S ))
while [ $(date +%s) -lt $end ]; do t=$(date +%s.%N)
  for x in 2:$T2 3:$T3; do g=${x%%:*}; T=${x#*:}; c=$(awk "{print \$39}" /proc/$T/stat 2>/dev/null) || continue
    [ -n "$c" ] && echo "$t,$g,$T,$c,$(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq)" >> $D/cpuwatch.csv; done
  sleep 0.5; done
