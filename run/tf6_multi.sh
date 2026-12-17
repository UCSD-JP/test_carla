#!/bin/bash
# tf6_multi.sh : K TFv6 workers (tf6_one.sh each) on one shared route queue, window Thu 2026-12-17 00:00-08:00 PST, soyorin.
#   bash tf6_multi.sh LAYOUT K NAME
#     LAYOUT  1P3R = every evaluator (the TFv6 model runs inside it) on GPU 0, CARLA servers on GPU 1 / 2 / 3 in turn
#             4PR  = 4(P+R): worker i has its evaluator and its CARLA server on GPU i % 4
#     NAME    results/2026-12-17/tf6/NAME/{w00,w01,...}, queue state in NAME/queue, one dmon in NAME/dmon.txt
# Options: QDIR (directory with queue.xml; default the 48-route queue of 12-14), MAXT (tick cap per route, default 300),
#   STAG (s between worker starts, default 15), TF6_* and WENV as in tf6_one.sh.
# Work is fixed: the queue's routes, each cut at MAXT ticks. End = every worker has written 'ended'.
export TZ=America/Los_Angeles
B=/data/users/jinpyo/b2d; lay=$1; K=$2; name=$3
D=$B/results/2026-12-17/tf6/$name; QDIR=${QDIR:-$B/results/2026-12-14h/queue48}; STAG=${STAG:-15}; export MAXT=${MAXT:-300}
[ $# = 3 ] && [ -f $QDIR/queue.xml ] && [ ! -e $D ] || { echo "usage / missing queue / $D exists; not started"; exit 1; }
case $lay in 1P3R|4PR) ;; *) echo "LAYOUT must be 1P3R or 4PR; not started"; exit 1;; esac
now=$(date +%s); e=$(date -d "2026-12-17 07:45" +%s); [ $now -ge $(date -d "2026-12-17 00:00" +%s) ] && [ $now -lt $e ] || { echo "outside the window; not started"; exit 1; }
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 200 {b = 1} END {exit !b}'; then
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader; echo "a GPU is in use; not started"; exit 1; fi
mkdir -p $D/queue; date > $D/started
echo "layout=$lay K=$K queue=$QDIR/queue.xml routes=$(grep -c '<route ' $QDIR/queue.xml) max_ticks=$MAXT stagger=$STAG" > $D/run.txt
nohup nvidia-smi dmon -s pucm -d 1 -o T > $D/dmon.txt 2>&1 & dm=$!
for i in $(seq 0 $((K - 1))); do
  if [ $lay = 1P3R ]; then pg=0; rg=$(( 1 + i % 3 )); else pg=$(( i % 4 )); rg=$pg; fi
  TF6_NOGATE=1 TF6_NOMON=1 TF6_ROOT=tf6/$name TF6_QSTATE=$D/queue bash $B/run/tf6_one.sh $pg $rg $(( 26000 + 20 * i )) $QDIR $(printf "w%02d" $i) >> $D/launch.log 2>&1
  sleep $STAG
done
n=$(ls $D/w*/started 2>/dev/null | wc -l); echo "workers started: $n of $K" | tee -a $D/run.txt   # a worker stopped by its own pre-flight never writes 'ended'
( trap '' HUP; while [ $(ls $D/w*/ended 2>/dev/null | wc -l) -lt $n ] && [ $(date +%s) -lt $e ]; do sleep 5; done; kill $dm; date > $D/ended
  echo "GPU memory at the end (MiB): $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')" >> $D/run.txt ) > /dev/null 2>&1 < /dev/null &
echo "tf6 multi $name: $n of $K workers launched ($lay); $D"
