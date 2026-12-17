#!/bin/bash
# build_local.sh : build the pieces that are not in git because they are copies of third-party code, binaries or route files.
# CPU only, no GPU. Run once after the clone and after setup/relocate.sh. B = the clone (this script's parent directory).
# Needs under B:  carla0915/ (CARLA 0.9.15 + AdditionalMaps), simlingo/ (RenzKa/simlingo @ 743b243), Bench2Drive/ (Thinklab-SJTU @ 55831bf)
# Builds:  carla0915_p1/   symlink tree of carla0915 with the EndPlay-patched binary (analysis/patch_endplay_1215.py)
#          carla_gdb3/PythonAPI  link (CarlaUE4.sh and ep_trace.gdb of that directory are in git)
#          run/inst/       copy of simlingo/Bench2Drive/{leaderboard,scenario_runner} + run/tools/patch_inst.py + leaderboard_evaluator_q.py
#          run/pyshim/team_code, run/routes/r25378.xml, queue220/{queue.xml,queue.tsv,manifest.json}
# Stops if a target exists. Checked on soyorin 2026-12-17 against the directories the measurements used (see docs/SETUP.md).
set -eu
B=$(cd "$(dirname "$0")/.." && pwd); RUN=$B/run; SGL=$B/sgl/scripts; PY=${PY:-python3}
die(){ echo "build_local: $*" >&2; exit 1; }
for d in carla0915/CarlaUE4/Binaries/Linux simlingo/Bench2Drive/leaderboard simlingo/team_code Bench2Drive/leaderboard/data; do [ -d $B/$d ] || die "missing $B/$d"; done
for t in carla0915_p1 run/inst run/pyshim run/routes/r25378.xml queue220; do [ -e $B/$t ] && die "$B/$t exists"; done
X=$B/Bench2Drive/leaderboard/data/bench2drive220.xml
[ "$(md5sum < $X | cut -d' ' -f1)" = 99620ae5adaee3aeb280eff8dd079dde ] || die "bench2drive220.xml is not the file our queue was built from"

# 1. patched CARLA: every entry of carla0915 linked, only the server binary is a new file
C=$B/carla0915; P=$B/carla0915_p1; L=CarlaUE4/Binaries/Linux
mkdir -p $P/$L
for f in $C/*; do n=$(basename $f); [ $n = CarlaUE4 ] || [ $n = CarlaUE4.sh ] || ln -s $f $P/$n; done
cp -p $C/CarlaUE4.sh $P/CarlaUE4.sh
for f in $C/CarlaUE4/*; do n=$(basename $f); [ $n = Binaries ] || ln -s $f $P/CarlaUE4/$n; done
for f in $C/$L/*; do n=$(basename $f); [ $n = CarlaUE4-Linux-Shipping ] || ln -s $f $P/$L/$n; done
$PY -I $B/analysis/patch_endplay_1215.py $C/$L/CarlaUE4-Linux-Shipping $P/$L/CarlaUE4-Linux-Shipping
chmod +x $P/$L/CarlaUE4-Linux-Shipping
[ -e $B/carla_gdb3/PythonAPI ] || ln -s $C/PythonAPI $B/carla_gdb3/PythonAPI

# 2. evaluator copy with our timers, phase log, queue and no-rendering switch
mkdir -p $RUN/inst $RUN/pyshim $RUN/routes
cp -a $B/simlingo/Bench2Drive/leaderboard $B/simlingo/Bench2Drive/scenario_runner $RUN/inst/
$PY -I $RUN/tools/patch_inst.py $RUN/inst
# patch_inst.py adds time.perf_counter() calls to autonomous_agent.py but not the import; the copy in use since 11-20 has this line
A=$RUN/inst/leaderboard/leaderboard/autoagents/autonomous_agent.py
grep -q '^import time$' $A || sed -i '0,/^import carla$/s//import carla\nimport time/' $A
grep -q '^import time$' $A || die "import time not added to $A"
$PY -I $SGL/mk_eval_q.py $RUN/inst/leaderboard/leaderboard/leaderboard_evaluator.py $RUN/inst/leaderboard/leaderboard/leaderboard_evaluator_q.py
ln -s $B/simlingo/team_code $RUN/pyshim/team_code

# 3. route files (from the Bench2Drive checkout; not shipped)
mkdir $RUN/routes/_r25378; $PY -I $B/analysis/mk_queue_list.py $X $RUN/routes/_r25378 25378 > /dev/null
mv $RUN/routes/_r25378/queue.xml $RUN/routes/r25378.xml; rm -r $RUN/routes/_r25378
$PY -I $SGL/mk_queue_xml.py $X $B/queue220 220 b2d-queue-1213
cmp $B/queue220/queue.tsv $B/setup/queue220_ref/queue.tsv || die "queue order differs from setup/queue220_ref"
echo "patched CARLA binary md5 $(md5sum < $P/$L/CarlaUE4-Linux-Shipping | cut -d' ' -f1) (ours: 041f6622fb394037b57cc1ae6dafe0c1)"
echo "queue220/queue.xml md5 $(md5sum < $B/queue220/queue.xml | cut -d' ' -f1) (ours: 77a5afa5478b4665438929462ad95237)"
echo BUILD_LOCAL_OK
