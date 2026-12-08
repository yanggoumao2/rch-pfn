#!/usr/bin/env bash
# E5 v3 (2026-12-07): insert along the believed hole after the scripted touches.
#   setsid nohup bash scripts/mainline_e5v3.sh > logs/mainline/r4/e5v3.log 2>&1 &
# Waits for the round-4 full-history, last-frame and last-window runs to finish their evaluation,
# then plans the test-system and test-composition episodes with the real hole (upper bound) and
# the three models' hole beliefs at the 0 % insert query (scripts/p_layer_v3/plan_insert.py) and
# runs them with the v3 layer's runner (--repair). Blind insertion is the original episode.
set -uo pipefail
P=/home/yxy/data/projects/rch-pfn
A=/home/yxy/data/projects/labutopia-20261021/artifacts
L=$A/p-layer-v3-20261207
E=$A/p-layer-v3-e5-20261207
G=$P/data/system-groups-v3-20261207
D=$P/data/mainline-r4-v3-sim_force
cd $P
say() { echo "$(date -Is) $*"; }
for v in sim_force sim_force_history1 sim_force_lastwin; do
  say "waiting for R4-$v"
  until grep -q "^done" logs/mainline/r4/R4-$v-s0.log 2>/dev/null; do sleep 300; done
done
[[ -e $E ]] && { say "$E exists"; exit 1; }
mkdir -p $E
cp -rp $L/source $L/bin $E/
cp -p $L/source.sha256 $L/runner.txt $L/sim_env.txt $L/startup_hold_s.txt $E/
echo 22 > $E/parallel.txt
OMP_NUM_THREADS=4 .venv/bin/python scripts/p_layer_v3/plan_insert.py --groups $G --runs $L/runs --layer $E \
    --splits test-system test-composition \
    --model full=runs/mainline/R4-sim_force-s0/best.pt@$D \
    --model last=runs/mainline/R4-sim_force_history1-s0/best.pt@$D \
    --model lastwin=runs/mainline/R4-sim_force_lastwin-s0/best.pt@$D || { say "plan failed"; exit 1; }
say "planned $(wc -l < $E/runlist.txt) runs"
setsid nohup bash $P/scripts/p_layer_run.sh $E > $E/driver.out 2>&1 < /dev/null &
say "E5 v3 driver started"
