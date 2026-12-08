#!/usr/bin/env bash
# Main line round 5 (2026-12-08): round 4 data with the tracking residual input and the extra
# hole-offset score (configs/labutopia/r5/). The 6000-step pilot passed its val gate
# (0 % insert hole error 0.31 mm against nominal 0.84; last frame 0.84). Run from anywhere:
#   setsid nohup bash scripts/mainline_r5.sh > logs/mainline/r5/pipeline.log 2>&1 &
# 1. train the seven round-5 variants (15000 steps, seed 0); evaluate each best.pt on val,
#    test_system and test_composition, plus the history-window intervention for sim_force;
# 2. when all seven are done: E5 with the round-5 full, last-frame and last-window beliefs and
#    full_mean, the full model's mean belief as one fixed pose for every episode (E5 v3 showed a
#    fixed pose shift can rescue episodes on its own); same episodes as E5 v3; the sims run alone
#    so the runner's timeouts see no GPU contention;
# 3. when the E5 driver is done: the two attribution runs (residual only, hole score only) and
#    seeds 1 and 2 of full, last-frame and last-window, evaluated like step 1; then the seed summary.
set -uo pipefail
P=/home/yxy/data/projects/rch-pfn
A=/home/yxy/data/projects/labutopia-20261021/artifacts
L=$A/p-layer-v3-20261207
E=$A/p-layer-v3-e5r5-20261208
G=$P/data/system-groups-v3-20261207
D=$P/data/mainline-r4-v3-sim_force
C=configs/labutopia/r5
cd $P
mkdir -p logs/mainline/r5
say() { echo "$(date -Is) $*"; }
job() {  # config run data device intervene
  local cfg=$1 run=runs/mainline/$2 data=data/mainline-r4-v3-$3 dev=$4 iv=$5
  local log=logs/mainline/r5/$2.log
  {
    echo "train start $(date -Is)"
    .venv/bin/rch-pfn train --config $cfg --data $data --run $run --device $dev
    echo "train exit=$? $(date -Is)"
    for split in val test_system test_composition; do
      OMP_NUM_THREADS=2 .venv/bin/python scripts/mainline_eval.py --checkpoint $run/best.pt --data $data \
        --split $split --groups $G --output $run/eval-$split
      echo "eval $split exit=$? $(date -Is)"
    done
    if [[ $iv == 1 ]]; then
      for split in val test_system test_composition; do
        OMP_NUM_THREADS=2 .venv/bin/python scripts/mainline_intervene.py --checkpoint $run/best.pt --data $data \
          --split $split --output $run/intervene-$split
        echo "intervene $split exit=$? $(date -Is)"
      done
    fi
    echo "done $(date -Is)"
  } > $log 2>&1
}
launch() { setsid nohup bash -c "$(declare -f job); cd $P; G=$G; job $*" < /dev/null > /dev/null 2>&1 & }
wait_done() { for r in "$@"; do until grep -q "^done" logs/mainline/r5/$r.log 2>/dev/null; do sleep 300; done; done; }

W1=(R5-sim_force-s0 R5-sim_force_history1-s0 R5-sim_force_lastwin-s0 R5-sim_force_rounds1-s0 R5-sim_force_fm-s0
    R5-deployable-s0 R5-oracle-s0)
if [[ -e logs/mainline/r5/R5-sim_force-s0.log ]]; then
  say "R5 wave 1 already launched, waiting for it"  # restarted orchestrator
else
  launch $C/sim_force.yaml R5-sim_force-s0 sim_force cuda:0 1
  launch $C/sim_force_history1.yaml R5-sim_force_history1-s0 sim_force cuda:1 0
  launch $C/sim_force_lastwin.yaml R5-sim_force_lastwin-s0 sim_force cuda:0 0
  launch $C/sim_force_rounds1.yaml R5-sim_force_rounds1-s0 sim_force cuda:1 0
  launch $C/sim_force_fm.yaml R5-sim_force_fm-s0 sim_force cuda:0 0
  launch $C/deployable.yaml R5-deployable-s0 deployable cuda:1 0
  launch $C/oracle.yaml R5-oracle-s0 oracle cuda:0 0
  say "R5 wave 1 launched"
fi
wait_done "${W1[@]}"
say "R5 wave 1 done: $(grep -h 'train exit' logs/mainline/r5/R5-*-s0.log | tr '\n' ' ')"

if [[ -e $E ]]; then
  say "$E exists, not planning E5"
else
  mkdir -p $E
  cp -rp $L/source $L/bin $E/
  cp -p $L/source.sha256 $L/runner.txt $L/sim_env.txt $L/startup_hold_s.txt $E/
  echo 22 > $E/parallel.txt
  if OMP_NUM_THREADS=4 .venv/bin/python scripts/p_layer_v3/plan_insert.py --groups $G --runs $L/runs --layer $E \
      --splits test-system test-composition \
      --model full=runs/mainline/R5-sim_force-s0/best.pt@$D \
      --model last=runs/mainline/R5-sim_force_history1-s0/best.pt@$D \
      --model lastwin=runs/mainline/R5-sim_force_lastwin-s0/best.pt@$D --constant full; then
    say "E5 (R5 beliefs) planned $(wc -l < $E/runlist.txt) runs"
    setsid nohup bash $P/scripts/p_layer_run.sh $E > $E/driver.out 2>&1 < /dev/null &
    say "E5 (R5 beliefs) driver started"
    until grep -q "driver done\|driver paused" $E/status.log 2>/dev/null; do sleep 300; done
    say "E5 driver: $(tail -n 1 $E/status.log)"
    OMP_NUM_THREADS=4 .venv/bin/python scripts/p_layer_v3/e5_summary.py $E --out $E/e5-summary.json
    say "E5 summary exit=$?"
  else
    say "E5 plan failed"
  fi
fi

W2=(R5-sim_force_residual_only-s0 R5-sim_force_hole_only-s0 R5-sim_force-s1 R5-sim_force-s2
    R5-sim_force_history1-s1 R5-sim_force_history1-s2 R5-sim_force_lastwin-s1 R5-sim_force_lastwin-s2)
launch $C/sim_force_residual_only.yaml R5-sim_force_residual_only-s0 sim_force cuda:0 0
launch $C/sim_force_hole_only.yaml R5-sim_force_hole_only-s0 sim_force cuda:1 0
launch $C/seeds/sim_force_s1.yaml R5-sim_force-s1 sim_force cuda:0 0
launch $C/seeds/sim_force_s2.yaml R5-sim_force-s2 sim_force cuda:1 0
launch $C/seeds/sim_force_history1_s1.yaml R5-sim_force_history1-s1 sim_force cuda:0 0
launch $C/seeds/sim_force_history1_s2.yaml R5-sim_force_history1-s2 sim_force cuda:1 0
launch $C/seeds/sim_force_lastwin_s1.yaml R5-sim_force_lastwin-s1 sim_force cuda:0 0
launch $C/seeds/sim_force_lastwin_s2.yaml R5-sim_force_lastwin-s2 sim_force cuda:1 0
say "R5 wave 2 launched"
wait_done "${W2[@]}"
say "R5 wave 2 done: $(grep -h 'train exit' logs/mainline/r5/R5-*.log | tr '\n' ' ')"
.venv/bin/python scripts/mainline_seeds.py --runs runs/mainline --out runs/mainline/R5-seeds.json \
  sim_force=R5-sim_force-s0,R5-sim_force-s1,R5-sim_force-s2 \
  sim_force_history1=R5-sim_force_history1-s0,R5-sim_force_history1-s1,R5-sim_force_history1-s2 \
  sim_force_lastwin=R5-sim_force_lastwin-s0,R5-sim_force_lastwin-s1,R5-sim_force_lastwin-s2
say "seed summary exit=$?"
say "R5 pipeline done"
