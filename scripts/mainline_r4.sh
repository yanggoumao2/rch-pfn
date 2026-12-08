#!/usr/bin/env bash
# Main line round 4 (2026-12-07): protocol v3 data. Run from anywhere:
#   setsid nohup bash scripts/mainline_r4.sh > logs/mainline/r4/pipeline.log 2>&1 &
# 1. wait for the v3 P layer driver to finish (first pass, requeues and resamples);
# 2. import it three times (sim_force, deployable, recorder_oracle inputs; queries 0-100 % of insert);
# 3. wait until no E6 training process is left (the GPUs are shared);
# 4. train the seven round-4 variants and evaluate each best.pt on val, test_system and
#    test_composition (scripts/mainline_eval.py), plus the history-window intervention for sim_force.
set -uo pipefail
P=/home/yxy/data/projects/rch-pfn
L=/home/yxy/data/projects/labutopia-20261021/artifacts/p-layer-v3-20261207
G=$P/data/system-groups-v3-20261207
cd $P
mkdir -p logs/mainline/r4
say() { echo "$(date -Is) $*"; }

say "waiting for the P layer driver"
until grep -q "driver done\|driver paused" $L/status.log 2>/dev/null; do sleep 120; done
say "P layer: $(.venv/bin/python scripts/p_layer.py status $L | head -n 1)"

for policy in sim_force deployable oracle; do
  out=data/mainline-r4-v3-$policy
  if [[ -f $out/manifest.json ]]; then say "$out exists"; continue; fi
  OMP_NUM_THREADS=2 .venv/bin/rch-pfn import-system-groups --groups $G --runs $L/runs \
      --config configs/labutopia/r4/$policy.yaml --output $out --workers 12 > logs/mainline/r4/import-$policy.log 2>&1 &
done
wait
for policy in sim_force deployable oracle; do
  say "import $policy: $(tail -c 400 logs/mainline/r4/import-$policy.log | tr '\n' ' ')"
done
[[ -f data/mainline-r4-v3-sim_force/manifest.json ]] || { say "sim_force import failed"; exit 1; }

say "waiting for E6 training to finish"
while pgrep -f "rch-pfn train .*runs/mainline/E6-" > /dev/null; do sleep 120; done
say "GPUs free of E6 training"

job() {  # variant data device
  local v=$1 data=data/mainline-r4-v3-$2 dev=$3 run=runs/mainline/R4-$1-s0
  local log=logs/mainline/r4/R4-$1-s0.log
  {
    echo "train start $(date -Is)"
    .venv/bin/rch-pfn train --config configs/labutopia/r4/$v.yaml --data $data --run $run --device $dev
    echo "train exit=$? $(date -Is)"
    for split in val test_system test_composition; do
      OMP_NUM_THREADS=2 .venv/bin/python scripts/mainline_eval.py --checkpoint $run/best.pt --data $data \
        --split $split --groups $G --output $run/eval-$split
      echo "eval $split exit=$? $(date -Is)"
    done
    if [[ $v == sim_force ]]; then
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
launch sim_force sim_force cuda:0
launch sim_force_history1 sim_force cuda:1
launch sim_force_lastwin sim_force cuda:0
launch sim_force_rounds1 sim_force cuda:1
launch sim_force_fm sim_force cuda:0
launch deployable deployable cuda:1
launch oracle oracle cuda:1
say "R4 launched"
