#!/usr/bin/env bash
# E6 (2026-12-07): seeds 1 and 2 of the four round-3 C1 variants (seed 0 = R3-<variant>-s0).
# Each job trains, then evaluates best.pt on val, test_system and test_composition exactly as
# round 3 did (scripts/mainline_eval.py, CPU), and runs the history-window intervention on the
# full-history model. Run from the rch-pfn root: bash scripts/mainline_e6.sh
set -uo pipefail
cd /home/yxy/data/projects/rch-pfn
mkdir -p logs/mainline/e6
job() {  # variant seed data device
  local v=$1 k=$2 data=data/mainline-r2-v2.1-p-$3 dev=$4 run=runs/mainline/E6-$1-s$2
  local log=logs/mainline/e6/E6-$1-s$2.log
  {
    echo "train start $(date -Is)"
    .venv/bin/rch-pfn train --config configs/labutopia/e6/${v}_s$k.yaml --data $data --run $run --device $dev
    echo "train exit=$? $(date -Is)"
    for split in val test_system test_composition; do
      OMP_NUM_THREADS=2 .venv/bin/python scripts/mainline_eval.py --checkpoint $run/best.pt --data $data \
        --split $split --groups data/system-groups-v2.1-20261108 --output $run/eval-$split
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
for k in 1 2; do
  dev=cuda:$((k - 1))
  setsid nohup bash -c "$(declare -f job); job sim_force $k sim_force $dev" < /dev/null > /dev/null 2>&1 &
  setsid nohup bash -c "$(declare -f job); job sim_force_history1 $k sim_force $dev" < /dev/null > /dev/null 2>&1 &
  setsid nohup bash -c "$(declare -f job); job deployable $k deployable $dev" < /dev/null > /dev/null 2>&1 &
  setsid nohup bash -c "$(declare -f job); job oracle $k oracle $dev" < /dev/null > /dev/null 2>&1 &
done
echo "E6 launched $(date -Is)"
