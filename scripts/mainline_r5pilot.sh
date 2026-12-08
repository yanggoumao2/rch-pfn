#!/usr/bin/env bash
# Round-5 pilot (2026-12-08): round 4 data with the tracking residual input and the extra
# hole-offset score (configs/labutopia/r5/). Five 6000-step runs, evaluated on val only:
#   setsid nohup bash scripts/mainline_r5pilot.sh > logs/mainline/r5/pilot.log 2>&1 &
set -uo pipefail
P=/home/yxy/data/projects/rch-pfn
G=$P/data/system-groups-v3-20261207
cd $P
mkdir -p logs/mainline/r5
say() { echo "$(date -Is) $*"; }
job() {  # variant device
  local v=$1 dev=$2 data=data/mainline-r4-v3-sim_force run=runs/mainline/R5p-$1-s0
  local log=logs/mainline/r5/R5p-$1-s0.log
  {
    echo "train start $(date -Is)"
    .venv/bin/rch-pfn train --config configs/labutopia/r5/pilot/$v.yaml --data $data --run $run --device $dev
    echo "train exit=$? $(date -Is)"
    OMP_NUM_THREADS=2 .venv/bin/python scripts/mainline_eval.py --checkpoint $run/best.pt --data $data \
      --split val --groups $G --output $run/eval-val
    echo "eval val exit=$? $(date -Is)"
    echo "done $(date -Is)"
  } > $log 2>&1
}
launch() { setsid nohup bash -c "$(declare -f job); cd $P; G=$G; job $*" < /dev/null > /dev/null 2>&1 & }
launch sim_force cuda:0
launch sim_force_history1 cuda:1
launch sim_force_lastwin cuda:0
launch sim_force_residual_only cuda:1
launch sim_force_hole_only cuda:0
say "R5 pilot launched"
