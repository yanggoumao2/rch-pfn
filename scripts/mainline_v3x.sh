#!/usr/bin/env bash
# Evaluation on the extended v3 validation and test splits (2026-12-08, configs/system_groups_v3_ext.json):
# the base val/test episodes plus 144 pair episodes (C2 scored on 30-60 pairs per split instead of
# 3-6) and 30 mid_composition episodes (test_composition success scores with both outcomes).
# Training data, checkpoints and the rounds' own eval-<split> stay as they are. Run from anywhere:
#   setsid nohup bash scripts/mainline_v3x.sh RUN [RUN ...] > logs/mainline/v3x/pipeline-<tag>.log 2>&1 &
# 1. wait for the extension layer driver (done or paused);
# 2. import base + extension val/test runs once per input policy -> data/mainline-v3x-<policy>
#    (same import configs as the round-4/5 training data);
# 3. for each RUN (runs/mainline/<RUN>), once its round pipeline has written
#    eval-test_composition/summary.json: mainline_eval.py on val, test_system and test_composition
#    -> <RUN>/evalx-<split> (CPU, two threads, one at a time);
# 4. scripts/mainline_v3x_summary.py -> runs/mainline/V3X-summary-<first RUN>.json.
# Re-runnable: existing imports and evalx directories are kept.
set -uo pipefail
P=/home/yxy/data/projects/rch-pfn
A=/home/yxy/data/projects/labutopia-20261021/artifacts
L=$A/p-layer-v3ext-20261208
B=$A/p-layer-v3-20261207
G=$P/data/system-groups-v3x-20261208
cd $P
mkdir -p logs/mainline/v3x
say() { echo "$(date -Is) $*"; }
(( $# > 0 )) || { echo "usage: mainline_v3x.sh RUN [RUN ...]" >&2; exit 2; }

say "waiting for the extension layer driver"
until grep -qE "driver (done|paused)" $L/status.log 2>/dev/null; do sleep 120; done
say "extension layer: $(.venv/bin/python scripts/p_layer.py status $L | head -n 1)"

policy() { case $1 in *deployable*) echo deployable ;; *oracle*) echo oracle ;; *) echo sim_force ;; esac; }
for run in "$@"; do
  pol=$(policy $run) out=data/mainline-v3x-$(policy $run)
  [[ -f $out/manifest.json ]] && continue
  OMP_NUM_THREADS=2 .venv/bin/rch-pfn import-system-groups --groups $G --runs $B/runs $L/runs \
      --config configs/labutopia/r4/$pol.yaml --output $out --workers 8 > logs/mainline/v3x/import-$pol.log 2>&1
  say "import $pol exit=$?: $(tail -c 300 logs/mainline/v3x/import-$pol.log | tr '\n' ' ')"
done

for run in "$@"; do
  dir=runs/mainline/$run data=data/mainline-v3x-$(policy $run)
  until [[ -f $dir/eval-test_composition/summary.json ]]; do sleep 300; done
  [[ -f $data/manifest.json ]] || { say "$run: no $data, skipped"; continue; }
  for split in val test_system test_composition; do
    [[ -f $dir/evalx-$split/summary.json ]] && continue
    OMP_NUM_THREADS=2 .venv/bin/python scripts/mainline_eval.py --checkpoint $dir/best.pt --data $data \
      --split $split --groups $G --output $dir/evalx-$split > logs/mainline/v3x/$run-$split.log 2>&1
    say "$run evalx $split exit=$?"
  done
done
.venv/bin/python scripts/mainline_v3x_summary.py --runs runs/mainline --out runs/mainline/V3X-summary-$1.json "$@" \
  > logs/mainline/v3x/summary-$1.txt 2>&1
say "summary exit=$?"
say "v3x pipeline done"
