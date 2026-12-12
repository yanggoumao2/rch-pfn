#!/usr/bin/env bash
# C2 v4 pre-registered training and evaluation (reports/mainline/C2rotor/预注册.md, approved by Kunyu
# 2026-12-11). Run from anywhere:
#   setsid nohup bash scripts/mainline_v4.sh > logs/mainline/v4/pipeline.log 2>&1 &
# 1. wait for the import of data/mainline-v4-sim_force, run the post-import checks (stop on failure),
#    store the pre-registration and its sha256 in the data directory;
# 2. train the 13 pre-registered runs in two waves on two GPUs (best.pt by val loss); every run
#    directory gets the pre-registration before training starts;
#    training starts only after the test-only pair extension layer is done (no GPU sharing with its
#    simulations) and the combined evaluation data (validation and test episodes of both layers) is imported;
# 3. evaluate every run on val; the sanity gate (two-pass s0 val C error below nominal at 0 %) must
#    pass before any test record is scored; then test_system and test_composition once, the
#    known-rotor references and the H1-H3 statistics.
set -uo pipefail
P=/home/yxy/data/projects/rch-pfn
A=/home/yxy/data/projects/labutopia-20261021/artifacts
L=$A/p-layer-v4-20261210; LX=$A/p-layer-v4ext-20261211
G=$P/data/system-groups-v4-20261210; GC=$P/data/system-groups-v4comb-20261211
D=data/mainline-v4-sim_force; DC=data/mainline-v4comb-sim_force
C=configs/labutopia/v4; PRE=reports/mainline/C2rotor/预注册.md; LOG=logs/mainline/v4
cd $P
mkdir -p $LOG
say() { echo "$(date -Is) $*"; }

# 1. import and checks (amendment 1: the import is started here when no import is running)
if [[ ! -f $D/manifest.json ]] && ! pgrep -f "import-system-groups.*$D" > /dev/null; then
  say "import start"
  OMP_NUM_THREADS=2 .venv/bin/rch-pfn import-system-groups --groups $G --runs $L/runs \
    --config $C/sim_force.yaml --output $D --workers 12 > $LOG/import.log 2>&1
fi
until [[ -f $D/manifest.json ]] || ! pgrep -f "import-system-groups.*$D" > /dev/null; do sleep 60; done
[[ -f $D/manifest.json ]] || { say "import failed: $(tail -c 400 $LOG/import.log)"; exit 1; }
say "import: $(tail -c 300 $LOG/import.log | tr '\n' ' ')"
if [[ -f $D/prereg.sha256 && -f $LOG/import-check.json ]]; then say "checks already passed, skipped"; else
OMP_NUM_THREADS=4 .venv/bin/python scripts/p_layer_v3/v4_import_check.py --data $D --config $C/sim_force.yaml \
  --v3-data data/mainline-r4-v3-sim_force --v3-config configs/labutopia/r5/sim_force.yaml --output $LOG/import-check.json
.venv/bin/python - $LOG/import-check.json <<'PY' || { say "post-import check failed, stop (see import-check.json)"; exit 1; }
import json, sys
c = json.load(open(sys.argv[1]))
sys.exit(0 if c["label_ok"] and c["query_ok"] and c["frames_ok"] else 1)
PY
cp -p $PRE $D/preregistration.md; (cd $D && sha256sum preregistration.md > prereg.sha256)
say "checks passed; pre-registration $(cut -c1-16 $D/prereg.sha256)"
fi

# combined evaluation data (both layers; the extension is test-only). Training waits for the
# extension layer: its Isaac runs take ~40 GB on cuda:0 and the runner timeouts must not see GPU contention.
until grep -q "driver done" $LX/status.log 2>/dev/null; do sleep 300; done
if [[ ! -f $DC/manifest.json ]]; then
  OMP_NUM_THREADS=2 .venv/bin/rch-pfn import-system-groups --groups $GC --runs $L/runs $LX/runs \
    --config $C/sim_force.yaml --output $DC --workers 8 > $LOG/import-comb.log 2>&1
  say "combined import exit=$?: $(tail -c 300 $LOG/import-comb.log | tr '\n' ' ')"
fi
[[ -f $DC/manifest.json ]] || { say "combined import failed"; exit 1; }
# 2. training
job() {  # config run device
  local cfg=$1 run=runs/mainline/$2 dev=$3 log=$LOG/$2.log
  # train refuses a nonempty run directory: the pre-registration (fixed before training, its sha
  # in the log) is copied in after training (fix 2026-12-12: copying it first stopped all 13 runs)
  {
    echo "train start $(date -Is) pre-registration $(cut -c1-16 $D/prereg.sha256)"
    .venv/bin/rch-pfn train --config $cfg --data $D --run $run --device $dev
    echo "train exit=$? $(date -Is)"
    cp -p $D/preregistration.md $D/prereg.sha256 $run/
    echo "done $(date -Is)"
  } > $log 2>&1
}
launch() { setsid nohup bash -c "$(declare -f job); cd $P; D=$D; LOG=$LOG; job $*" < /dev/null > /dev/null 2>&1 & }
wait_done() { for r in "$@"; do until grep -q "^done" $LOG/$r.log 2>/dev/null; do sleep 300; done; done; }
W1=(V4-sim_force-s0 V4-rounds1-s0 V4-bonly-s0 V4-lastwin-s0 V4-sim_force-s1 V4-rounds1-s1 V4-history1-s0)
W2=(V4-bonly-s1 V4-lastwin-s1 V4-sim_force-s2 V4-rounds1-s2 V4-bonly-s2 V4-lastwin-s2)
cfg_of() {  # run name -> config
  local v=${1#V4-}; v=${v%-s*}; local s=${1##*-s}
  [[ $s == 0 ]] && echo $C/$v.yaml || echo $C/seeds/${v}_s$s.yaml
}
# a run is launched once: its log marks it (amendment 2 reruns a run by moving its log and directory away)
launch_wave() {
  local i=0 started=()
  for r in "$@"; do
    [[ -e $LOG/$r.log ]] || { launch $(cfg_of $r) $r cuda:$((i % 2)); started+=($r); }
    i=$((i + 1))
  done
  say "launched: ${started[*]:-none (already running or done)}"
}
launch_wave "${W1[@]}"
# wave 2 waits for wave 1 only when wave 1 is training from scratch (GPU capacity: ~7 runs on two GPUs)
[[ -e $LOG/V4-bonly-s1.log || -e $LOG/V4-sim_force-s2.log ]] || wait_done "${W1[@]}"
launch_wave "${W2[@]}"
wait_done "${W1[@]}"

wait_done "${W2[@]}"
for r in "${W1[@]}" "${W2[@]}"; do grep -q "train exit=0" $LOG/$r.log || { say "$r did not train cleanly, stop"; exit 1; }; done
say "all 13 runs trained"

# 3. evaluation: val, sanity gate, then the test splits once
evaluate() {  # run split
  local run=runs/mainline/$1
  [[ -f $run/eval-$2/summary.json ]] && return
  OMP_NUM_THREADS=2 .venv/bin/python scripts/mainline_eval.py --checkpoint $run/best.pt --data $DC --split $2 \
    --groups $GC --output $run/eval-$2 > $LOG/eval-$1-$2.log 2>&1
  echo "$(date -Is) eval $1 $2 exit=$?"
}
for r in "${W1[@]}" "${W2[@]}"; do evaluate $r val & done; wait
.venv/bin/python - runs/mainline/V4-sim_force-s0/eval-val/summary.json <<'PY' || { say "val sanity gate failed: test not scored"; exit 1; }
import json, sys
s = json.load(open(sys.argv[1]))["by_query_fraction"]["0.00"]
print("val 0 % C error", s["q1"]["hole_error_mm"], "nominal", s["nominal_hole_error_mm"])
sys.exit(0 if s["q1"]["hole_error_mm"] < s["nominal_hole_error_mm"] else 1)
PY
say "val sanity gate passed; scoring the test splits once"
for split in test_system test_composition; do
  for r in "${W1[@]}" "${W2[@]}"; do evaluate $r $split & done; wait
done
.venv/bin/python scripts/p_layer_v3/rotor_reference.py --groups $GC --output $LOG/rotor-reference.json > $LOG/reference.log 2>&1
.venv/bin/python scripts/p_layer_v3/v4_prereg_stats.py --runs runs/mainline --reference $LOG/rotor-reference.json \
  --output $LOG/v4-prereg-stats.json > $LOG/stats.log 2>&1
say "stats exit=$?: $(tr '\n' ' ' < $LOG/stats.log)"
say "pipeline done"
