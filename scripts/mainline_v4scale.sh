#!/usr/bin/env bash
# C4 scaling curve on the v4 rotor data (team design 2026-12-12, approved scope: 组会纪要 section 6 item 2).
# Arms twopass / onepass / loop x training systems 6 / 12 / 24 x seeds (6 systems: 5 seeds, else 3).
# Configs: configs/labutopia/v4scale/runs/*.yaml (make_configs.py). The 24-system twopass and onepass
# cells are the v4 runs V4-sim_force-s0..2 / V4-rounds1-s0..2 and are only evaluated here.
#   setsid nohup bash scripts/mainline_v4scale.sh > logs/mainline/v4scale/pipeline.log 2>&1 &
# Re-runnable: a run is launched once (its log marks it); a finished run has "^done" in its log;
# a run whose log exists without a live process or "done" is reported as stale and never relaunched
# (move its log and run directory away to retry). Evaluations with a summary.json are skipped.
# GPU slots: a run goes to a GPU only while that GPU has fewer than CAP0/CAP1 training processes
# (v4's own runs count), at least MIN_FREE_MIB free memory, and in total fewer than MAXJOBS trainings.
# cuda:0 is not used while an Isaac simulation runs (p_layer_run.sh / runtime_enter.sh) or while
# $LOG/HOLD_CUDA0 exists and the scale-test layer is not simulated yet (touch it to keep cuda:0 free
# for that simulation; the hold ends by itself at the layer's "driver done").
# The loop arm is skipped until configs/labutopia/v4scale/loop.yaml has a model section (method field).
set -uo pipefail
P=/home/yxy/data/projects/rch-pfn
A=/home/yxy/data/projects/labutopia-20261021/artifacts
D=data/mainline-v4-sim_force                       # training data (v4, 24 training systems)
DC=data/mainline-v4comb-sim_force; GC=$P/data/system-groups-v4comb-20261211   # validation
LST=$A/p-layer-v4scaletest-20261212                 # scale-test simulation layer (task B)
GST=$P/data/system-groups-v4scaletest-20261212; DST=data/mainline-v4scaletest-sim_force
C=configs/labutopia/v4scale; LOG=logs/mainline/v4scale; RUNS=runs/mainline
CAP0=${CAP0:-4}; CAP1=${CAP1:-3}; MAXJOBS=${MAXJOBS:-7}; MIN_FREE_MIB=${MIN_FREE_MIB:-8000}; POLL=${POLL:-300}
cd $P
mkdir -p $LOG
say() { echo "$(date -Is) $*"; }

# priority: the key point (6 systems) with 3 seeds first, then 12 systems, then the 4th/5th seeds
ORDER=()
add() { local arms=$1 n=$2; shift 2; for s in "$@"; do for a in $arms; do ORDER+=("V4S-$a-n$n-s$s"); done; done; }
add "twopass onepass" 6 0 1 2; add loop 6 0 1 2
add "twopass onepass" 12 0 1 2; add loop 12 0 1 2
add "twopass onepass" 6 3 4; add loop 6 3 4
add loop 24 0 1 2
REUSED=(V4-sim_force-s0 V4-sim_force-s1 V4-sim_force-s2 V4-rounds1-s0 V4-rounds1-s1 V4-rounds1-s2)

loop_ready() { grep -q '^model:' $C/loop.yaml; }
enabled() { [[ $1 != V4S-loop-* ]] || loop_ready; }

# preflight: every config loads (train_system_ids must be a known train field) and its systems exist
.venv/bin/python - $C/runs $D/manifest.json <<'PY' || { say "preflight failed: config field missing (train.train_system_ids) or unknown system"; exit 1; }
import json, sys
from pathlib import Path

from rch_pfn.config import load_config
systems = {r["system_id"] for r in json.load(open(sys.argv[2]))["episodes"] if r["split"] == "train"}
assert len(systems) == 24, len(systems)
for path in sorted(Path(sys.argv[1]).glob("*.yaml")):
    loop_yaml = Path(sys.argv[1]).parent.joinpath("loop.yaml").read_text()
    if path.name.startswith("V4S-loop-") and not any(line.startswith("model:") for line in loop_yaml.splitlines()):
        continue
    cfg = load_config(path)
    ids = cfg.train.train_system_ids
    assert set(ids) <= systems and len(ids) == len(set(ids)), path
    n = int(path.stem.split("-n")[1].split("-")[0])
    assert len(ids) == (0 if n == 24 else n), path
print("preflight ok")
PY

job() {  # config run device
  local cfg=$1 run=$RUNS/$2 dev=$3 log=$LOG/$2.log
  {
    echo "train start $(date -Is) device $dev config $cfg sha $(sha256sum $cfg | cut -c1-16)"
    .venv/bin/rch-pfn train --config $cfg --data $D --run $run --device $dev
    echo "train exit=$? $(date -Is)"
    echo "done $(date -Is)"
  } > $log 2>&1
}
launch() { setsid nohup bash -c "$(declare -f job); cd $P; D=$D; LOG=$LOG; RUNS=$RUNS; job $*" < /dev/null > /dev/null 2>&1 & }
trainings() { pgrep -fc "rch-pfn train .*--device ${1:-cuda}" || true; }
isaac_running() { pgrep -f "p_layer_run.sh|runtime_enter.sh" > /dev/null; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1 | tr -d ' '; }
free_gpu() {  # prints a usable device or nothing
  (( $(trainings) < MAXJOBS )) || return
  if (( $(trainings cuda:1) < CAP1 )) && (( $(free_mib 1) >= MIN_FREE_MIB )); then echo cuda:1; return; fi
  if { [[ ! -e $LOG/HOLD_CUDA0 ]] || grep -q "driver done" $LST/status.log 2>/dev/null; } && ! isaac_running && (( $(trainings cuda:0) < CAP0 )) && (( $(free_mib 0) >= MIN_FREE_MIB )); then
    echo cuda:0
  fi
}
state() {  # pending | running | done | stale
  local r=$1
  [[ -e $LOG/$r.log ]] || { echo pending; return; }
  grep -q "^done" $LOG/$r.log && { echo done; return; }
  pgrep -f "rch-pfn train .*--run $RUNS/$r " > /dev/null && { echo running; return; }
  echo stale
}

evaluate() {  # run split data groups tag
  local run=$RUNS/$1 out=$RUNS/$1/eval-$5
  [[ -f $out/summary.json ]] && return
  OMP_NUM_THREADS=2 nice -n 5 .venv/bin/python scripts/mainline_eval.py --checkpoint $run/best.pt --data $3 --split $2 \
    --groups $4 --output $out > $LOG/eval-$1-$5.log 2>&1
  echo "$(date -Is) eval $1 $5 exit=$?"
}
evaluate_run() {  # val always; the scale-test splits once their data is imported
  evaluate $1 val $DC $GC val
  if [[ -f $DST/manifest.json ]]; then
    evaluate $1 test_system $DST $GST scaletest-system
    evaluate $1 test_composition $DST $GST scaletest-composition
  fi
}
import_scaletest() {  # once the scale-test layer is simulated (task B; the simulation itself is started separately)
  [[ -f $DST/manifest.json ]] && return
  grep -q "driver done" $LST/status.log 2>/dev/null || return
  pgrep -f "import-system-groups.*$DST" > /dev/null && return
  say "scale-test import start"
  OMP_NUM_THREADS=2 .venv/bin/rch-pfn import-system-groups --groups $GST --runs $LST/runs \
    --config configs/labutopia/v4/sim_force.yaml --output $DST --workers 8 > $LOG/import-scaletest.log 2>&1
  say "scale-test import exit=$?: $(tail -c 300 $LOG/import-scaletest.log | tr '\n' ' ')"
}

declare -A EVALED
while :; do
  import_scaletest
  pending=0 active=0
  for r in "${ORDER[@]}"; do
    enabled $r || { pending=$((pending + 1)); continue; }
    case $(state $r) in
      pending)
        dev=$(free_gpu)
        if [[ -n $dev ]]; then launch $C/runs/$r.yaml $r $dev; say "launched $r on $dev"; sleep 20; active=$((active + 1))
        else pending=$((pending + 1)); fi ;;
      running) active=$((active + 1)) ;;
      stale) [[ -n ${EVALED[$r]:-} ]] || { say "STALE $r: log without process or done; not relaunched"; EVALED[$r]=stale; } ;;
      done)
        if [[ -z ${EVALED[$r]:-} || ( ${EVALED[$r]} == val && -f $DST/manifest.json ) ]]; then
          grep -q "train exit=0" $LOG/$r.log || { say "$r did not train cleanly"; EVALED[$r]=failed; continue; }
          evaluate_run $r & EVALED[$r]=$([[ -f $DST/manifest.json ]] && echo all || echo val)
        fi ;;
    esac
  done
  for r in "${REUSED[@]}"; do  # v4 runs: only the scale test (v4 already scored val and its own test once)
    [[ -f $DST/manifest.json && -f $RUNS/$r/best.pt && -z ${EVALED[$r]:-} ]] || continue
    if grep -q "^done" logs/mainline/v4/$r.log 2>/dev/null; then
      { evaluate $r test_system $DST $GST scaletest-system; evaluate $r test_composition $DST $GST scaletest-composition; } &
      EVALED[$r]=all
    fi
  done
  if (( active == 0 )) && [[ -f $DST/manifest.json ]]; then
    wait
    all=1
    for r in "${ORDER[@]}" "${REUSED[@]}"; do
      enabled $r || continue
      [[ -f $RUNS/$r/eval-scaletest-system/summary.json || ${EVALED[$r]:-} == failed || ${EVALED[$r]:-} == stale ]] || all=0
    done
    if (( all )); then
      .venv/bin/python $C/scale_table.py --runs $RUNS --order "${ORDER[@]}" "${REUSED[@]}" --output $LOG/scale-summary.json \
        > $LOG/table.log 2>&1 || say "table failed (see $LOG/table.log)"
      (( pending == 0 )) && break
      [[ -n ${WAITED:-} ]] || { say "all enabled runs evaluated (table written); loop arm waits for its model field"; WAITED=1; }
    fi
  fi
  sleep $POLL
done
wait
say "pipeline done: $(tr '\n' ' ' < $LOG/table.log | cut -c1-400)"
