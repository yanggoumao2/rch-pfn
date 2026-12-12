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
# The loop arm (loop.yaml: model.second_pass recurrent, method) is skipped until $LOG/LOOP_READY exists:
# the lead creates it after the model/schema patch is merged and tests/test_hypothesis.py passes here
# (reviewer 审-design-A2 R1); without it the loop configs are neither loaded nor trained.
# Evaluation: val after each run; the scale test (data/mainline-v4scaletest-sim_force) only once
# $LOG/UNBLIND_TEST exists (created by the lead after all runs trained and the C4 pre-registration is
# fixed; reviewer F1). Tables: $LOG/scale-summary-val.json before, $LOG/scale-summary.json after.
# New unseen groups (C4 pre-registration section 3; lead S1): 6 more test groups in a separate manifest
# ($GSN, layer $LSN, imported to $DSN). They count only if the UNBLIND_TEST file has a line "new_groups";
# then unblinding also waits for their import, every run is scored on them too and the table expects
# 180 episodes. Without that line the 90 episodes are scored alone (the new layer is never read).
# HOLD_CUDA0 with a line "scalenew" keeps cuda:0 free until the new layer is simulated as well.
# Restart-safe: the main loop can be killed and restarted (training jobs are separate sessions).
set -uo pipefail
P=/home/yxy/data/projects/rch-pfn
A=/home/yxy/data/projects/labutopia-20261021/artifacts
D=data/mainline-v4-sim_force                       # training data (v4, 24 training systems)
DC=data/mainline-v4comb-sim_force; GC=$P/data/system-groups-v4comb-20261211   # validation
LST=$A/p-layer-v4scaletest-20261212                 # scale-test simulation layer (task B)
GST=$P/data/system-groups-v4scaletest-20261212; DST=data/mainline-v4scaletest-sim_force
LSN=$A/p-layer-v4scalenew-20261212                  # the 6 new unseen test groups (lead S1)
GSN=$P/data/system-groups-v4scalenew-20261212; DSN=data/mainline-v4scalenew-sim_force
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

loop_ready() { [[ -f $LOG/LOOP_READY ]] && grep -q '^model:' $C/loop.yaml; }
enabled() { [[ $1 != V4S-loop-* ]] || loop_ready; }

# preflight: every config loads (train_system_ids must be a known train field) and its systems exist
LOOP=$(loop_ready && echo 1 || echo 0)
.venv/bin/python - $C/runs $D/manifest.json $LOOP <<'PY' || { say "preflight failed: config field missing (train.train_system_ids) or unknown system"; exit 1; }
import json, sys
from pathlib import Path

from rch_pfn.config import load_config
systems = {r["system_id"] for r in json.load(open(sys.argv[2]))["episodes"] if r["split"] == "train"}
assert len(systems) == 24, len(systems)
for path in sorted(Path(sys.argv[1]).glob("*.yaml")):
    if path.name.startswith("V4S-loop-") and sys.argv[3] != "1":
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
held() {  # HOLD_CUDA0 keeps cuda:0 for the scale-test layer(s) until they are simulated
  [[ -e $LOG/HOLD_CUDA0 ]] || return 1
  grep -q "driver done" $LST/status.log 2>/dev/null || return 0
  grep -q scalenew $LOG/HOLD_CUDA0 && ! grep -q "driver done" $LSN/status.log 2>/dev/null
}
free_gpu() {  # prints a usable device or nothing
  (( $(trainings) < MAXJOBS )) || return
  if (( $(trainings cuda:1) < CAP1 )) && (( $(free_mib 1) >= MIN_FREE_MIB )); then echo cuda:1; return; fi
  if ! held && ! isaac_running && (( $(trainings cuda:0) < CAP0 )) && (( $(free_mib 0) >= MIN_FREE_MIB )); then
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
  # a restarted main loop must not start a second copy of an evaluation still running from before
  pgrep -f "mainline_eval.py --checkpoint $run/best.pt .*--output $out\$" > /dev/null && return
  OMP_NUM_THREADS=2 nice -n 5 .venv/bin/python scripts/mainline_eval.py --checkpoint $run/best.pt --data $3 --split $2 \
    --groups $4 --output $out > $LOG/eval-$1-$5.log 2>&1
  echo "$(date -Is) eval $1 $5 exit=$?"
}
# Review F1 (reviewer/审-design-A.md): the scale test is scored only after the lead creates
# $LOG/UNBLIND_TEST, once every enabled run (loop arm included) has trained and the C4 scaling
# pre-registration is fixed with its sha256 on the workstation. Until then only val is evaluated.
new_groups() { grep -q '^new_groups' $LOG/UNBLIND_TEST 2>/dev/null; }
unblinded() { [[ -f $LOG/UNBLIND_TEST && -f $DST/manifest.json ]] && { ! new_groups || [[ -f $DSN/manifest.json ]]; }; }
SCALE_TAGS() { echo scaletest-system scaletest-composition $(new_groups && echo scalenew-system); }
evaluate_scaletest() {
  evaluate $1 test_system $DST $GST scaletest-system
  evaluate $1 test_composition $DST $GST scaletest-composition
  if new_groups; then evaluate $1 test_system $DSN $GSN scalenew-system; fi
}
scaletest_done() { local t; for t in $(SCALE_TAGS); do [[ -f $RUNS/$1/eval-$t/summary.json ]] || return 1; done; }
evaluate_run() {  # val always; the scale-test splits only when unblinded
  evaluate $1 val $DC $GC val
  if unblinded; then evaluate_scaletest $1; fi
}
import_layer() {  # name layer groups data: once the layer is simulated (the simulation itself is started separately)
  [[ -f $4/manifest.json ]] && return
  grep -q "driver done" $2/status.log 2>/dev/null || return
  pgrep -f "import-system-groups.*$4" > /dev/null && return
  say "$1 import start"
  OMP_NUM_THREADS=2 .venv/bin/rch-pfn import-system-groups --groups $3 --runs $2/runs \
    --config configs/labutopia/v4/sim_force.yaml --output $4 --workers 8 > $LOG/import-$1.log 2>&1
  say "$1 import exit=$?: $(tail -c 300 $LOG/import-$1.log | tr '\n' ' ')"
}
import_scaletest() { import_layer scaletest $LST $GST $DST; import_layer scalenew $LSN $GSN $DSN; }

declare -A EVALED   # val | all | failed | stale (rebuilt after a restart; finished evaluations are skipped)
table() {  # val-only table before unblinding, the full table after
  local out=$LOG/scale-summary-val.json
  unblinded && out=$LOG/scale-summary.json
  # pre-registered missing runs: one name per line in $LOG/REGISTERED_MISSING (lead; reviewer R2)
  .venv/bin/python $C/scale_table.py --runs $RUNS --order "${ORDER[@]}" "${REUSED[@]}" --output $out \
    $(unblinded && echo --scaletest --tags $(SCALE_TAGS) --expect-episodes $(new_groups && echo 180 || echo 90) \
      --registered-missing $(cat $LOG/REGISTERED_MISSING 2>/dev/null)) > $LOG/table.log 2>&1 || say "table failed (see $LOG/table.log)"
}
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
        if [[ -z ${EVALED[$r]:-} ]] || { [[ ${EVALED[$r]} == val ]] && unblinded; }; then
          grep -q "train exit=0" $LOG/$r.log || { say "$r did not train cleanly"; EVALED[$r]=failed; continue; }
          evaluate_run $r & EVALED[$r]=$(unblinded && echo all || echo val)
        fi ;;
    esac
  done
  if unblinded; then  # v4 runs: val exists from v4; only the scale test, after unblinding
    for r in "${REUSED[@]}"; do
      [[ -f $RUNS/$r/best.pt && -z ${EVALED[$r]:-} ]] && grep -q "^done" logs/mainline/v4/$r.log 2>/dev/null || continue
      evaluate_scaletest $r & EVALED[$r]=all
    done
  fi
  if (( active == 0 )); then
    wait
    all=1
    for r in "${ORDER[@]}" "${REUSED[@]}"; do
      enabled $r || continue
      case ${EVALED[$r]:-} in failed|stale) continue ;; esac
      if unblinded; then scaletest_done $r || all=0
      else [[ -f $RUNS/$r/eval-val/summary.json ]] || all=0; fi
    done
    if (( all )); then
      table
      if unblinded && (( pending == 0 )); then break; fi
      [[ -n ${WAITED:-} ]] || { say "all enabled runs evaluated ($(unblinded && echo 'with the scale test' || echo 'val only; waiting for UNBLIND_TEST')); pending $pending"; WAITED=1; }
    fi
  fi
  sleep $POLL
done
wait
say "pipeline done: $(tr '\n' ' ' < $LOG/table.log | cut -c1-400)"
