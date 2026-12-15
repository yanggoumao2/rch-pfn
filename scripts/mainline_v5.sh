#!/usr/bin/env bash
# V5-N1 training and evaluation (team design 2026-12-12; V5 pre-registration, formal version with revision 1,
# sha256 29c7aca1..., with revisions 1 and 2; sections 2, 6 and 7). Run on the workstation after hp_v5full_launch.sh:
#   setsid nohup bash scripts/mainline_v5.sh >> logs/mainline/v5/pipeline.log 2>&1 &
# Runs (real directories under runs/mainline, never symlinks; n* and the unblinding rely on these names):
#   V5-M, V5-O1, V5-O2, V5-O3, V5-O4, V5-O4b, V5-Bonly: seeds s0-s4;  V5-O5, V5-shared_read, V5-Mwide: s0-s2
#   (V5-Bonly = O1 without hole A's history, configs/labutopia/v5base/Bonly.yaml; P2, trained in full and reported)
#   (V5-Mwide = M with the wide prior [0.17, 1.50] mm; it starts with V5-M so sample_size.py's guard sees it).
# Configs: configs/labutopia/v5/runs/<run>.yaml, one per run, plus configs/labutopia/v5/import.yaml for the
# import. The preflight stops the pipeline (nothing trained) while any of them is missing or does not load.
# Data: the layout chosen after the pilot is in $LOG/LAYOUT (written by hp_v5full_launch.sh: layout name,
# main and dev manifest directories, the config copy with that layout). Training waits until both
# simulation layers are done and imported (no GPU sharing with Isaac).
# Order of evaluations (pre-registration section 2 and 6):
#   - every run: in-range validation (eval-val) after training;
#   - out-of-range dev set (eval-ooddev): every run except the V5-M* runs at once; V5-M* only after
#     $LOG/sample-size.json exists. That file is written by configs/labutopia/v5/sample_size.py from
#     V5-O1/O2 s0-s4 eval-ooddev alone, once all ten exist, and never rewritten;
#   - test splits (eval-test-inrange, eval-test-ood; eval-test-ood-k for the K curve): only once $LOG/UNBLIND_TEST exists (the lead creates it
#     when every registered run has trained or is listed in $LOG/REGISTERED_MISSING), the
#     pre-registration on the workstation has the registered sha256, and, if n* asked for more than
#     180 out-of-range episodes, $LOG/ADDED_GROUPS_DONE exists (added groups simulated and imported).
# K curve (H-C2b): V5-M, V5-O4b, V5-O4 and V5-O5 runs also get eval-test-ood-k on the out-of-range test split,
# scripts/mainline_eval.py --candidates 1,3,5,9,17,33 --candidate-seed 0,1,2,3,4; --k-mode forwards for O5 (K
# dropout forwards, seeded by the candidate seed), auto (drawn candidates) for the others. Statistics:
# scripts/v5_stats.py, reading only. Not in this script: the added-group scoring (only if n* > 180).
# Re-runnable as scripts/mainline_v4scale.sh: a run is launched once (its log marks it), a stale run is
# reported and never relaunched, evaluations with a summary.json are skipped.
set -uo pipefail
# Keep the matching evaluator beside this driver, including in a versioned deployment.
EVALUATOR=$(dirname "$(realpath "${BASH_SOURCE[0]}")")/mainline_eval.py
P=${P:-/home/yxy/data/projects/rch-pfn}
A=/home/yxy/data/projects/labutopia-20261021/artifacts
C=configs/labutopia/v5; LOG=logs/mainline/v5; RUNS=runs/mainline
DM=data/mainline-v5-sim_force; DD=data/mainline-v5dev-sim_force
PRE=reports/mainline/V5/预注册.md; PREREG_SHA=29c7aca16cfe583e7cc7c50812a692988f2a72a4286370e312fdd671730768c7
CAP0=${CAP0:-4}; CAP1=${CAP1:-3}; MAXJOBS=${MAXJOBS:-7}; MIN_FREE_MIB=${MIN_FREE_MIB:-8000}; POLL=${POLL:-300}
# O3 (66 core layers, ~58 M parameters): at most O3_CAP O3 trainings per GPU at a time (lead 2026-12-12: 1;
# revise from method's measured step speed). Other runs keep their slots meanwhile.
O3_CAP=${O3_CAP:-1}
cd $P
mkdir -p $LOG
say() { echo "$(date -Is) $*"; }

# O1 and O2 first (n* needs them), then M and the controls, the 3-seed runs last
ORDER=()
add() { local arms=$1; shift; for s in "$@"; do for a in $arms; do ORDER+=("V5-$a-s$s"); done; done; }
add "O1 O2" 0 1 2 3 4
add "M O4b O4" 0 1 2 3 4
add "O3 Bonly" 0 1 2 3 4
add "O5 shared_read Mwide" 0 1 2
m_run() { [[ $1 == V5-M* ]]; }

layout_field() { sed -n "s/^$1 //p" $LOG/LAYOUT 2>/dev/null; }   # LAYOUT lines: "<key> <value>"
GM=$(layout_field main); GD=$(layout_field dev); CFG=$(layout_field config)

evaluate() {  # run split data groups tag [extra evaluator options]
  local run=$RUNS/$1 out=$RUNS/$1/eval-$5
  [[ -f $out/summary.json ]] && return
  pgrep -f "mainline_eval.py --checkpoint $run/best.pt .*--output $out\$" > /dev/null && return
  OMP_NUM_THREADS=2 nice -n 5 .venv/bin/python "$EVALUATOR" --checkpoint $run/best.pt --data $3 --split $2 \
    --groups $4 "${@:6}" --output $out > $LOG/eval-$1-$5.log 2>&1
  echo "$(date -Is) eval $1 $5 exit=$?"
}
nstar_done() { [[ -f $LOG/sample-size.json ]]; }
nstar_inputs_ready() {
  local a s
  for a in O1 O2; do for s in 0 1 2 3 4; do [[ -f $RUNS/V5-$a-s$s/eval-ooddev/summary.json ]] || return 1; done; done
}
compute_nstar() {  # once; sample_size.py refuses to run if any V5-M*/eval-ooddev exists or the output exists
  nstar_done && return
  nstar_inputs_ready || return
  OMP_NUM_THREADS=2 .venv/bin/python $C/sample_size.py --runs $RUNS --config $CFG --output $LOG/sample-size.json \
    > $LOG/sample-size.log 2>&1
  say "n* exit=$?: $(tr '\n' ' ' < $LOG/sample-size.log | cut -c1-300)"
}
needs_added_groups() {
  nstar_done && .venv/bin/python -c "import json,sys; sys.exit(0 if json.load(open('$LOG/sample-size.json'))['test_episodes'] > 180 else 1)"
}
sample_size_ready() {
  nstar_done && .venv/bin/python - "$LOG" <<'PY'
import json, sys
from pathlib import Path
log = Path(sys.argv[1])
n = json.loads((log / "sample-size.json").read_text())["test_episodes"]
sys.exit(0 if type(n) is int and n in range(180, 271, 15) and
         (n == 180 or (log / "ADDED_GROUPS_DONE").is_file()) else 1)
PY
}
prereg_ok() { [[ -f $PRE ]] && [[ $(sha256sum $PRE | cut -d' ' -f1) == "$PREREG_SHA" ]]; }
unblinded() {
  [[ -f $LOG/UNBLIND_TEST ]] && prereg_ok && sample_size_ready &&
    .venv/bin/python scripts/p_layer_v3/v5_unblind_check.py > $LOG/unblind-check.log 2>&1   # revision 10 section 6
}
K_LIST=1,3,5,9,17,33; K_SEEDS=0,1,2,3,4   # H-C2b (pre-registration: K in {1,3,5,9,17,33}, K_train 9)
k_run() { [[ $1 =~ ^V5-(M|O4b|O4|O5)-s[0-9]+$ ]]; }   # the K-curve arms (not Mwide, not shared_read)
k_mode() { [[ $1 == V5-O5-* ]] && echo forwards || echo auto; }
evaluate_test() {
  evaluate $1 test_system $DM $GM test-inrange
  evaluate $1 test_composition $DM $GM test-ood
  if k_run $1; then
    evaluate $1 test_composition $DM $GM test-ood-k --candidates $K_LIST --candidate-seed $K_SEEDS --k-mode $(k_mode $1)
  fi
}
test_done() {  # every test evaluation of a run exists
  [[ -f $RUNS/$1/eval-test-ood/summary.json && -f $RUNS/$1/eval-test-inrange/summary.json ]] || return 1
  ! k_run $1 || [[ -f $RUNS/$1/eval-test-ood-k/summary.json ]]
}
evaluate_run() {  # val and the dev set (M runs only after n*); the test splits only when unblinded
  evaluate $1 val $DM $GM val
  if ! m_run $1 || nstar_done; then evaluate $1 test_composition $DD $GD ooddev; fi
  if unblinded; then evaluate_test $1; fi
}
eval_state() {  # what evaluate_run can have produced by now: val | dev | all
  if unblinded; then echo all; elif ! m_run $1 || nstar_done; then echo dev; else echo val; fi
}
o3_on() { pgrep -fc "rch-pfn train .*--run $RUNS/V5-O3-s[0-9] --device $1" || true; }
slot_ok() {  # run device: the per-GPU cap of the heavy O3 runs
  [[ $1 != V5-O3-* ]] || (( $(o3_on $2) < O3_CAP ))
}
declare -A EVALED   # val | dev | all | failed | stale
schedule_done() {
  local r=$1 stage
  # A missed process check is transient. A subsequent done marker supersedes stale.
  case ${EVALED[$r]:-} in failed|all) return ;; esac
  stage=$(eval_state "$r")
  [[ ${EVALED[$r]:-} == "$stage" ]] && return 0
  if ! grep -q '^train exit=0 ' "$LOG/$r.log"; then
    say "$r did not train cleanly"; EVALED[$r]=failed; return 0
  fi
  EVALED[$r]=$stage
  evaluate_run "$r" &
}
[[ -n ${V5_SOURCE_ONLY:-} ]] && return 0   # tests source the functions above

# preflight 1: the layout chosen after the pilot, the pre-registration, every config
[[ -n $GM && -n $GD && -n $CFG && -f $GM/episodes.json && -f $GD/episodes.json && -f $CFG ]] || {
  say "no layout yet ($LOG/LAYOUT from hp_v5full_launch.sh): stop"; exit 1; }
prereg_ok || { say "pre-registration $PRE missing or not sha256 ${PREREG_SHA:0:16}: stop"; exit 1; }
# run configs for the chosen layout: O1-family clearance read-out = its training families' range (reviewer,
# lead 2026-12-12). Written once here before any training if the files are for another layout; LAYOUT never changes.
lay=$(layout_field layout)
if ! .venv/bin/python $C/make_configs.py --layout "$lay" --check > /dev/null; then
  .venv/bin/python $C/make_configs.py --layout "$lay" || { say "make_configs failed: stop"; exit 1; }
  say "run configs regenerated for layout $lay (clearance read-out); the lead commits configs/labutopia/v5/runs"
fi
.venv/bin/python $C/make_configs.py --layout "$lay" --check || { say "run configs do not match layout $lay: stop"; exit 1; }
missing=()
for f in $C/import.yaml $(for r in "${ORDER[@]}"; do echo $C/runs/$r.yaml; done); do [[ -f $f ]] || missing+=($f); done
(( ${#missing[@]} == 0 )) || { say "configs not settled, missing ${#missing[@]}: ${missing[*]:0:6} ...: stop"; exit 1; }
.venv/bin/python - $C/import.yaml "${ORDER[@]/#/$C/runs/}" <<'PY' || { say "a config does not load: stop"; exit 1; }
import sys
from rch_pfn.config import load_config
for path in sys.argv[1:]:
    load_config(path if path.endswith(".yaml") else path + ".yaml")
print("preflight ok:", len(sys.argv) - 1, "configs load")
PY
say "layout $(layout_field layout): main $GM, dev $GD, config $CFG (sha $(sha256sum $CFG | cut -c1-16)); prereg ${PREREG_SHA:0:16}"

# 1. imports, after both simulation layers are done
LM=$(layout_field layer_main); LD=$(layout_field layer_dev)
import_layer() {  # name layer groups data
  [[ -f $4/manifest.json ]] && return
  until grep -q "driver done" $2/status.log 2>/dev/null; do sleep $POLL; done
  say "$1 import start"
  # lowest CPU priority and 4 workers: the dev layer may still be simulating (lead 2026-12-12: Isaac first)
  OMP_NUM_THREADS=2 nice -n 19 .venv/bin/rch-pfn import-system-groups --groups $3 --runs $2/runs \
    --config $C/import.yaml --output $4 --workers 4 > $LOG/import-$1.log 2>&1
  say "$1 import exit=$?: $(tail -c 300 $LOG/import-$1.log | tr '\n' ' ')"
  [[ -f $4/manifest.json ]] || { say "$1 import failed: stop"; exit 1; }
}
import_layer main $LM $GM $DM
import_layer dev $LD $GD $DD
[[ -f $DM/prereg.sha256 ]] || { cp -p $PRE $DM/preregistration.md; (cd $DM && sha256sum preregistration.md > prereg.sha256); }
say "data ready; pre-registration in $DM ($(cut -c1-16 $DM/prereg.sha256))"

# 2. training and evaluation loop (GPU slots as scripts/mainline_v4scale.sh)
job() {  # config run device
  local cfg=$1 run=$RUNS/$2 dev=$3 log=$LOG/$2.log
  {
    echo "train start $(date -Is) device $dev config $cfg sha $(sha256sum $cfg | cut -c1-16) prereg $(cut -c1-16 $DM/prereg.sha256)"
    .venv/bin/rch-pfn train --config $cfg --data $DM --run $run --device $dev
    echo "train exit=$? $(date -Is)"
    cp -p $DM/preregistration.md $DM/prereg.sha256 $run/
    echo "done $(date -Is)"
  } > $log 2>&1
}
launch() { setsid nohup bash -c "$(declare -f job); cd $P; DM=$DM; LOG=$LOG; RUNS=$RUNS; job $*" < /dev/null > /dev/null 2>&1 & }
trainings() { pgrep -fc "rch-pfn train .*--device ${1:-cuda}" || true; }
# cuda:0 is Isaac's: kept free while a layer runs, and while $LOG/HOLD_CUDA0 exists (a closed-loop layer about to
# start, e.g. hp_v5loop_dev.sh between the dev import and its launch; it removes the file itself).
isaac_running() { [[ -f $LOG/HOLD_CUDA0 ]] || pgrep -f "p_layer_run.sh|runtime_enter.sh" > /dev/null; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1 | tr -d ' '; }
free_gpu() {  # run: prints a usable device or nothing
  (( $(trainings) < MAXJOBS )) || return
  if slot_ok $1 cuda:1 && (( $(trainings cuda:1) < CAP1 )) && (( $(free_mib 1) >= MIN_FREE_MIB )); then echo cuda:1; return; fi
  if slot_ok $1 cuda:0 && ! isaac_running && (( $(trainings cuda:0) < CAP0 )) && (( $(free_mib 0) >= MIN_FREE_MIB )); then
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
while :; do
  compute_nstar
  needs_added_groups && [[ ! -f $LOG/ADDED_GROUPS_DONE && -z ${ADDED_SAID:-} ]] && {
    say "n* asks for more than 180 out-of-range episodes: added groups needed before unblinding (design)"; ADDED_SAID=1; }
  pending=0 active=0
  for r in "${ORDER[@]}"; do
    case $(state $r) in
      pending)
        dev=$(free_gpu $r)
        if [[ -n $dev ]]; then launch $C/runs/$r.yaml $r $dev; say "launched $r on $dev"; sleep 20; active=$((active + 1))
        else pending=$((pending + 1)); fi ;;
      running) active=$((active + 1)) ;;
      stale) [[ -n ${EVALED[$r]:-} ]] || { say "STALE $r: log without process or done; not relaunched"; EVALED[$r]=stale; } ;;
      done) schedule_done "$r" ;;
    esac
  done
  if (( active == 0 && pending == 0 )); then
    wait
    if unblinded; then
      all=1
      for r in "${ORDER[@]}"; do
        case ${EVALED[$r]:-} in failed|stale) continue ;; esac
        test_done $r || all=0
      done
      (( all )) && break
    elif [[ -z ${WAITED:-} ]]; then say "all runs trained; waiting for n* / UNBLIND_TEST"; WAITED=1; fi
  fi
  sleep $POLL
done
wait
say "pipeline done: test splits scored once for every run (statistics: separate script)"
