#!/usr/bin/env bash
# C straightening comparison on the HP: 30 pairs, true values only, no training (diagnose 2026-12-13; DRAFT for
# reviewer and lead; the lead launches it; the start time is Kunyu's call).
# Pre-registration: reports/mainline/C摆正对比/预登记-20261213/C摆正对比-预登记.md (9fb83063), sections 2, 4, 7, 8.
#
# What runs (90 simulations): phase 1 = each of the N cases once with the V5 rotor runner built with --repair-mode but
#   without a plan (nominal insertion; the "first half" and the source of the t_d truth); then c_align_plan.py (CPU)
#   writes oracle and oracle_tip per case; phase 2 = those 2N repair runs, the two arms of a case next to each other.
#   After: replay_check.py (CPU) compares every repair run with its phase-1 run before insert_start (check 1 at run
#   time), the per-run exit codes are listed, and the processes are inspected.
# GPU: cuda:1 only (sim_env CUDA_VISIBLE_DEVICES=1), 3 instances at a time; before each phase cuda:1 must have >= 12000
#   MiB free (checked every 60 s, at most 20 min, else STOP). HOLD_CUDA0 is NOT written; while this runs,
#   mainline_v5.sh's isaac_running() holds new cuda:0 trainings (known cost, sealed record). No training is touched.
# Limits: each simulation `timeout 2700` (45 min; exit 124 = timed out = execution failure, recorded, NOT rerun:
#   RETRIES=0 in this layer's copy of p_layer_run.sh, no MANIFEST resample); the whole script stops at 14 h (pre-registration revision 1, main 33980dd)
#   (DEADLINE_S): PAUSED is written (no new case), the layer's running instances get SIGTERM, unfinished cases are
#   "not run". Exit codes of this script: 0 all done, 3 STOP (a guard or step failed), 4 the 14 h limit was reached.
# Writes only: $T (log, checks) and the new layer $E. src/rch_pfn, the repository, mainline_v5.sh, mainline_eval.py
#   untouched; no V5 test / sealed / dev / sweep layer read; never creates logs/mainline/v5/UNBLIND_TEST.
#
# Incomplete pairs (reviewer, lead; fixed before the run): a case whose oracle or oracle_tip run is missing (not run at
#   the limit, no outcome.json) or whose replay check fails is an incomplete pair: it does NOT enter McNemar or the
#   success-rate difference, it is listed in $T/pairs.txt (and not-run.txt), and the miss rate is reported for the
#   actual number of complete pairs. This script only lists the pairs; it judges nothing.
#
#   setsid nohup bash $T/bin/hp_c_align.sh > /dev/null 2>&1 < /dev/null &      (log: $T/run.log)
#
# Inputs (must exist and match $T/bin/expected.sha256 before the start):
#   $T/bin/{hp_c_align.sh, scripts/fork_repair/{c_align_plan.py, oracle_tip.py}, expected.sha256} (expected.sha256 also
#   covers $T/cases-in/sha256.txt and the nominal grasp file; the case files are checked against cases-in/sha256.txt)
#   $CIN/cases/<case>.json and $CIN/runlist.txt ("<case> <prepared stage>", N lines): the 30 sealed C episodes
#   (0.20 mm liner) written by the extraction script of pre-registration section 1 (NOT part of this script; its sha
#   and the case list are committed by the lead before any episode is generated). Case ids must start with v5-.
set -uo pipefail
P=/home/yxy/data/projects/rch-pfn; LAB=/home/yxy/data/projects/labutopia-20261021; A=$LAB/artifacts
T=${C_TEAM_DIR:-/home/yxy/data/projects/rch-pfn-team/diagnose/c-align}; BIN=$T/bin; PY=$P/.venv/bin/python
CIN=${C_CASES:-$T/cases-in}; N_EXPECTED=${C_N:-30}
LD=$A/p-layer-v5dev-20261213        # source modules only (copied as the grip smoke did; no dev episode is read)
X=$A/p-layer-v4ext-20261211         # pinned LabUtopia runner source and nominal grasp
DAY=$(date +%Y%m%d); E=$A/p-layer-c-align-$DAY
SIM_TIMEOUT_S=2700; DEADLINE_S=${C_DEADLINE_S:-50400}; PARALLEL=3; MIN_FREE_MIB=12000
START=$(date +%s); DEADLINE=$((START + DEADLINE_S))
mkdir -p $T; exec >> $T/run.log 2>&1
say() { echo "$(date -Is) $*"; }
die() { say "STOP: $*"; exit 3; }
left() { echo $((DEADLINE - $(date +%s))); }
count() { local c; c=$(grep -c "$1" "$2" 2>/dev/null); echo "${c:-0}"; }  # 0 also when the file is missing

say "c-align 0. guards"
export PYTHONDONTWRITEBYTECODE=1   # no __pycache__ anywhere
(cd $BIN && sha256sum -c --quiet expected.sha256) || die "bin/ or cases-in differ from the approved expected.sha256"
(cd $CIN && sha256sum -c --quiet sha256.txt) || die "cases-in differ from cases-in/sha256.txt"
pgrep -f "p_layer_run.sh|runtime_enter.sh" > /dev/null && die "an Isaac layer is already running"
[[ -e $E ]] && die "layer $E exists (no overwrite)"
for bad in sealed test dev sweep v6pre twin; do [[ ${CIN,,} == *$bad* ]] && die "refusing cases path $CIN"; done
[[ -f $CIN/runlist.txt ]] || die "no $CIN/runlist.txt"
n=$(grep -c . $CIN/runlist.txt); [[ $n -eq $N_EXPECTED ]] || die "runlist has $n cases, expected $N_EXPECTED"
while read -r id stage; do
  [[ -n $id ]] || continue
  [[ $id == v5-* && -n $stage && -f $CIN/cases/$id.json ]] || die "bad runlist line: $id $stage"
done < $CIN/runlist.txt
[[ -e $P/logs/mainline/v5/UNBLIND_TEST ]] && say "note: UNBLIND_TEST exists (not touched here)"

say "c-align 1. layer $E"
mkdir -p $E/bin $E/cases
cp -a $LD/source $E/ || die "copy source"; rm -rf $E/source/__pycache__ $E/source/insertion_probe_v5.py
ARGS=(--touch-uv-mm 1.2,0 -1.2,0 0,1.2 0,-1.2 --clear-mm 3 --touch-mm 11 --holes A=-45 B=45
      --nominal-grasp $X/bin/nominal_grasp.json --extra-case-prefix v5-)
# the same build without --repair-mode must be the reviewed V5 runner (97614d12c6c8d2ad)
(cd $P/scripts/p_layer_v3 && $PY make_rotor_runner.py $X/source/insertion_perturbation_pilot.py $T/v5-check.py "${ARGS[@]}") \
  || die "V5 runner build"
[[ $(sha256sum $T/v5-check.py | cut -c1-16) == 97614d12c6c8d2ad ]] || die "V5 runner build differs from 97614d12c6c8d2ad"
rm -f $T/v5-check.py
(cd $P/scripts/p_layer_v3 && $PY make_rotor_runner.py $X/source/insertion_perturbation_pilot.py \
  $E/source/insertion_probe_v5.py "${ARGS[@]}" --repair-mode) || die "repair-mode runner build"
echo insertion_probe_v5.py > $E/runner.txt
cp -p $LD/sim_env.txt $LD/startup_hold_s.txt $LD/startup_stall_s.txt $E/ || die "copy layer settings"
printf "\nCUDA_VISIBLE_DEVICES=1\n" >> $E/sim_env.txt; echo $PARALLEL > $E/parallel.txt
cp -p $P/scripts/p_layer.py $E/bin/
# this layer's driver: 45 min per simulation, no retry (the repository script stays unchanged)
sed -e 's/timeout 3600 bash/timeout '$SIM_TIMEOUT_S' bash/' -e 's/^RETRIES=2 /RETRIES=0 /' $P/scripts/p_layer_run.sh > $E/bin/p_layer_run.sh
[[ $(grep -c "timeout $SIM_TIMEOUT_S bash" $E/bin/p_layer_run.sh) -eq 1 && $(grep -c '^RETRIES=0 ' $E/bin/p_layer_run.sh) -eq 1 ]] \
  || die "driver copy: timeout or RETRIES not set exactly once"
cp -a $CIN/cases/. $E/cases/; cp -p $CIN/runlist.txt $E/runlist-phase1.txt; cp -p $E/runlist-phase1.txt $E/runlist.txt
(cd $E/source && sha256sum *.py > ../source.sha256); sha256sum $E/bin/p_layer_run.sh $E/runlist.txt >> $E/source.sha256
echo "C straightening comparison (pre-registration 9fb83063): true values only, no training; cuda:1." > $E/notes.txt
say "runner $(sha256sum $E/source/insertion_probe_v5.py | cut -c1-16), $(wc -l < $E/runlist.txt) phase-1 cases"

# 14 h limit: stop new cases, stop this layer's running instances; the main loop sees $E/DEADLINE
( sleep $DEADLINE_S
  if [[ ! -f $T/FINISHED ]]; then
    touch $E/PAUSED $E/DEADLINE; say "DEADLINE ${DEADLINE_S}s reached: PAUSED, stopping this layer's instances"
    pkill -TERM -f "/work/${E#$LAB/}/source/" ; sleep 60; pkill -KILL -f "/work/${E#$LAB/}/source/"
  fi ) &
WATCH=$!

run_phase() {  # run_phase NAME: wait for cuda:1, run the driver until "driver done", PAUSED, or the deadline
  local name=$1 w0 f1 lines0
  w0=$(date +%s)
  until f1=$(nvidia-smi --query-gpu=memory.free -i 1 --format=csv,noheader,nounits | tr -d ' '); (( f1 >= MIN_FREE_MIB )); do
    (( $(date +%s) - w0 > 1200 )) && die "cuda:1 free ${f1} MiB < $MIN_FREE_MIB for 20 min before $name (nothing killed)"
    [[ -f $E/DEADLINE ]] && return 4
    say "waiting: cuda:1 free ${f1} MiB"; sleep 60; done
  lines0=$(count "driver done\|driver paused" $E/status.log)
  say "$name start (cuda:1 free ${f1} MiB, $(( $(left) / 60 )) min left)"
  setsid nohup bash $E/bin/p_layer_run.sh $E > $E/driver-$name.out 2>&1 < /dev/null &
  sleep 60
  say "GPU after start (read only):"; nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader | sed 's/^/  /'
  until (( $(count "driver done\|driver paused" $E/status.log) > lines0 )); do
    if [[ -f $E/DEADLINE ]] && ! pgrep -f "p_layer_run.sh $E" > /dev/null; then break; fi
    sleep 60; done
  say "$name ended: $(grep -c '^.* end ' $E/status.log) runs ended so far"
  [[ -f $E/DEADLINE ]] && return 4
  return 0
}

code=0
run_phase phase1 || code=$?
if (( code == 0 )); then
  say "c-align 2. plan oracle / oracle_tip from the phase-1 runs (CPU)"
  (cd $BIN/scripts/fork_repair && CUDA_VISIBLE_DEVICES="" nice -n 10 $PY c_align_plan.py --layer $E --nominal-grasp $X/bin/nominal_grasp.json) \
    || die "c_align_plan.py failed"
  cat $E/runlist-phase1.txt $E/runlist-phase2.txt > $E/runlist.txt
  sha256sum $E/runlist-phase2.txt $E/c-plan.json >> $E/source.sha256
  run_phase phase2 || code=$?
fi
touch $T/FINISHED; pkill -P $WATCH 2>/dev/null; kill $WATCH 2>/dev/null

say "c-align 3. checks (CPU, read only)"
# per-run exit codes as the driver recorded them (124 = the 45 min timeout); cases without a run are "not run"
grep " end " $E/status.log | sed 's/^[^ ]* end //' > $T/exit-codes.txt
awk '{print $1}' $E/runlist.txt | while read -r id; do [[ -d $E/runs/$id ]] || echo "$id not_run"; done > $T/not-run.txt
say "runs ended: $(wc -l < $T/exit-codes.txt); nonzero exit: $(grep -vc 'exit=0 ' $T/exit-codes.txt); not run: $(wc -l < $T/not-run.txt)"
pairs=()
for r in $E/runs/*-ins-*; do
  [[ -f $r/episode/outcome.json ]] || continue
  src=${r%-ins-*}; [[ -f $src/episode/outcome.json ]] && pairs+=("$src:$r"); done
if (( ${#pairs[@]} )); then
  CUDA_VISIBLE_DEVICES="" $PY $P/scripts/p_layer_v3/replay_check.py --pairs "${pairs[@]}" --output $T/replay-check.json \
    && say "replay check written (${#pairs[@]} pairs)" || say "replay check FAILED or did not pass: see $T/replay-check.json"
fi
# pairs: complete = phase-1 run and both arms have outcome.json (replay failures are applied from replay-check.json)
awk '{print $1}' $E/runlist-phase1.txt 2>/dev/null | while read -r id; do
  o=$E/runs/$id-ins-oracle/episode/outcome.json; t=$E/runs/$id-ins-oracle-tip/episode/outcome.json
  [[ -f $E/runs/$id/episode/outcome.json && -f $o && -f $t ]] && echo "$id complete" || echo "$id incomplete"
done > $T/pairs.txt
say "pairs: $(grep -c ' complete' $T/pairs.txt) complete, $(grep -c ' incomplete' $T/pairs.txt) incomplete (not in the test)"
say "process inspection:"
pgrep -fa "p_layer_run.sh $E|/work/${E#$LAB/}/source/" | sed 's/^/  left: /' || say "  no process of this layer left"
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader | sed 's/^/  /'
say "done (code $code). cuda:1 no longer used by this script. Verdict: design-2 by section 3; this script judges nothing."
exit $code
