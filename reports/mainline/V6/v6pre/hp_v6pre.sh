#!/usr/bin/env bash
# V6 pre-check run on the HP (design3 2026-12-13; lead: judge --full-out wiring; NOT RUN by design3; the lead launches it). NOT a milestone verdict.
# 12 episodes (V6PRE_FALLBACK=1: 9): open-loop ding-uv at holes A and B of v5-fam-C-g03 e13 (small), label clearances
# 0.20/0.30/0.45/0.55 x repeats 1-3 with the gap sweep's seeds (assets already in geometry-sweep-v5-20261213).
# Runner = make_rotor_runner.py UNCHANGED (CLI only); src/rch_pfn untouched. Writes only:
#   $T = /home/yxy/data/projects/rch-pfn-team/design3/v6pre/   (manifest, out/, run.log)
#   $E = labutopia artifacts/p-layer-v6pre-ding-<DAY>/         (new layer directory)
# Preconditions (checked): gates/GATES_PASS from hp_v6pre_gates.sh; bin/expected.sha256 unchanged; HOLD_CUDA0 written
# BY THE LEAD and containing "v6pre"; no compute process on GPU 0; no Isaac running. HOLD_CUDA0 is NOT removed here.
# Prints only pass/fail per item (reviewer2 R4); full results in $T/out/ for the lead and reviewer2.
#   setsid nohup bash $T/bin/hp_v6pre.sh >> $T/run.log 2>&1 < /dev/null &
set -euo pipefail
P=/home/yxy/data/projects/rch-pfn; LAB=/home/yxy/data/projects/labutopia-20261021; A=$LAB/artifacts
T=/home/yxy/data/projects/rch-pfn-team/design3/v6pre; BIN=$T/bin; PY=$P/.venv/bin/python
LD=$A/p-layer-v5dev-20261213; X=$A/p-layer-v4ext-20261211; HOLD=$P/logs/mainline/v5/HOLD_CUDA0
DAY=$(date +%Y%m%d); E=$A/p-layer-v6pre-ding-$DAY; M=$T/manifest-$DAY; O=$T/out
if [[ ${V6PRE_FALLBACK:-0} == 1 ]]; then N=9; FB=--fallback; LEVELS=0.2,0.3,0.55; JCFG=judge-v6pre-9.json
else N=12; FB=; LEVELS=0.2,0.3,0.45,0.55; JCFG=judge-v6pre.json; fi
MAX_WAIT_S=${V6PRE_MAX_WAIT_S:-10800}   # 3 h; estimate ~60 min (追加2 A.1)
say() { echo "$(date -Is) $*"; }
die() { say "STOP: $*"; exit 3; }
trap 'say "STOP: step failed (line $LINENO, exit $?)"' ERR
cd $P

say "v6pre 0. guards"
[[ -f $T/gates/GATES_PASS ]] || die "G1-G3 not passed (run hp_v6pre_gates.sh first)"
(cd $BIN && sha256sum -c --quiet expected.sha256) || die "bin/ changed since the gates"
cmp -s <(tail -n +2 $T/gates/GATES_PASS) $BIN/expected.sha256 || die "bin/expected.sha256 differs from the gated one"
[[ -f $HOLD ]] || die "HOLD_CUDA0 missing: the lead writes it (with 'v6pre') after freeing cuda:0"
grep -q v6pre $HOLD || die "HOLD_CUDA0 is held by someone else: $(cat $HOLD)"
F0=$(nvidia-smi --query-gpu=memory.free -i 0 --format=csv,noheader,nounits | tr -d ' ')   # lead 15:28: V5 runs may share cuda:0
(( F0 >= 24000 )) || die "GPU 0 free ${F0} MiB < 24000 (the lead frees cuda:0 first)"; say "GPU 0 free ${F0} MiB"
pgrep -f "p_layer_run.sh|runtime_enter.sh" > /dev/null && die "Isaac is running"
[[ -e $E || -e $M || -e $O ]] && die "$E, $M or $O exists (no overwrite)"
[[ -e logs/mainline/v5/UNBLIND_TEST ]] && say "note: UNBLIND_TEST exists (not touched here)"
for f in scripts/make_gap_sweep_v5.py configs/labutopia/v5/gap_sweep_v5.json scripts/p_layer_v3/make_rotor_runner.py \
         $A/geometry-sweep-v5-20261213/v5sw-c0{200,300,450,550}/prepared.usda; do [[ -f $f ]] || die "missing $f"; done
say "bin sha: $(cut -c1-16 $BIN/expected.sha256 | tr '\n' ' ')"
say "runner generator sha: $(sha256sum scripts/p_layer_v3/make_rotor_runner.py | cut -c1-16) (unchanged, read only)"

say "v6pre 1. manifest ($N episodes; no simulation)"
mkdir -p $T
$PY $BIN/make_v6pre_manifest.py --project $P --config $BIN/v6pre_config.json --output $M $FB > $T/manifest.log 2>&1 \
  || { cat $T/manifest.log; die "manifest failed"; }
say "manifest: $(tail -1 $T/manifest.log)"

say "v6pre 2. layer"
# leading space on every item: argparse would read "-2,0" as an option (the gap sweep wrote " -1.2,0")
mapfile -t TOUCH < <($PY -c "import json;[print(f' {u:g},{v:g}') for u,v in json.load(open('$BIN/v6pre_config.json'))['action']['touch_uv_mm']]")
[[ ${#TOUCH[@]} -eq 34 ]] || die "expected 34 touch offsets per hole"
mkdir -p $E/bin
cp -a $LD/source $E/; rm -rf $E/source/__pycache__ $E/source/insertion_probe_v5.py
( cd scripts/p_layer_v3 && $PY make_rotor_runner.py $X/source/insertion_perturbation_pilot.py $E/source/insertion_probe_v5.py \
    --nominal-grasp $X/bin/nominal_grasp.json --touch-mm 3 --clear-mm 3 --holes A=-45 B=45 --touch-uv-mm "${TOUCH[@]}" \
    --extra-case-prefix v5- )
echo insertion_probe_v5.py > $E/runner.txt
cp -p $LD/sim_env.txt $LD/startup_hold_s.txt $LD/startup_stall_s.txt $LD/parallel.txt $E/
cp -a $M/cases $E/; cp -p $M/runlist.txt $E/
cp -p scripts/p_layer_run.sh scripts/p_layer.py $BIN/v6pre_config.json $BIN/make_v6pre_manifest.py $E/bin/
(cd $E/source && sha256sum *.py > ../source.sha256)
echo "V6 pre-check (design3 2026-12-13): manifest $M; ding-uv open loop, small only; not V5, not a milestone verdict." > $E/notes.txt
say "layer: runner $(sha256sum $E/source/insertion_probe_v5.py | cut -c1-16), $(wc -l < $E/runlist.txt) cases, parallel $(cat $E/parallel.txt)"
[[ $(wc -l < $E/runlist.txt) -eq $N ]] || die "runlist is not $N cases"
# no MANIFEST: a physics failure is not resampled (the driver's same-case retry is allowed)
setsid nohup bash $E/bin/p_layer_run.sh $E > $E/driver.out 2>&1 < /dev/null &
sleep 60
pgrep -f "p_layer_run.sh $E" > /dev/null || die "driver not running (see $E/driver.out)"
T0=$(date +%s)
until grep -q "driver done" $E/status.log 2>/dev/null; do
  (( $(date +%s) - T0 > MAX_WAIT_S )) && die "driver not done after $MAX_WAIT_S s (layer left running; lead decides)"
  sleep 120; done
say "layer done: $(ls $E/runs | wc -l) runs, $(ls $E/runs/*/episode/motion.json 2>/dev/null | wc -l) motion files, failed dir: $(ls $E/failed 2>/dev/null | wc -l)"
say "cuda:0 no longer used by this script. HOLD_CUDA0 left in place: the lead removes it and resumes V5."

say "v6pre 3. extract + judge (CPU; numbers go to files only)"
export CUDA_VISIBLE_DEVICES=""
mkdir -p $O
$PY $BIN/v6_force_extract.py $E $M $O/extract.json --config $BIN/extract-v6pre.json --levels $LEVELS > $O/extract.log 2>&1 \
  || { tail -5 $O/extract.log; die "extract failed"; }
$PY $BIN/v6m1_judge.py $O/extract.json --config $BIN/$JCFG --out $O/judge.json --full-out $O/judge-full.json > $O/judge.stdout 2>&1 || die "judge failed"
$PY $BIN/g_checks.py mirror $O/extract.json --config $BIN/$JCFG --out $O/mirror.json
$PY $BIN/g_checks.py cross $O/judge-full.json $O/mirror.json --out $O/cross.json || say "note: judge and g_checks disagree (see out/cross.json; report)"
(cd $O && sha256sum *.json > outputs.sha256)
say "v6pre 4. results only (reviewer2 R4: no widths, no forces)"
$PY $BIN/g_checks.py summarize $O/judge-full.json $O/mirror.json
say "done. Full results: $O (judge.json is the verdict file; mirror.json/cross.json cross-check). Report to the lead; no parameter change from these numbers."
