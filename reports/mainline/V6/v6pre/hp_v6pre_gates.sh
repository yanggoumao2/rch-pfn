#!/usr/bin/env bash
# V6 pre-check gates G1-G3 on the HP (design3 2026-12-13; lead: judge --full-out wiring for diagnose3 final judge; NOT RUN by design3; the lead runs it). CPU ONLY:
# no Isaac, no GPU, reads only the OPEN twin layer p-layer-sweep-main-open-20261213 and its manifest.
# Rules: design/V6-里程碑1-判据-第2版-追加2.md section E. Any gate fails -> no GATES_PASS -> hp_v6pre.sh refuses.
# Writes only under /home/yxy/data/projects/rch-pfn-team/design3/v6pre/gates/ (refuses to overwrite).
# Before: the lead copies design/v6pre/* and diagnose2's committed v6_force_extract.py + v6m1_judge.py into
#   $T/bin/ and writes $T/bin/expected.sha256 (sha256sum of every file in bin/; checked here).
#   setsid nohup bash $T/bin/hp_v6pre_gates.sh >> $T/gates.log 2>&1 < /dev/null &
set -euo pipefail
P=/home/yxy/data/projects/rch-pfn; A=/home/yxy/data/projects/labutopia-20261021/artifacts
T=/home/yxy/data/projects/rch-pfn-team/design3/v6pre; BIN=$T/bin; G=$T/gates; PY=$P/.venv/bin/python
TW=$A/p-layer-sweep-main-open-20261213; TWM=$P/data/gap-sweep-v5-main-open-20261213
LEVELS=${V6PRE_LEVELS:-0.2,0.3,0.45,0.55}   # fallback: V6PRE_LEVELS=0.2,0.3,0.55
say() { echo "$(date -Is) $*"; }
die() { say "STOP: $*"; exit 3; }
trap 'say "STOP: step failed (line $LINENO, exit $?)"' ERR

say "gates 0. guards (CPU only)"
[[ -e $G ]] && die "$G exists (gates are run once; no re-run with changed settings)"
[[ -f $BIN/expected.sha256 ]] || die "missing $BIN/expected.sha256 (lead records the committed files)"
(cd $BIN && sha256sum -c --quiet expected.sha256) || die "bin/ files differ from expected.sha256"
for f in v6_force_extract.py v6m1_judge.py g_checks.py extract-v6pre.json judge-v6pre-twin.json; do
  [[ -f $BIN/$f ]] || die "missing $BIN/$f"; done
[[ -f $TWM/episodes.json && -d $TW/runs ]] || die "twin layer or manifest missing"
case "$TW$TWM" in *sealed*) die "sealed path";; esac
mkdir -p $G
export CUDA_VISIBLE_DEVICES=""   # CPU only
say "bin sha: $(sha256sum $BIN/v6_force_extract.py $BIN/v6m1_judge.py $BIN/g_checks.py | cut -c1-16 | tr '\n' ' ')"

say "gates 1. extract twins (main-open xs1-3, levels $LEVELS; 96 Hz, sigma 0.1 N, oracle+tube gravity/inertia)"
$PY $BIN/v6_force_extract.py $TW $TWM $G/twin-extract.json --config $BIN/extract-v6pre.json \
    --levels $LEVELS --only 'xs[123]$' > $G/extract.log 2>&1 || { tail -5 $G/extract.log; die "extract failed"; }
say "extract: $(tail -1 $G/extract.log)"

say "gates 2. judge twins (v6m1_judge.py, precheck algorithm; output to file only)"
$PY $BIN/v6m1_judge.py $G/twin-extract.json --config $BIN/judge-v6pre-twin.json --out $G/twin-judge.json --full-out $G/twin-judge-full.json \
    > $G/twin-judge.stdout 2>&1 || die "judge failed"
$PY $BIN/g_checks.py mirror $G/twin-extract.json --config $BIN/judge-v6pre-twin.json --out $G/twin-mirror.json

RC=0
say "G1 null control on twins"; $PY $BIN/g_checks.py g1 $G/twin-judge-full.json --out $G/G1.json || RC=4
say "G2 judge vs g_checks"; $PY $BIN/g_checks.py cross $G/twin-judge-full.json $G/twin-mirror.json --out $G/G2.json || RC=4
say "G3 geometry (small, static in-hand error)"; $PY $BIN/g_checks.py g3 $TWM $TW --levels $LEVELS --out $G/G3.json || RC=4
(cd $G && sha256sum *.json > outputs.sha256)
if [[ $RC -eq 0 ]]; then
  { echo "GATES PASS $(date -Is)"; cat $BIN/expected.sha256; } > $G/GATES_PASS
  say "ALL GATES PASS -> lead may write HOLD_CUDA0 (containing 'v6pre') and start hp_v6pre.sh"
else
  say "GATE FAILED -> do not occupy cuda:0; report to the lead (files in $G)"; exit 4
fi
