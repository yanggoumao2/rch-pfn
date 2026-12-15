#!/usr/bin/env bash
# Stage below logs/mainline/c2mass-20261215 in the HP checkout. Keep C4 untouched.
set -euo pipefail
P=/home/yxy/data/projects/rch-pfn
A=/home/yxy/data/projects/labutopia-20261021/artifacts
X=$A/p-layer-v5main-20261213
L=$A/p-layer-v5-c2mass-20261215
T=$P/logs/mainline/c2mass-20261215
D=$P/scripts/p_layer_run.sh
PY=$P/.venv/bin/python
cd "$T"
exec 7>pilot.lock
flock -n 7 || exit 3
date -Is
check() {
  sha256sum -c --quiet SHA256SUMS
  echo "d4994b81e7aecfd00bbb2615c82d7e87d9f98f8529818ba365700706acf30b09  $D" | sha256sum -c -
  echo "89c4498e3811028d8760b4a5a23a305cccedc01dbcda8e6c892c3a01f0654f28  $X/source.sha256" | sha256sum -c -
  echo "3ce6676766821a44be9d0e9cd98b4c8b1f3a585c46254888ed577d16641ef083  $A/geometry-families-v5-20261213/v5-A/prepared.usda" | sha256sum -c -
  [[ $(cat "$X/runner.txt") == insertion_probe_v5.py ]]
  (cd "$X/source" && sha256sum -c --quiet ../source.sha256)
}
check
case "${1:-}" in
  build)
    mkdir "$L"
    mkdir "$L/source"
    cp -p "$X/source/"*.py "$L/source/"
    cp -p "$X"/{source.sha256,runner.txt,sim_env.txt,startup_hold_s.txt,startup_stall_s.txt} "$L/"
    echo 6 > "$L/parallel.txt"
    "$PY" scripts/c2pilot/pilot.py build "$L"
    "$PY" - "$L" "$P/data" <<'PY'
import json, sys
from pathlib import Path
layer, data = map(Path, sys.argv[1:])
rows = json.loads((layer / 'pilot.json').read_text())
seeds = {r['case']['initial_pose_seed'] for r in rows}
assert len(seeds) == 24 and len(rows) == 48
for f in sorted(data.glob('system-groups-v[45]*/episodes.json')):
    previous = {r.get('initial_pose_seed') for r in json.loads(f.read_text())['episodes']}
    if seeds & previous:
        raise ValueError(f'pose seed reused from {f}')
print('24 fresh pose seeds, 48 cases')
PY
    (cd "$L" && sha256sum pilot.json cases/*.json *.txt) > inputs.sha256
    sha256sum SHA256SUMS inputs.sha256 > seal.sha256
    echo "C2 mass pilot only. No new training or test scoring. See $T/protocol.md" > "$L/notes.txt"
    ;;
  run)
    [[ ! -e "$L/runs" && ! -e "$L/status.log" && ! -e "$L/PAUSED" ]]
    trap 'rc=$?; echo "$(date -Is) pilot exit=$rc" | tee exit.log' EXIT
    [[ $(wc -l < "$L/runlist.txt") -eq 48 && -s inputs.sha256 ]]
    sha256sum -c seal.sha256
    (cd "$L" && sha256sum -c --quiet "$T/inputs.sha256")
    (cd "$L/source" && sha256sum -c --quiet "$X/source.sha256")
    [[ $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) -gt 22000 ]]
    gpu_jobs=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$gpu_jobs" ]]
    echo "$(date -Is) C2 mass launch cuda:0, six slots, no resampling"
    rc=0
    CUDA_VISIBLE_DEVICES=0 MANIFEST='' timeout -k 90s 7h bash "$D" "$L" || rc=$?
    echo "$(date -Is) driver exit=$rc"
    if ((rc == 124 || rc == 137)); then
      pat='/work/artifacts/p-layer-v5-c2mass-20261215/source/'
      pkill -TERM -f "$pat" || true
      sleep 60
      pkill -KILL -f "$pat" || true
    fi
    ((rc == 0)) || exit "$rc"
    grep -q 'driver done' "$L/status.log"
    sha256sum -c seal.sha256
    check
    (cd "$L/source" && sha256sum -c --quiet "$X/source.sha256")
    (cd "$L" && sha256sum -c --quiet "$T/inputs.sha256")
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 30m "$PY" -u scripts/c2pilot/pilot.py analyze "$L"
    sha256sum "$L"/{measurements,pilot-result}.json > outputs.sha256
    ;;
  *) echo 'Usage: launch.sh build|run' >&2; exit 2 ;;
esac
