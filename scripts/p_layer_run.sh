#!/usr/bin/env bash
# Run a LabUtopia physics (P) layer directory to completion on the workstation.
#
#   p_layer_run.sh LAYER_DIR            (LAYER_DIR under the LabUtopia project's artifacts/)
#
# LAYER_DIR holds source/ (the runner, insertion_perturbation_pilot.py unless runner.txt names
# another, and its modules), cases/, runlist.txt ("<case> <prepared stage>" per line, run in
# that order) and parallel.txt. A case with cases/<case>.repair.json runs with --repair (fork
# repair, scripts/fork_repair).
# A run lands in runs/<case>/{episode.log,episode/}. Each pass runs every listed case that
# has no run directory, parallel.txt at a time (change a running pass with
# kill -USR1/-USR2 <xargs pid> for one slot more/less). A run that ends without outcome.json
# (crash, the 3600 s timeout, or a start stall with LAYER/startup_stall_s.txt) moves to
# failed/<case>-tryN and runs again, at most twice.
# With MANIFEST=<system-group manifest dir>, physics-sanity failures then get one resample
# each (p_layer.py resample) and those run the same way. Kit startup is serialised across all
# P/R jobs with a shared lock. Re-runnable: finished cases are skipped. To pause, touch
# LAYER_DIR/PAUSED: running cases finish, no new case starts. Progress: p_layer.py status.
set -uo pipefail
PROJECT=/home/yxy/data/projects/labutopia-20261021
LOCK=/home/yxy/data/projects/rch-pfn/logs/.kit-startup.lock
PY=${PY:-/home/yxy/data/projects/rch-pfn/.venv/bin/python}
RUNNER_ARGS="--contact-offset-m 0.0009 --rest-offset-m 0.00015"
RETRIES=2  # keep equal to p_layer.py RETRIES
SELF=$(readlink -f "$0")
HERE=$(dirname "$SELF")

log() { echo "$(date -Is) $*" >> "$LAYER/status.log"; }

run_case() {  # run_case CASE PREPARED
    local id=$1 prepared=$2 rel=${LAYER#"$PROJECT"/} run="$LAYER/runs/$1" start pid code extra=""
    [[ -f "$LAYER/PAUSED" || -e "$run" ]] && return 0
    mkdir -p "$run"
    local runner; runner=$(cat "$LAYER/runner.txt" 2>/dev/null || echo insertion_perturbation_pilot.py)
    [[ -f "$LAYER/cases/$id.repair.json" ]] && extra="--repair /work/$rel/cases/$id.repair.json"
    # Optional LAYER/sim_env.txt: environment assignments for the runner, e.g. single-threaded
    # numpy/scipy BLAS (OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1); PhysX threads are unaffected.
    local env_prefix=""; [[ -f "$LAYER/sim_env.txt" ]] && env_prefix="$(tr '\n' ' ' < "$LAYER/sim_env.txt")"
    local cmd="$env_prefix/work/runtime/venv/bin/python /work/$rel/source/$runner --prepared $prepared --output /work/$rel/runs/$id/episode --case /work/$rel/cases/$id.json $RUNNER_ARGS $extra"
    exec 9>"$LOCK"; flock 9
    start=$(date +%s)
    log "start $id"
    nice -n 10 timeout 3600 bash "$PROJECT/scripts/runtime_enter.sh" -c "$cmd" 9>&- > "$run/episode.log" 2>&1 &
    pid=$!
    # Release the startup lock once Kit is up: "app ready" in the log, or the runner has left its
    # "starting" phase (the log line is occasionally lost, which held the lock for a whole run).
    for _ in $(seq 1 60); do
        grep -q "app ready" "$run/episode.log" 2>/dev/null && break
        past_starting "$run" && break
        kill -0 "$pid" 2>/dev/null || break
        sleep 5
    done
    # Hold the startup lock a while after "app ready" (stage setup is CPU heavy); a layer may
    # shorten it with LAYER/startup_hold_s.txt.
    sleep "$(cat "$LAYER/startup_hold_s.txt" 2>/dev/null || echo 90)"; flock -u 9; exec 9>&-
    # Optional LAYER/startup_stall_s.txt: stop a run still in the runner's "starting" phase that
    # long after its start (Kit sometimes hangs right after "app ready"; healthy v4 runs leave
    # "starting" within 90 s). It then ends without outcome and is retried like a timeout.
    local stall; stall=$(cat "$LAYER/startup_stall_s.txt" 2>/dev/null || true)
    if [[ -n "$stall" ]]; then
        while kill -0 "$pid" 2>/dev/null; do
            if (( $(date +%s) - start > stall )) && grep -q '"phase": "starting"' "$run/episode/physics-status.json" 2>/dev/null; then
                log "stall $id still starting after ${stall}s, stopping it"
                kill -TERM "$pid" 2>/dev/null
                break
            fi
            past_starting "$run" && break
            sleep 10
        done
    fi
    wait "$pid"; code=$?
    log "end $id exit=$code elapsed=$(( $(date +%s) - start ))s outcome=$([[ -f $run/episode/outcome.json ]] && echo yes || echo no)"
}

past_starting() {  # past_starting RUN_DIR: the runner reported a phase other than "starting"
    local st="$1/episode/physics-status.json"
    grep -q '"phase": "' "$st" 2>/dev/null && ! grep -q '"phase": "starting"' "$st" 2>/dev/null
}

one_pass() {
    local n; n=$(cat "$LAYER/parallel.txt" 2>/dev/null || echo 4)
    log "pass start pid=$$ parallel=$n"
    xargs -P "$n" -L 1 bash "$SELF" --case "$LAYER" < "$LAYER/runlist.txt"
}

requeue() {  # move runs without outcome to failed/ while retries remain; print how many moved
    local id moved=0 tries
    while read -r id _; do
        [[ -d "$LAYER/runs/$id" && ! -f "$LAYER/runs/$id/episode/outcome.json" ]] || continue
        tries=$(find "$LAYER/failed" -maxdepth 1 -name "$id-try*" 2>/dev/null | wc -l)
        (( tries < RETRIES )) || continue
        mkdir -p "$LAYER/failed"
        mv "$LAYER/runs/$id" "$LAYER/failed/$id-try$(( tries + 1 ))"
        log "requeue $id as try$(( tries + 1 ))"
        moved=$(( moved + 1 ))
    done < "$LAYER/runlist.txt"
    echo "$moved"
}

run_until_settled() {
    one_pass
    while [[ ! -f "$LAYER/PAUSED" ]] && (( $(requeue) > 0 )); do one_pass; done
}

if [[ "${1:-}" == "--case" ]]; then
    LAYER=$2; run_case "$3" "$4"; exit 0
fi
LAYER=$(readlink -f "${1:?usage: p_layer_run.sh LAYER_DIR}")
[[ "$LAYER" == "$PROJECT"/* ]] || { echo "layer must be under $PROJECT" >&2; exit 2; }
exec 8>"$LAYER/.driver.lock"
flock -n 8 || { echo "a driver is already running for $LAYER" >&2; exit 1; }
log "driver start pid=$$"
run_until_settled
if [[ -n "${MANIFEST:-}" && ! -f "$LAYER/PAUSED" ]]; then
    log "resample $("$PY" "$HERE/p_layer.py" resample "$LAYER" --manifest "$MANIFEST")"
    run_until_settled
fi
[[ -f "$LAYER/PAUSED" ]] && log "driver paused" || log "driver done"
