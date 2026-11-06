#!/usr/bin/env bash
# Run pose-replay recordings sequentially on one GPU.
# Usage: rerecord_queue.sh GPU TAG EPISODE_ID=MOTION_DIR:CAPTURE_MODE ...
# MOTION_DIR is relative to LABUTOPIA_PROJECT/artifacts and must contain
# episode/motion.json and episode/outcome.json.  Each episode gets its own
# output directory and log; an existing output directory is never reused.
#
# Kit crashes or hangs when two portable instances initialise at the same
# moment, so startup is serialised with a shared lock that is released once
# the recorder prints its render settings (or exits, or 15 minutes pass).
# Isaac Sim exits 0 even when the capture raises, so success is judged by
# capture_report.json, not by the exit code.
set -uo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LABUTOPIA_PROJECT="${LABUTOPIA_PROJECT:-/home/yxy/data/projects/labutopia-20261021}"
LOCK="${PROJECT_ROOT}/logs/.kit-startup.lock"
GPU="$1"; TAG="$2"; shift 2
STATUS="${PROJECT_ROOT}/logs/${TAG}-gpu${GPU}.status"
: >> "${STATUS}"
for spec in "$@"; do
    episode="${spec%%=*}"; rest="${spec#*=}"
    motion_dir="${rest%%:*}"; mode="${rest#*:}"
    out="${PROJECT_ROOT}/data/${TAG}-${episode}"
    log="${PROJECT_ROOT}/logs/${TAG}-${episode}.log"
    exec 9>"${LOCK}"
    flock 9
    echo "$(date -Is) start ${episode} gpu=${GPU} mode=${mode} motion=${motion_dir}" >> "${STATUS}"
    GPU="${GPU}" SAMPLE_EVERY="${SAMPLE_EVERY:-6}" SPP="${SPP:-32}" \
    MOTION="${LABUTOPIA_PROJECT}/artifacts/${motion_dir}/episode/motion.json" \
    OUTCOME="${LABUTOPIA_PROJECT}/artifacts/${motion_dir}/episode/outcome.json" \
    OUTPUT="${out}" \
        "${PROJECT_ROOT}/scripts/run_labutopia_pose_replay.sh" --capture-mode "${mode}" 9>&- > "${log}" 2>&1 &
    pid=$!
    for _ in $(seq 1 180); do
        grep -q "pfn-render-settings" "${log}" 2>/dev/null && break
        kill -0 "${pid}" 2>/dev/null || break
        sleep 5
    done
    flock -u 9
    exec 9>&-
    wait "${pid}"
    code=$?
    if [[ -f "${out}/capture_report.json" ]]; then
        gate=$(grep -o '"pass": [a-z]*' "${out}/capture_report.json" | head -1)
        echo "$(date -Is) end ${episode} exit=${code} result=captured content_gate=${gate#*: }" >> "${STATUS}"
    else
        echo "$(date -Is) end ${episode} exit=${code} result=FAILED" >> "${STATUS}"
    fi
done
echo "$(date -Is) queue done" >> "${STATUS}"
