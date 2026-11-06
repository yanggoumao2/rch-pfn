#!/usr/bin/env bash
# Import each rerecorded episode with deployable and recorder_oracle policies and
# run validate-data.  Usage: verify_rerecord.sh TAG EPISODE=MOTION_DIR ...
set -uo pipefail
cd /home/yxy/data/projects/rch-pfn
SITE=/home/yxy/data/projects/xvla-20261020/.venv/lib/python3.12/site-packages
BORROW=/tmp/pfn-h5py-borrow
mkdir -p "${BORROW}"
for item in "${SITE}"/h5py "${SITE}"/h5py.libs; do [[ -e "${item}" ]] && ln -sfn "${item}" "${BORROW}/$(basename "${item}")"; done
export PYTHONPATH="${BORROW}"
TAG="$1"; shift
SUMMARY="logs/verify-${TAG}.summary"
: > "${SUMMARY}"
for spec in "$@"; do
    episode="${spec%%=*}"; motion_dir="${spec#*=}"
    motion="/home/yxy/data/projects/labutopia-20261021/artifacts/${motion_dir}/episode/motion.json"
    h5="data/${TAG}-${episode}/dataset/episode_0000.h5"
    for policy in deployable recorder_oracle; do
        cfg=configs/labutopia_${policy/recorder_/}.yaml
        out="data/verify-${TAG}-${episode}-${policy%%_*}"
        [[ "${policy}" == recorder_oracle ]] && out="data/verify-${TAG}-${episode}-oracle"
        log="logs/verify-${TAG}-${episode}-${policy}.log"
        if .venv/bin/rch-pfn import-labutopia --motion "${motion}" --calibrated-rgb "${h5}" \
                --config "${cfg}" --policy "${policy}" --output "${out}" \
                --system-id sg-0001 --episode-id "sg-0001-${episode}" --split train > "${log}" 2>&1 \
           && .venv/bin/rch-pfn validate-data --data "${out}" >> "${log}" 2>&1; then
            echo "${episode} ${policy} PASS" >> "${SUMMARY}"
        else
            echo "${episode} ${policy} FAIL (see ${log})" >> "${SUMMARY}"
        fi
    done
done
cat "${SUMMARY}"
