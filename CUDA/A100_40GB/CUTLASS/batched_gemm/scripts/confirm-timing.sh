#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
while [[ ! -f capture.exit ]]; do sleep 3; done
[[ $(cat capture.exit) == 0 ]]
export PATH="/usr/local/cuda-12.6/bin:$PATH"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_MPS_PIPE_DIRECTORY="$PWD/no-mps"
for i in 1 2 3; do
    util=$(nvidia-smi -i 0 --query-gpu=utilization.gpu,utilization.memory --format=csv,noheader,nounits)
    echo "$(date -Is) $util"
    [[ "$util" == '0, 0' ]]
    sleep 1
done
stdbuf -oL nvidia-smi pmon -i 0 -s u -o DT -d 1 >confirm-pmon.log 2>&1 &
pmon=$!
nvidia-smi -i 0 --query-gpu=timestamp,pstate,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu --format=csv,noheader,nounits -lms 200 >confirm-clocks.csv 2>&1 &
clocks=$!
trap 'kill "$pmon" "$clocks" 2>/dev/null || true' EXIT
sleep 1
python3 run_timing.py timing-confirm
sleep 1
