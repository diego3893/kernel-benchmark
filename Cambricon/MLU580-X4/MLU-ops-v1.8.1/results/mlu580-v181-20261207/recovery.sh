#!/usr/bin/env bash
set -eo pipefail
run=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bench=$(cd -- "$run/../.." && pwd)
workspace=$(dirname -- "$bench")
source "${BENCH_ENV:-$workspace/env.sh}"
build=$(realpath -- "${MLUOPS_BUILD:-$workspace/.checks/mlu-ops-v1.8.1-configure}")
export MLU_VISIBLE_DEVICES=3 LC_ALL=C
export LD_LIBRARY_PATH="$build/lib:$LD_LIBRARY_PATH"
card=$run/card-3
for id in 01 02 03; do [[ $(cat "$card/batch-$id.exit") == 0 ]]; done
for id in 04 05; do [[ ! -e "$card/batch-$id.exit" ]]; done
cd "$run/.gtest/build/test"
mkdir -- "$card/interrupted"
mv -- "$card/batch-04.log" "$card/interrupted/"
cnmon | awk 'NR <= 8 || /^\| [0-3][[:space:]]/ { print; if ($2 ~ /^[0-3]$/) { getline; print } }' > "$card/devices-before-resume.txt"
measure() {
    local name=$1 repeat=$2 status=0
    printf '%s %s\n' "$(date -Is)" "$name"
    "$build/test/mluop_gtest" --cases_dir="$bench/cases" --gtest_filter='abs/*:sqrt/*:nms_rotated/*:ms_deform_attn_forward/*' --perf_repeat="$repeat" --gtest_output="xml:$card/$name.xml" > "$card/$name.log" 2>&1 || status=$?
    printf '%s\n' "$status" > "$card/$name.exit"
    return "$status"
}
measure resume-warmup 50
measure batch-04 100
measure batch-05 100
cnmon | awk 'NR <= 8 || /^\| [0-3][[:space:]]/ { print; if ($2 ~ /^[0-3]$/) { getline; print } }' > "$card/devices-after.txt"
python3 "$bench/summarize.py" "$run"
