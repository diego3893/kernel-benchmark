#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$root/../../.." && pwd)
workspace=$(realpath -- "${BENCH_WORKSPACE:-$(dirname -- "$repo")}")
run_dir=$(realpath -- "${1:?Pass the completed run directory}")
card=${TRACE_CARD:-0}
case "$card" in
    0|1|2|3|4|5|6|7) ;;
    *) echo 'TRACE_CARD must be one of 0–7' >&2; exit 2 ;;
esac
env_file=${BENCH_ENV:-$workspace/env.sh}
if [[ -f "$env_file" ]]; then
    set +u
    source "$env_file"
    set -u
fi
build=$(realpath -- "${MLUOPS_BUILD:-$workspace/.checks/mlu-ops-v1.8.1-configure}")
if [[ -d "$run_dir/cases" ]]; then
    case_dir=$run_dir/cases
else
    case_dir=$(realpath -- "${CASE_DIR:-$root/cases}")
fi
export MLU_VISIBLE_DEVICES=$card
export LD_LIBRARY_PATH="$build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
operator=${OPERATOR:-}
[[ -z "$operator" || "$operator" =~ ^[A-Za-z0-9_]+$ ]]
export MLUOP_CPP_VMODULE="abs=5,sqrt=5,nms_rotated=5,ms_deform_attn_forward=5"
filter='abs/*:sqrt/*:nms_rotated/*:ms_deform_attn_forward/*'
if [[ -n "$operator" ]]; then
    MLUOP_CPP_VMODULE="$operator=5"
    filter="$operator/*"
fi
cd "$run_dir/.gtest/build/test"
dest=$run_dir/card-$card
test ! -e "$dest/dispatch.log"
if [[ ${REQUIRE_IDLE:-0} == 1 ]]; then
    {
        date -Is
        cnmon | awk -v card="$card" '
            $1 == "|" && $2 == card && /MLU580-X4/ {
                util = $0
                print
                if (getline > 0) {
                    print
                    split($0, field, /[|]/)
                    idle = util ~ /[|][[:space:]]+0%[[:space:]]/ && field[3] ~ /^[[:space:]]*0[[:space:]]+MiB\//
                }
            }
            END { exit !idle }
        '
    } >> "$dest/dispatch-idle-gate.log" || { echo "Physical card $card is occupied" >&2; exit 3; }
fi
"$build/test/mluop_gtest" --cases_dir="$case_dir" --gtest_filter="$filter" \
    --perf_repeat=1 --gtest_output="xml:$dest/dispatch.xml" > "$dest/dispatch.log" 2>&1

python3 - "$dest" "$card" <<'PY'
import csv
import re
import sys
from pathlib import Path

dest, card = Path(sys.argv[1]), sys.argv[2]
kernel = re.compile(r"\b[Kk]ernel\s+(Kernel3StagePipeline\w+|MLUKernel[NM]\w+)(.*?)\s+\[\s*\S+.*pid:")
matched, pending = [], []
for line in (dest / "dispatch.log").read_text(errors="replace").splitlines():
    if line.startswith("[ RUN      ]"):
        pending = []
    match = kernel.search(line)
    if match:
        pending.append((match[1], match[2].strip()))
    if line.startswith("[^      OK ]"):
        case = Path(line.split()[-1]).stem
        for name, launch in dict.fromkeys(pending):
            matched.append((case, card, name, launch))

with (dest / "dispatch.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(("case_id", "physical_card", "kernel", "dispatch_detail"))
    writer.writerows(matched)
print(f"Dispatch logs identified kernels for {len({row[0] for row in matched})} cases on physical card {card}.")
PY
