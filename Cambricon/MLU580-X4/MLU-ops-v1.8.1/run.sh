#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$root/../../.." && pwd)
workspace=$(realpath -- "${BENCH_WORKSPACE:-$(dirname -- "$repo")}")
commit=9b0c8565f28ba8313cf0e6895133f3c69c305dd3
devices=${DEVICES:-0 1 2 3}
batches=${BATCHES:-5}
repeat=${REPEAT:-100}
warmup_repeat=${WARMUP_REPEAT:-50}
trace=${TRACE_KERNELS:-1}
require_idle=${REQUIRE_IDLE:-0}
case_dir=${CASE_DIR:-$root/cases}
operator=${OPERATOR:-}
run_id=${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}
env_file=${BENCH_ENV:-$workspace/env.sh}
[[ "$run_id" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]
[[ -z "$operator" || "$operator" =~ ^[A-Za-z0-9_]+$ ]]
for count in "$batches" "$repeat" "$warmup_repeat"; do
    [[ "$count" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid repetition count: $count" >&2; exit 2; }
done
read -r -a device_ids <<< "$devices"
declare -A seen_devices=()
for card in "${device_ids[@]}"; do
    case "$card" in
        0|1|2|3|4|5|6|7) ;;
        *) echo "Invalid physical card: $card" >&2; exit 2 ;;
    esac
    [[ -z ${seen_devices[$card]:-} ]] || { echo "Repeated device $card" >&2; exit 2; }
    seen_devices[$card]=1
done
(( ${#device_ids[@]} > 0 ))
if [[ -f "$env_file" ]]; then
    set +u
    source "$env_file"
    set -u
fi
source_tree=${MLUOPS_SOURCE:-${ZCX_MLU_OPS_SOURCE:-$workspace/mlu-ops-v1.8.1}}
build=${MLUOPS_BUILD:-$workspace/.checks/mlu-ops-v1.8.1-configure}
source_tree=$(realpath -- "$source_tree")
build=$(realpath -- "$build")
case_dir=$(realpath -m -- "$case_dir")
runner=$build/test/mluop_gtest
[[ $(git -C "$source_tree" rev-parse HEAD) == "$commit" ]] || { echo 'Unexpected MLU-OPS commit' >&2; exit 2; }
git -C "$source_tree" diff --quiet HEAD -- || { echo 'MLU-OPS tracked source has local changes' >&2; exit 2; }
[[ -x "$runner" ]] || { echo "Missing GTest executable: $runner" >&2; exit 2; }
export LD_LIBRARY_PATH="$build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LC_ALL=C
unset MLUOP_GTEST_COMPATIBLE_TEST MLUOP_GTEST_RANDOM_MLU_ADDRESS MLUOP_GTEST_UNALIGNED_ADDRESS_RANDOM
unset MLUOP_GTEST_UNALIGNED_ADDRESS_SET MLUOP_GTEST_ENABLE_CNPAPI MLUOP_GTEST_BUILD_ZERO_ELEMENT
unset MLUOP_GTEST_EXCLUSIVE MLUOP_GTEST_INTERNAL_PERF MLUOP_GTEST_MONITOR_MLU_HARDWARE

if [[ ! -d "$case_dir" ]]; then
    python3 "$root/generate_cases.py" "$case_dir"
fi
results=$root${operator:+/$operator}/results
run_dir=$results/$run_id
mkdir -p "$results"
mkdir -- "$run_dir"
filter='abs/*:sqrt/*:nms_rotated/*:ms_deform_attn_forward/*'
if [[ -n "$operator" ]]; then
    python3 "$root/stage_cases.py" "$case_dir" "${CASE_MANIFEST:-$root/$operator/cases.json}" "$run_dir/cases" "$operator"
    case_dir=$run_dir/cases
    filter="$operator/*"
    cp -- "$case_dir/manifest.json" "$run_dir/cases.json"
fi
cp -- "$case_dir/manifest.json" "$run_dir/manifest.json"
awk -v b="$batches" -v r="$repeat" -v w="$warmup_repeat" -v t="$trace" '
    BEGIN { printf "batches=%s\nrepeat=%s\nwarmup_repeat=%s\ntrace=%s\n", b, r, w, t }
' > "$run_dir/protocol.txt"
printf 'devices=%s\ncommit=%s\n' "${device_ids[*]}" "$commit" >> "$run_dir/protocol.txt"
printf 'require_idle=%s\n' "$require_idle" >> "$run_dir/protocol.txt"
if [[ -n ${BENCH_MLU_POOL:-} ]]; then
    printf 'parallel_card_pool=%s\n' "$BENCH_MLU_POOL" >> "$run_dir/protocol.txt"
fi
ldd "$runner" > "$run_dir/ldd.txt"
if grep -q 'not found' "$run_dir/ldd.txt"; then
    cat "$run_dir/ldd.txt" >&2
    exit 2
fi

snapshot_devices() {
    cnmon | awk 'NR <= 8 || /^\| [0-7][[:space:]]/ { print; if ($2 ~ /^[0-7]$/) { getline; print } }'
}

idle_snapshot() {
    cnmon | awk -v card="$1" '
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
}

wait_for_idle() {
    local card=$1 stage=$2 log=$3 attempt
    for (( attempt=1; attempt<=12; ++attempt )); do
        printf '%s physical_card=%s stage=%s attempt=%s\n' "$(date -Is)" "$card" "$stage" "$attempt" >> "$log"
        if idle_snapshot "$card" >> "$log"; then
            echo 'idle' >> "$log"
            return
        fi
        echo 'occupied_or_unavailable' >> "$log"
        sleep 2
    done
    echo "Physical card $card did not become idle for $stage" >&2
    return 1
}

monitor_devices() {
    while true; do
        date -Is
        cnmon | awk '
            /^\| [0-7][[:space:]]/ && !processes { print; getline; print; next }
            /Processes:/ { processes = 1; next }
            processes && $1 == "|" && $2 ~ /^[0-7]$/ && $4 ~ /^[0-9]+$/ { print "process", $2, $4 }
        ' || echo 'cnmon_unavailable'
        sleep 3
    done
}

{
    printf 'commit=%s\n' "$commit"
    uname -srm
    cat /etc/os-release
    cncc --version
    sha256sum "$runner" "$build/lib/libmluops.so.1" | sed 's#  .*/#  #'
    awk '/^(CMAKE_BUILD_TYPE|MLUOP_BUILD_GTEST|MLUOP_BUILD_SPECIFIC_OP|MLUOP_MLU_ARCH_LIST):/' "$build/CMakeCache.txt"
    cnnl=$(awk '$1 == "libcnnl.so.2" { print $3 }' "$run_dir/ldd.txt")
    [[ -z "$cnnl" ]] || printf 'CNNL_library=%s\n' "$(basename -- "$(readlink -f -- "$cnnl")")"
    if [[ -n ${ZCX_MLU_RUNTIME_ROOT:-} && -r "$ZCX_MLU_RUNTIME_ROOT/include/cnnl.h" ]]; then
        grep -E '^#define CNNL_(MAJOR|MINOR|PATCHLEVEL)[[:space:]]' "$ZCX_MLU_RUNTIME_ROOT/include/cnnl.h" || true
    fi
    snapshot_devices
} > "$run_dir/environment.txt"

# v1.8.1 opens ../../test/.../gtest_config relative to the process cwd.
# Preserve the upstream list and enable real input copies for both unary ops, too.
harness=$run_dir/.gtest
config_rel=test/mlu_op_gtest/pb_gtest/gtest_config
mkdir -p "$harness/build/test" "$harness/$config_rel"
cp -- "$source_tree/$config_rel/"{test_list,internal_test_list} "$harness/$config_rel/"
printf '\nabs\nsqrt\n' >> "$harness/$config_rel/test_list"
if [[ -n "$operator" ]] && ! grep -Fxq -- "$operator" "$harness/$config_rel/test_list"; then
    printf '%s\n' "$operator" >> "$harness/$config_rel/test_list"
fi
cd "$harness/build/test"
failed=0
if [[ "$require_idle" == 1 ]]; then
    monitor_devices > "$run_dir/card-monitor.log" 2>&1 &
    monitor_pid=$!
    trap 'kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true' EXIT
fi
run_gtest() {
    local output=$1 repetitions=$2 cases=$3
    shift 3
    if "$runner" --cases_dir="$cases" --gtest_filter="$filter" --perf_repeat="$repetitions" \
        --gtest_output="xml:$output.xml" "$@" > "$output.log" 2>&1; then
        printf '0\n' > "$output.exit"
    else
        local status=$?
        printf '%s\n' "$status" > "$output.exit"
        return "$status"
    fi
}

for card in "${device_ids[@]}"; do
    export MLU_VISIBLE_DEVICES=$card
    card_dir=$run_dir/card-${card}
    mkdir -- "$card_dir"
    if [[ "$require_idle" == 1 ]] && ! wait_for_idle "$card" warmup "$card_dir/idle-gate.log"; then
        failed=1
        break
    fi
    snapshot_devices > "$card_dir/devices-before.txt"
    if ! run_gtest "$card_dir/warmup" "$warmup_repeat" "$case_dir"; then
        echo "Warmup failed on physical card $card. Inspect $card_dir/warmup.log before repeating." >&2
        failed=1
        break
    fi
    for (( i = 1; i <= batches; ++i )); do
        printf -v label 'batch-%02d' "$i"
        if [[ "$require_idle" == 1 ]] && ! wait_for_idle "$card" "$label" "$card_dir/idle-gate.log"; then
            failed=1
            break 2
        fi
        echo "Physical card $card $label at $(date -u +%T) UTC operator=${operator:-combined}"
        run_gtest "$card_dir/$label" "$repeat" "$case_dir" || failed=1
    done
    if [[ "$trace" == 1 ]]; then
        run_gtest "$card_dir/trace" 1 "$case_dir" --enable_cnpapi || true
    fi
    snapshot_devices > "$card_dir/devices-after.txt"
done

python3 "$root/summarize.py" "$run_dir" || failed=1
echo "Results: $run_dir"
exit "$failed"
