#!/usr/bin/env bash
set -eo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace="${BENCH_WORKSPACE:-$(dirname -- "$root")}"
run_id="${1:?run.sh RUN_ID mm|bmm PHYSICAL_CARD [measure.py options]}"
operation="${2:?specify mm or bmm}"
card="${3:?specify the physical card}"
shift 3
[[ "$run_id" =~ ^[a-zA-Z0-9_-]+$ && "$operation" =~ ^(mm|bmm)$ && "$card" =~ ^[0-7]$ ]]

source "${BENCH_ENV:-$workspace/env-flaggems.sh}"
export MLU_VISIBLE_DEVICES="$card" PYTHONUNBUFFERED=1
source_dir="${BENCH_FLAGGEMS:-$workspace/FlagGems}"
export PYTHONPATH="$source_dir/src${PYTHONPATH:+:$PYTHONPATH}"
out="$root/$operation/results/$run_id"
mkdir -p "$root/$operation/results"
mkdir "$out"
cp "$root/$operation/cases.json" "$out/cases.json"

snapshot() {
    cnmon | awk -v card="$card" '
        $2 == "Processes:" { processes=1; report=1 }
        !processes && $2 == card && /MLU580-X4/ {
            print "card", $2, $9, $7
            print $0
            if (getline) print $0
            found=1
        }
        processes && $2 == card && $4 ~ /^[0-9]+$/ { print "process", $4, $0 }
        END { if (!found || !report) exit 1 }
    '
}

for ((sample=0; sample<3; ++sample)); do
    status="$(snapshot)"
    printf '%s\n%s\n' "$(date -Ins)" "$status" >> "$out/preflight.log"
    if ! grep -Eq '^card [0-7] 0% ' <<< "$status" ||
        ! grep -Eq '\|[[:space:]]*0 MiB/' <<< "$status" ||
        grep -q '^process ' <<< "$status"; then
        printf 'Physical card %s is not idle\n' "$card" >&2
        exit 3
    fi
    sleep 1
done

{
    printf 'physical_card=%s\n' "$card"
    revision=$(git -C "$source_dir" rev-parse HEAD)
    printf 'flag_gems_commit=%s\n' "$revision"
    [[ -z "${BENCH_FLAGGEMS_COMMIT:-}" || "$revision" == "$BENCH_FLAGGEMS_COMMIT" ]]
    printf 'neuware_home=%s\n' "$NEUWARE_HOME"
    { cnmon || true; } | sed -n '1,3p'
    cncc --version || true
    python -m pip show torch torch-mlu triton || true
    file="src/flag_gems/runtime/backend/_cambricon/ops/$operation.py"
    upstream_blob="$(git -C "$source_dir" rev-parse "HEAD:$file")"
    observed_blob="$(git -C "$source_dir" hash-object "$file")"
    printf 'source_blob=%s\n' "$observed_blob"
    [[ "$observed_blob" == "$upstream_blob" ]]
} > "$out/environment.log" 2>&1
{
    while :; do
        printf 'sample %s\n' "$(date +%s.%N)"
        if status="$(snapshot)"; then
            printf '%s\n' "$status"
            if [[ -s "$out/benchmark-pid.txt" ]]; then
                read -r active_pid < "$out/benchmark-pid.txt"
                if awk -v own="$active_pid" '$1=="process" && $2 != own { occupied=1 }
                    END { exit !occupied }' <<< "$status"; then
                    printf 'foreign_process_detected\n'
                    kill -TERM "$active_pid" 2>/dev/null || true
                    break
                fi
            fi
        else
            printf 'cnmon_error\n'
        fi
        sleep 1
    done
} >> "$out/device.log" 2>&1 &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT

python "$root/measure.py" "$out/cases.json" "$out" "$@" > "$out/measure.log" 2>&1 &
benchmark_pid=$!
printf '%s\n' "$benchmark_pid" > "$out/benchmark-pid.txt"
result=0
wait "$benchmark_pid" || result=$?
printf '%s\n' "$result" > "$out/exit-status.txt"
exit "$result"
