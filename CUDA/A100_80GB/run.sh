#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$root/../.." && pwd)
workspace=$(realpath -- "${BENCH_WORKSPACE:-$(dirname -- "$repo")}")
run_id=${1:?Pass a new run ID}
backend=${2:?Pass cutlass or flaggems}
operator=${3:?Pass a GEMM-family operator}
card=${DEVICE_INDEX:?Set DEVICE_INDEX to an assigned A100}
[[ "$run_id" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]
[[ "$card" =~ ^[0-9]+$ ]]
case "$backend:$operator" in
    cutlass:gemm|cutlass:batched_gemm) family=CUTLASS ;;
    flaggems:mm|flaggems:bmm) family=FlagGems ;;
    *) echo "Unsupported backend and operator: $backend/$operator" >&2; exit 2 ;;
esac
op_dir=${BENCH_CUDA_ROOT:-$root}/$family/$operator
run_dir=$op_dir/results/$run_id
out=$run_dir/$backend
cuda_home=${ZCX_CUDA_HOME:-/usr/local/cuda-12.6}
cutlass=${CUTLASS_BUILD:-$workspace/build/cutlass-sm80}
img=${FLAGGEMS_IMAGE:-pytorch/pytorch:2.9.0-cuda12.8-cudnn9-devel}
gpu=$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)
cc=$(nvidia-smi -i "$card" --query-gpu=compute_cap --format=csv,noheader)
model=$(nvidia-smi -i "$card" --query-gpu=name --format=csv,noheader)
memory=$(nvidia-smi -i "$card" --query-gpu=memory.total --format=csv,noheader,nounits)
[[ "$cc" == 8.0 && "$gpu" == GPU-* && "$model" == *A100* && "$memory" =~ ^[0-9]+$ ]]
case "${BENCH_CUDA_ROOT:-$root}" in
    */A100_40GB) (( memory >= 35000 && memory < 50000 )) ;;
    *) (( memory >= 70000 )) ;;
esac
mkdir -p "$op_dir/results"
mkdir -- "$run_dir"
mkdir -- "$out"
cp -- "$op_dir/cases.json" "$run_dir/cases.json"
printf '%s\n' "$card" > "$out/physical-card.txt"
{
    date -u -Is
    nvidia-smi -i "$card" --query-gpu=index,name,pci.bus_id,uuid,driver_version,memory.total,memory.used,compute_cap --format=csv
    "$cuda_home/bin/nvcc" --version
    if [[ "$backend" == cutlass ]]; then
        source_dir=${CUTLASS_SOURCE:-$workspace/sources/cutlass}
        pin=ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e
    else
        source_dir=$workspace/sources/FlagGems
        pin=2f40eaf6f323327cf53b94f30f3a6c343149dcfa
        docker image inspect "$img" --format '{{.Id}} {{json .RepoDigests}}'
    fi
    revision=$(git -C "$source_dir" rev-parse HEAD)
    printf '%s\n' "$revision"
    [[ "$revision" == "$pin" ]]
    git -C "$source_dir" diff --quiet HEAD --
} > "$out/environment.txt"
printf '%s\n' "$model" > "$out/device-name.txt"

for sample in 1 2 3; do
    util=$(nvidia-smi -i "$card" --query-gpu=utilization.gpu,utilization.memory --format=csv,noheader,nounits)
    printf '%s %s\n' "$(date -u -Is)" "$util" >> "$out/idle-before.log"
    [[ "$util" == '0, 0' ]] || { echo "Card $card is active" >&2; exit 3; }
    sleep 1
done

TZ=UTC stdbuf -oL nvidia-smi pmon -i "$card" -s um -o DT -d 1 > "$out/gpu-processes.log" 2>&1 &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
sleep 2
kill -0 "$monitor"

status=0
if [[ "$backend" == cutlass ]]; then
    profiler=$cutlass/tools/profiler/cutlass_profiler
    [[ -x "$profiler" ]]
    sha256sum "$profiler" > "$out/profiler.sha256"
    cp -- "$cutlass/tools/library/generated_kernels.txt" "$out/generated-kernels.txt"
    if [[ -f "$workspace/logs/cutlass-build.log" ]]; then
        cp -- "$workspace/logs/cutlass-build.log" "$out/build.log"
    fi
    CUDA_VISIBLE_DEVICES="$gpu" python3 "$root/measure_cutlass.py" "$profiler" "$run_dir/cases.json" "$out" \
        --batches "${BENCH_BATCHES:-5}" \
        > "$out/console.log" 2>&1 || status=$?
else
    name=zcx-gemm-$run_id-$operator
    mkdir -p "$workspace/build/triton-cache"
    docker run --name "$name" --rm --pull never --network none --gpus "device=$gpu" --user "$(id -u):$(id -g)" \
        --cap-drop ALL --security-opt no-new-privileges -e HOME=/tmp -e TRITON_CACHE_DIR=/triton-cache \
        -e PYTHONPATH=/work/tools/flaggems-python:/work/sources/FlagGems/src \
        -v "$workspace:/work:ro" -v "$root:/bench:ro" -v "$out:/out" -v "$workspace/build/triton-cache:/triton-cache" \
        --entrypoint python "$img" "/bench/measure_flaggems.py" \
        "/bench/$family/$operator/results/$run_id/cases.json" /out > "$out/console.log" 2>&1 &
    docker_pid=$!
    for attempt in {1..50}; do
        host_pid=$(docker inspect -f '{{.State.Pid}}' "$name" 2>/dev/null || true)
        if [[ "$host_pid" =~ ^[1-9][0-9]*$ ]]; then
            printf '%s\n' "$host_pid" > "$out/container-host-pid.txt"
            break
        fi
        kill -0 "$docker_pid" 2>/dev/null || break
        sleep 0.2
    done
    wait "$docker_pid" || status=$?
fi
sleep 2
printf '%s\n' "$status" > "$out/exit-status.txt"
date -u -Is > "$out/finished.txt"
exit "$status"
