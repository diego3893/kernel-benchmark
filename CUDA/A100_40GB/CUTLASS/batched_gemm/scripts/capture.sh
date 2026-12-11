#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
gpu=0
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
name=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)
test "$name" = NVIDIA\ A100-PCIE-40GB
export CUDA_VISIBLE_DEVICES="$uuid"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_MPS_PIPE_DIRECTORY="$PWD/no-mps"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" profile
export PATH="/usr/local/cuda-12.6/bin:$PATH"
ncu=/usr/local/cuda-12.8/bin/ncu
profiler="$PWD/build/tools/profiler/cutlass_profiler"
"$ncu" --version >ncu-version.txt
wait_idle() {
    local card=$1 seen=0 util
    for ((sample=0; sample<90; sample++)); do
        util=$(nvidia-smi -i "$card" --query-gpu=utilization.gpu,utilization.memory --format=csv,noheader,nounits)
        printf '%s %s\n' "$(date -Is)" "$util"
        if [[ "$util" == '0, 0' ]]; then
            seen=$((seen + 1))
            if ((seen>=3)); then return 0; fi
        else
            seen=0
        fi
        sleep 1
    done
    return 1
}
wait_idle "$gpu" >idle-before.log
date -Is >start.txt
stdbuf -oL nvidia-smi pmon -i "$gpu" -s u -o DT -d 1 >gpu-processes.log 2>&1 &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
sleep 1
if [[ $1 == all ]]; then python3 run_timing.py; fi
kernel=cutlass_tensorop_s16816gemm_f16_128x128_32x3_tn_align8
metrics=sm__cycles_active.avg,sm__cycles_elapsed.avg,sm__inst_executed_pipe_tensor.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,gpu__time_duration.sum,lts__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed
for rep in 1 2 3; do
    for q in 2 32; do
        wait_idle "$gpu" >"profile/b$q-r$rep.idle.log"
        dest="$PWD/profile/b$q-r$rep"
        date -Is >"$dest.start.txt"
        printf 'CAPTURE b%s replicate %s\n' "$q" "$rep"
        timeout --foreground 75 "$ncu" --clock-control none --cache-control none \
            --replay-mode application --app-replay-mode balanced \
            --kernel-name-base demangled --kernel-name 'regex:cutlass::Kernel2' \
            --launch-skip 50 --launch-count 1 --section LaunchStats --metrics "$metrics" \
            --export "$dest" -- "$profiler" \
            --operation=Gemm --providers=cutlass --device=0 "--kernels=$kernel" \
            --m=64 --n=128 --k=128 "--batch-count=$q" --alpha=1 --beta=0 \
            --A=f16:row --B=f16:column --C=f32:column --accumulator-type=f32 \
            --verification-enabled=false --dist=uniform,min:-1,max:1 --seed=23 \
            --workspace-count=1 --warmup-iterations=50 --profiling-iterations=1 \
            --use-cuda-graphs=false >"$dest.log" 2>&1
        test -s "$dest.ncu-rep"
        "$ncu" --import "$dest.ncu-rep" --page raw --csv --print-units base >"$dest.raw.csv"
        "$ncu" --import "$dest.ncu-rep" --page details --csv --print-units base >"$dest.details.csv"
        date -Is >"$dest.end.txt"
    done
done
date -Is >end.txt
