#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$root/../.." && pwd)
workspace=$(realpath -- "${BENCH_WORKSPACE:-$(dirname -- "$repo")}")
source_dir=${CUTLASS_SOURCE:-$workspace/sources/cutlass}
build_dir=${CUTLASS_BUILD:-$workspace/build/cutlass-sm80}
cuda_home=${ZCX_CUDA_HOME:-/usr/local/cuda-12.6}
pin=ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e
[[ $(git -C "$source_dir" rev-parse HEAD) == "$pin" ]]
git -C "$source_dir" diff --quiet HEAD --
manifests=("${BENCH_CUDA_ROOT:-$root}"/CUTLASS/*/cases.json)
filters=$(python3 -c 'import json,sys; print(",".join(dict.fromkeys(c["kernel_filter"] for case_file in sys.argv[1:] for c in json.load(open(case_file)) if c["kernel_filter"])))' "${manifests[@]}")
export CUDA_VISIBLE_DEVICES=
cmake -S "$source_dir" -B "$build_dir" -G Ninja \
    -DCMAKE_CUDA_COMPILER="$cuda_home/bin/nvcc" -DCUDAToolkit_ROOT="$cuda_home" -DCMAKE_BUILD_TYPE=Release \
    -DCUTLASS_NVCC_ARCHS=80 -DCUTLASS_ENABLE_TESTS=OFF -DCUTLASS_ENABLE_EXAMPLES=OFF -DCUTLASS_ENABLE_CUBLAS=ON \
    -DCUTLASS_LIBRARY_OPERATIONS=gemm -DCUTLASS_LIBRARY_KERNELS="$filters"
cmake --build "$build_dir" --target cutlass_profiler --parallel "${BUILD_JOBS:-6}"
