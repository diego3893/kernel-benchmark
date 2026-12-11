#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_HOME=/usr/local/cuda-12.6
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES=
git -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=20 clone --branch v3.9.2 --depth 1 https://github.com/NVIDIA/cutlass.git cutlass
test "$(git -C cutlass rev-parse HEAD)" = ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e
"$CUDACXX" --version
"$CUDA_HOME/bin/ncu" --version
cmake -S cutlass -B build -G Ninja \
    -DCMAKE_CUDA_COMPILER="$CUDACXX" -DCUDAToolkit_ROOT="$CUDA_HOME" -DCMAKE_BUILD_TYPE=Release \
    -DCUTLASS_NVCC_ARCHS=80 -DCUTLASS_ENABLE_TESTS=OFF -DCUTLASS_ENABLE_EXAMPLES=OFF -DCUTLASS_ENABLE_CUBLAS=ON \
    -DCUTLASS_LIBRARY_OPERATIONS=gemm \
    -DCUTLASS_LIBRARY_KERNELS=cutlass_tensorop_s16816gemm_f16_128x128_32x3_tn_align8
cmake --build build --target cutlass_profiler --parallel 8
sha256sum build/tools/profiler/cutlass_profiler
grep -F cutlass_tensorop_s16816gemm_f16_128x128_32x3_tn_align8 build/tools/library/generated_kernels.txt
