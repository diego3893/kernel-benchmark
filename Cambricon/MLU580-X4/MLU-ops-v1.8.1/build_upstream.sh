#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$root/../../.." && pwd)
workspace=$(realpath -- "${BENCH_WORKSPACE:-$(dirname -- "$repo")}")
commit=9b0c8565f28ba8313cf0e6895133f3c69c305dd3
env_file=${BENCH_ENV:-$workspace/env.sh}
if [[ -f "$env_file" ]]; then
    set +u
    source "$env_file"
    set -u
fi
source_tree=${MLUOPS_SOURCE:-${ZCX_MLU_OPS_SOURCE:-$workspace/mlu-ops-v1.8.1}}
build=${MLUOPS_BUILD:-$workspace/.checks/mlu-ops-v1.8.1-configure}
if [[ ! -e "$source_tree" ]]; then
    git clone --branch v1.8.1 --depth 1 https://github.com/Cambricon/mlu-ops.git "$source_tree"
fi
[[ $(git -C "$source_tree" rev-parse HEAD) == "$commit" ]] || { echo 'Unexpected MLU-OPS commit' >&2; exit 2; }
git -C "$source_tree" diff --quiet HEAD -- || { echo 'MLU-OPS tracked source has local changes' >&2; exit 2; }
git -C "$source_tree" submodule update --init --recursive
: "${NEUWARE_HOME:?Set NEUWARE_HOME to the CNToolkit installation and make CNNL visible}"

args=(
    "-DNEUWARE_HOME=$NEUWARE_HOME"
    '-DBUILD_VERSION=1.8.1'
    '-DMAJOR_VERSION=1'
    '-DMLUOP_MLU_ARCH_LIST=mtp_613'
    "-DMLUOP_BUILD_SPECIFIC_OP=${MLUOPS_OPERATORS:-abs;sqrt;nms_rotated;ms_deform_attn_forward}"
    '-DMLUOP_SYMBOL_VIS_FILE=symbol_visibility.map'
    '-DMLUOP_BUILD_GTEST=ON'
)
sysroot=${BENCH_SYSROOT:-${ZCX_MLU_SYSROOT:-}}
fmt_dir=${BENCH_FMT_DIR:-}
if [[ -z "$fmt_dir" && -d "$workspace/tools/fmt-prefix/lib/cmake/fmt" ]]; then
    fmt_dir=$workspace/tools/fmt-prefix/lib/cmake/fmt
fi
if [[ -n "$sysroot" ]]; then
    args+=("-DCMAKE_PREFIX_PATH=$sysroot" "-DLIBEIGEN3_INCLUDE_DIRS=$sysroot/include/eigen3")
fi
if [[ -n "$fmt_dir" ]]; then
    args+=("-Dfmt_DIR=$fmt_dir")
fi
if [[ -n ${CAMBRICON_GCC_TOOLCHAIN:-} ]]; then
    args+=("-DBANG_CNCC_FLAGS=--gcc-toolchain=$CAMBRICON_GCC_TOOLCHAIN")
fi
cmake -S "$source_tree" -B "$build" "${args[@]}" "$@"
cmake --build "$build" --parallel "${BUILD_JOBS:-4}"
test -x "$build/test/mluop_gtest"
