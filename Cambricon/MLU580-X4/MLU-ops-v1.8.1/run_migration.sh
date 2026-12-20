#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=${BENCH_WORKSPACE:-$(cd -- "$root/../../../.." && pwd)}
operation=${1:?Specify abs or sqrt}
card=${2:?Specify physical card}
run_id=${3:-migration-$(date -u +%Y%m%dT%H%M%SZ)}
shift 2
if (( $# )); then shift; fi
[[ "$operation" =~ ^(abs|sqrt|indice_convolution_forward|indice_convolution_backward_data|indice_convolution_backward_filter|dcn_forward|dcn_backward_data|dcn_backward_weight|ms_deform_attn_forward|ms_deform_attn_backward)$ && "$card" =~ ^[0-7]$ ]]
source "${BENCH_ENV:-$workspace/env.sh}"
export MLU_VISIBLE_DEVICES="$card" BENCH_WORKSPACE="$workspace"
export LD_LIBRARY_PATH="$workspace/.checks/mlu-ops-v1.8.1-configure/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$workspace/tools/trace-python${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${BENCH_MIGRATION_PYTHON:-$workspace/.venv-flaggems/bin/python}
[[ -x "$python_bin" ]] || python_bin=python3
exec "$python_bin" "$root/$operation/test.py" --workspace "$workspace" --device "$card" --run-id "$run_id" "$@"
