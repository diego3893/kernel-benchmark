#!/usr/bin/env bash
set -eo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=${BENCH_WORKSPACE:?}
source "${BENCH_ENV:-$workspace/env.sh}"
export MLU_VISIBLE_DEVICES="$2" BENCH_WORKSPACE="$workspace"
export LD_LIBRARY_PATH="${MLUOPS_BUILD:-$workspace/.checks/mlu-ops-v1.8.1-configure}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$workspace/tools/trace-python${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
python_bin=${BENCH_MIGRATION_PYTHON:-$workspace/.venv-flaggems/bin/python}
[[ -x "$python_bin" ]] || python_bin=python3
exec "$python_bin" -u "$root/active_worker.py" "$@"
