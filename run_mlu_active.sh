#!/usr/bin/env bash
set -eo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export BENCH_WORKSPACE=${BENCH_WORKSPACE:-$(dirname -- "$root")}
source "${BENCH_ENV:-$BENCH_WORKSPACE/env.sh}"
exec python3 "$root/benchmark.py" --platform mlu580-x4 --format active "$@"
