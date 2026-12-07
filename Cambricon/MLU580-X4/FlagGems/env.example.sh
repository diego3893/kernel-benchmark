# Copy to env-flaggems.sh and adjust the installed toolkit and virtualenv paths.
flaggems_env_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export NEUWARE_HOME="${NEUWARE_HOME:-/usr/local/neuware}"
export PATH="$NEUWARE_HOME/bin:$PATH"
export LD_LIBRARY_PATH="${MLU_RUNTIME_LIB_DIR:+$MLU_RUNTIME_LIB_DIR:}$NEUWARE_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -n "${MLU_SYSROOT:-}" ]]; then
    export CPATH="$MLU_SYSROOT/include/python3.10:$MLU_SYSROOT/include:$MLU_SYSROOT/include/x86_64-linux-gnu${CPATH:+:$CPATH}"
fi
source "$flaggems_env_dir/.venv-flaggems/bin/activate"
unset flaggems_env_dir
