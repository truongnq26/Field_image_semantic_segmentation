#!/usr/bin/env bash
# Source this file: source ./activate.sh

MMS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MMS_ROOT
export CONDA_PREFIX="$MMS_ROOT/env"
export CONDA_DEFAULT_ENV="$MMS_ROOT/env"
export PATH="$MMS_ROOT/env/bin:$PATH"
export PYTHONPATH="$MMS_ROOT/repo:$MMS_ROOT/mmcv-src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME="$MMS_ROOT/env"
export CPATH="$MMS_ROOT/env/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$MMS_ROOT/env/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$MMS_ROOT/env/lib:$MMS_ROOT/env/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PIP_CACHE_DIR="$MMS_ROOT/pip-cache"
export TORCH_HOME="$MMS_ROOT/cache/torch"
export MIM_CACHE_DIR="$MMS_ROOT/cache/mim"
export XDG_CACHE_HOME="$MMS_ROOT/cache/xdg"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$MMS_ROOT/repo"
echo "MMSegmentation ready: $MMS_ROOT"
echo "Python: $(command -v python)"
