#!/bin/bash
#SBATCH -J p1stage
#SBATCH -p gpu-v100
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-06:00:00
#SBATCH -o /work/DoyaU/vasilache/work/slurm_logs/%x-%j.out
#SBATCH -e /work/DoyaU/vasilache/work/slurm_logs/%x-%j.err
# Paper-1 offline stages (no training run): python -m dreamerv3.paper1.$STAGE $ARGS
#   STAGE=stage0 ARGS="--env crafter --run RUN --out DIR" sbatch -J p1s0_crafter ...
set -uo pipefail
CLONE=/work/DoyaU/vasilache/work/dreamerv3_env_routeA
CODE=${CODE:-/apps/unit/DoyaU/vasilache/apps/code/dreamerv3_jumpy}
module purge
_PY311_LIB=/apps/free88/python/3.11.4/lib
if ! module is-avail python/3.11.4 2>/dev/null; then
  module use /apps/.modulefiles88 2>/dev/null || true
fi
module load python/3.11.4 2>/dev/null || export LD_LIBRARY_PATH="${_PY311_LIB}:${LD_LIBRARY_PATH:-}"
source "$CLONE/bin/activate"
python -c 'import sys' >/dev/null 2>&1 || export LD_LIBRARY_PATH="${_PY311_LIB}:${LD_LIBRARY_PATH:-}"
unset DREAMERV3_CONV_IMPL
export MUJOCO_GL=egl
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_strict_conv_algorithm_picker=false"
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.75}
: "${STAGE:?}" "${ARGS:?}"
cd "$CODE"
echo "[p1] $STAGE $ARGS @ $(git rev-parse --short HEAD) on $(hostname)"
python -u -m dreamerv3.paper1.$STAGE $ARGS
