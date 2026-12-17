#!/bin/bash
#SBATCH -J jdata
#SBATCH -p gpu-v100
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 2-00:00:00
#SBATCH -o /work/DoyaU/vasilache/work/slurm_logs/%x-%j.out
#SBATCH -e /work/DoyaU/vasilache/work/slurm_logs/%x-%j.err
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
# Paper-1 datasets: a plain DreamerV3 run (size6m, `dreamerv3 pubmatch`) whose
# replay + world model checkpoints feed the offline jump-model stages.
# One 16 GB card (size6m is small); native conv via the Route-A clone.
#   EXP_TAG=h2228 TASK=crafter_reward EXTRA="..." sbatch -J h2228_crafter ...
set -uo pipefail
CLONE=/work/DoyaU/vasilache/work/dreamerv3_env_routeA
CODE=/apps/unit/DoyaU/vasilache/apps/code/dreamerv3_jumpy_data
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
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.75}  # 0.9 OOMed loading the report kernels (h2230)

: "${EXP_TAG:?}" "${TASK:?}"
STEPS="${STEPS:-2e6}"
EXTRA="${EXTRA:-}"
# Fixed run dir per experiment + job id so requeues resume.
RUN_DIR="${RUN_DIR:-/work/DoyaU/vasilache/work/${EXP_TAG}_${TASK}_dv3data_j${SLURM_JOB_ID}}"
mkdir -p "$RUN_DIR"; cd "$RUN_DIR"
{ echo "RUN_DIR=$RUN_DIR"; echo "EXP_TAG=$EXP_TAG"; echo "TASK=$TASK"; echo "STEPS=$STEPS";
  echo "EXTRA=$EXTRA"; echo "CODE=$CODE@$(git -C $CODE rev-parse --short HEAD)"; echo "NODE=$(hostname)"; } > job.env
trap 'echo "[jdata] USR1: requeue"; scontrol requeue $SLURM_JOB_ID; exit 0' USR1

python -u "$CODE/dreamerv3/main.py" \
  --logdir "$RUN_DIR/logdir" \
  --configs dreamerv3 pubmatch \
  --task "$TASK" \
  --run.steps "$STEPS" \
  --logger.outputs jsonl,scope \
  --jax.platform cuda \
  $EXTRA &
PID=$!
wait $PID
exit $?
