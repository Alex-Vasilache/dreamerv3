#!/bin/bash -l
#SBATCH -J robot_life
#SBATCH -p gpu-v100
#SBATCH -t 2-00:00:00
#SBATCH -N 1
#SBATCH -c 6
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=16G
#SBATCH -o /work/DoyaU/vasilache/work/slurm_logs/%x-%j.out
#SBATCH -e /work/DoyaU/vasilache/work/slurm_logs/%x-%j.err

# AFFECT_PLAN.md Stage 2: our simulated robot living in an arena (embodied/envs/robot_life.py).
#   sbatch -J e45011_robot_life sbatch/run_robot_life.sbatch [extra flags]
# A fixed RUN_DIR makes the run resumable across requeues.
set -uo pipefail
source /apps/unit/DoyaU/vasilache/apps/source_dreamerv3_env.sh
# CONV_IMPL=native uses XLA's own convolution instead of the reference
# (im2col) workaround, which needs ~9 GB per op at 64 px images.
# CONV_IMPL=shift: the same maths as the reference, output-sized memory.
if [ "${CONV_IMPL:-}" = native ]; then unset DREAMERV3_CONV_IMPL;
elif [ -n "${CONV_IMPL:-}" ]; then export DREAMERV3_CONV_IMPL="$CONV_IMPL"; fi
export MUJOCO_GL=egl

CODE="${CODE:-/apps/unit/DoyaU/vasilache/apps/code/robot/dreamerv3}"
CONFIGS="${CONFIGS:-robot robot_sim robot_life}"
RUN_DIR="${RUN_DIR:-$(dreamerv3_mktemp_run_dir "${SLURM_JOB_NAME:-robot_life}")}"
mkdir -p "$RUN_DIR"
echo "RUN_DIR=$RUN_DIR" > "$RUN_DIR/job.env"
echo "CONFIGS=$CONFIGS" >> "$RUN_DIR/job.env"
echo "ARGS=$*" >> "$RUN_DIR/job.env"
echo "[robot_life] node=$(hostname) job=${SLURM_JOB_ID:-} run_dir=$RUN_DIR configs=$CONFIGS args=$*"
cd "$RUN_DIR"
python -u "$CODE/dreamerv3/main.py" --logdir "$RUN_DIR/logdir" \
  --configs $CONFIGS --jax.platform cuda "$@"
exit $?
