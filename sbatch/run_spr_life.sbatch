#!/bin/bash -l
#SBATCH -J spr_life
#SBATCH -p gpu-v100
#SBATCH -t 2-00:00:00
#SBATCH -N 1
#SBATCH -c 6
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=16G
#SBATCH -o /work/DoyaU/vasilache/work/slurm_logs/%x-%j.out
#SBATCH -e /work/DoyaU/vasilache/work/slurm_logs/%x-%j.err

# AFFECT_PLAN.md Stage 2: DreamerV3 living in Tojo's SPR arena (embodied/envs/spr_life.py).
#   sbatch -J e45007_spr_life sbatch/run_spr_life.sbatch [extra flags]
# A fixed RUN_DIR makes the run resumable across requeues.
set -uo pipefail
source /apps/unit/DoyaU/vasilache/apps/source_dreamerv3_env.sh
export MUJOCO_GL=egl

CODE="${CODE:-/apps/unit/DoyaU/vasilache/apps/code/robot/dreamerv3}"
export SPR_SIM_DIR="${SPR_SIM_DIR:-/apps/unit/DoyaU/vasilache/apps/code/robot/spr-rlsim2real/apps/rlSim2Real/training}"
CONFIGS="${CONFIGS:-spr_life}"
RUN_DIR="${RUN_DIR:-$(dreamerv3_mktemp_run_dir "${SLURM_JOB_NAME:-spr_life}")}"
mkdir -p "$RUN_DIR"
echo "RUN_DIR=$RUN_DIR" > "$RUN_DIR/job.env"
echo "CONFIGS=$CONFIGS" >> "$RUN_DIR/job.env"
echo "ARGS=$*" >> "$RUN_DIR/job.env"
echo "[spr_life] node=$(hostname) job=${SLURM_JOB_ID:-} run_dir=$RUN_DIR configs=$CONFIGS args=$*"
cd "$RUN_DIR"
python -u "$CODE/dreamerv3/main.py" --logdir "$RUN_DIR/logdir" \
  --configs $CONFIGS --jax.platform cuda "$@"
exit $?
