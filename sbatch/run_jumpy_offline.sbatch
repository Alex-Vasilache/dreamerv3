#!/bin/bash -l
#SBATCH -J joff
#SBATCH -t 0-12:00:00
#SBATCH -N 1
#SBATCH -o /work/DoyaU/vasilache/work/slurm_logs/%x-%j.out
#SBATCH -e /work/DoyaU/vasilache/work/slurm_logs/%x-%j.err
#SBATCH --requeue
#SBATCH --open-mode=append

# Offline jump-model test (dreamerv3/jumpy_offline.py). Array rows of PARAMS:
#   "EXP_TAG DATA_RUN_DIR UPDATES BLOCKS..."
# Each row trains only the jump model on the frozen world model + replay of
# DATA_RUN_DIR. A requeue restarts the row from scratch (fixed RUN_DIR wiped).
set -uo pipefail
REPO=/apps/unit/DoyaU/vasilache/apps/code/dreamerv3_jumpy
WD=/work/DoyaU/vasilache/work
mapfile -t ROWS < "${PARAMS:?}"
read -r EXP_TAG DATA UPDATES BLOCKS <<< "${ROWS[$SLURM_ARRAY_TASK_ID]}"
TAGB="$(printf %s "$BLOCKS" | tr ' ' '-')"
RUN_DIR="$WD/${EXP_TAG}_offline_${TAGB}_j${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
rm -rf "$RUN_DIR"; mkdir -p "$RUN_DIR"
source /apps/unit/DoyaU/vasilache/apps/source_dreamerv3_env.sh
unset DREAMERV3_CONV_IMPL
{ echo "EXP_TAG=$EXP_TAG"; echo "DATA=$DATA"; echo "BLOCKS=$BLOCKS"; echo "RUN_DIR=$RUN_DIR"; echo "JOB=$SLURM_JOB_ID"; } | tee "$RUN_DIR/job.env"
python -u "$REPO/dreamerv3/jumpy_offline.py" --logdir "$RUN_DIR/logdir" \
  --configs $BLOCKS --task pinpad_four --offline.data "$DATA" \
  --offline.updates "$UPDATES" --jax.platform cuda --jax.prealloc False
echo "[done] rc=$?"
