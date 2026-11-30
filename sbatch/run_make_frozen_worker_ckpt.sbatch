#!/bin/bash -l
#SBATCH -J fwsrc
#SBATCH -p intel
#SBATCH -t 0-03:00:00
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -o /work/DoyaU/vasilache/work/slurm_logs/%x-%j.out
#SBATCH -e /work/DoyaU/vasilache/work/slurm_logs/%x-%j.err

# Frozen-worker start checkpoints (2026-11-30): for each seed, write a step-0
# checkpoint of the recipe (fresh init), then splice its manager into h0875's 4M
# milestone with tools/make_frozen_worker_ckpt.py. Output: fwsrc_sN blocks in
# configs.yaml point at $OUT/h0875_mgrfresh_sN.
set -euo pipefail
REPO=/apps/unit/DoyaU/vasilache/apps/code/dreamerv3
OUT=/work/DoyaU/vasilache/work/frozen_worker_src
SRC=$(ls -d /bucket/DoyaU/vasilache/bucket/results/dreamerv3/h0875_pinpad_six_*/logdir/ckpt_milestones/000004000000)
RECIPE="director director_og wkr_ent_fixed wkr_v3 goal_som_line goal_even goal_hold_reach goal_hold_done goal_hold_cap8 goal_hold_realsw pubmatch"
source /apps/unit/DoyaU/vasilache/apps/source_dreamerv3_env.sh
mkdir -p "$OUT"
for SEED in ${SEEDS:-0 1 2 3 4}; do
  FRESH="$OUT/fresh_s$SEED"
  if [ ! -f "$FRESH/ckpt/latest" ]; then
    python -u "$REPO/dreamerv3/main.py" --logdir "$FRESH" --seed "$SEED" \
      --configs $RECIPE --task pinpad_six --run.envs 1 --run.steps 0 \
      --run.log_video False --agent.report False --logger.outputs jsonl \
      --jax.platform "${PLATFORM:-cpu}" --jax.prealloc False
  fi
  python -u "$REPO/tools/make_frozen_worker_ckpt.py" --src "$SRC" \
    --fresh "$FRESH" --out "$OUT/h0875_mgrfresh_s$SEED"
done
echo "[done]"
