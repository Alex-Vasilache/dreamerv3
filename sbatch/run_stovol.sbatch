#!/bin/bash -l
#SBATCH -J stovol
#SBATCH -p gpu-v100
#SBATCH -t 0-4:00:00
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=12G
#SBATCH -o /work/DoyaU/vasilache/work/slurm_logs/%x-%j.out
#SBATCH -e /work/DoyaU/vasilache/work/slurm_logs/%x-%j.err

# AFFECT_PLAN.md Study 1A: DreamerV3 on the stochasticity x volatility prediction
# task (env stovol), then evaluation on the participants' exact blocks and the
# model-agnostic analysis used for the human data (rutledge_rl/stovol).
#
#   sbatch -J e45003_stovol_pilot sbatch/run_stovol.sbatch [extra flags]
#   EVAL_PASSES=5 sbatch -J ... sbatch/run_stovol.sbatch --.*\\.rssm.free_nats 0
set -uo pipefail

source /apps/unit/DoyaU/vasilache/apps/source_dreamerv3_env.sh

CODE="${CODE:-/apps/unit/DoyaU/vasilache/apps/code/robot/dreamerv3}"
ANA=/apps/unit/DoyaU/vasilache/apps/code/rutledge_rl
CONFIGS="${CONFIGS:-stovol}"
EVAL_PASSES="${EVAL_PASSES:-5}"
RUN_DIR="${RUN_DIR:-$(dreamerv3_mktemp_run_dir "${SLURM_JOB_NAME:-stovol}")}"
mkdir -p "$RUN_DIR"
echo "RUN_DIR=$RUN_DIR" > "$RUN_DIR/job.env"
echo "ARGS=$*" >> "$RUN_DIR/job.env"
echo "[stovol] node=$(hostname) job=${SLURM_JOB_ID:-} run_dir=$RUN_DIR configs=$CONFIGS args=$*"
cd "$RUN_DIR"

python -u "$CODE/dreamerv3/main.py" --logdir "$RUN_DIR/logdir" \
  --configs $CONFIGS --jax.platform cuda "$@" || exit $?

CKPT=$(ls -d "$RUN_DIR"/logdir/ckpt/2* | sort | tail -1)
python -u "$CODE/dreamerv3/main.py" --logdir "$RUN_DIR/eval" \
  --configs $CONFIGS --jax.platform cuda "$@" \
  --script eval_only --run.from_checkpoint "$CKPT" --run.envs 1 \
  --run.steps $((EVAL_PASSES * 4 * 51 + 10)) \
  --env.stovol.fixed "$ANA/stovol/results/piray_task.npz" --env.stovol.log True || exit $?

cd "$ANA" && python -I stovol/src/agent_eval.py "$RUN_DIR"/eval/env0/stovol_trials.csv \
  --out "$RUN_DIR/agent_eval.json"
exit $?
