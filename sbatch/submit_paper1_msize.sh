#!/bin/bash
# Macro-size comparison: stage-3 guess with M = 1..128 on the 80% split.
#   ./sbatch/submit_paper1_msize.sh "128 1 2 4 16"
set -euo pipefail
R=/work/DoyaU/vasilache/work; P=$R/paper1; O=$P/split; X='--exclude=saion-gpu[01,09,10,13]'
for m in $1; do D=$P/msize/M$m; mkdir -p $D
 for e in pinpad cartpole crafter breakout; do n=800; st=50000
  case $e in pinpad) run=$R/h2233_pinpad_four_dv3data_j4878569;; cartpole) run=$R/jumpy_data_src/dmc_cartpole_swingup;; crafter) run=$R/h2231_crafter_reward_dv3data_j4877511;; breakout) run=$R/h2229_atari_breakout_dv3data_j4877508; n=2400; st=100000;; esac
  for f in train_${e}_c$n.npz test_${e}_32x1500.npz; do [ -e $D/$f ] || ln $O/$f $D/$f; done
  j=$(STAGE=stage2 ARGS="--env $e --run $run --stage0 $P/stage0 --out $D --input macro --chunks $n --steps $st --M $m" sbatch --parsable -p gpu-p100 --gres=gpu:p100:1 $X -J p1m${m}_$e sbatch/run_paper1_stage.sbatch)
  echo "M$m $e $j" | tee -a $P/msize/jobs.txt; done; done
