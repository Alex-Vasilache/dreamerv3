#!/bin/bash
# Random 80/20 split -> guess (stage 2+3) -> spread (stage 4), one chain per game.
#   ./sbatch/submit_paper1_split.sh "pinpad cartpole ..." [seed]
set -euo pipefail
R=/work/DoyaU/vasilache/work; P=$R/paper1; O=$P/split; S=${2:-0}; mkdir -p $O
sub() { STAGE=$1 ARGS="$3" sbatch --parsable -p ${PART:-gpu-p100} --gres=gpu:1 --exclude=saion-gpu[01,09,10,13] ${4:+--dependency=afterok:$4} -J $2 sbatch/run_paper1_stage.sbatch; }
for e in $1; do
  src=$P/stage2_diag; c=1000; st=50000
  case $e in
    pinpad) run=$R/h2233_pinpad_four_dv3data_j4878569; src=$P/stage2_pinpad;;
    cartpole) run=$R/jumpy_data_src/dmc_cartpole_swingup;;
    crafter) run=$R/h2231_crafter_reward_dv3data_j4877511;;
    breakout) run=$R/h2229_atari_breakout_dv3data_j4877508; src=$P/stage2_c3000; c=3000; st=100000;;
  esac
  n=$((c * 8 / 10)); x=""
  [ -f $O/unseen_$e.npz ] || x=$(sub split p1sp_$e "--env $e --src $src --chunks $c --out $O")
  g=$(sub stage2 p1sg_${e}_s$S "--env $e --run $run --stage0 $P/stage0 --out $O --chunks $n --steps $st --seed $S" $x)
  u=$(sub stage4c p1su_${e}_s$S "--env $e --run $run --model $O --chunks $n --unseen $O/unseen_$e.npz --out $O --seed $S" $g)
  w=$(sub stage4c p1sr_${e}_s$S "--env $e --run $run --model $O --chunks $n --unseen $O/unseen_$e.npz --out $O --seed $S --kind raw" $g)
  echo "$e s$S $x $g $u $w" | tee -a $O/jobs.txt
done
