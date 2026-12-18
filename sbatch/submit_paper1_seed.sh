#!/bin/bash
# Full paper-1 chain for one world-model run: stage 0 probes -> replay states +
# random 80/20 split -> guess (stage 2 raw + stage 3 macro) on 80% -> spread
# (stage 4) on the held-out 20%. Out: paper1/seeds/TAG/.
#   ./sbatch/submit_paper1_seed.sh TAG ENV RUN [CHUNKS] [STEPS]
set -euo pipefail
tag=$1; e=$2; run=$3; c=${4:-1000}; st=${5:-50000}
P=/work/DoyaU/vasilache/work/paper1; D=$P/seeds/$tag; mkdir -p $D/stage0
X='--exclude=saion-gpu[01,09,10,13]'; n=$((c * 8 / 10))
sub() { STAGE=$1 ARGS="$3" sbatch --parsable -p gpu-p100 --gres=gpu:p100:1 $X ${4:+--dependency=afterok:$4} -J $2 sbatch/run_paper1_stage.sbatch; }
a=$(sub stage0 p1s0_$tag "--env $e --run $run --out $D/stage0")
b=$(sub split p1sp_$tag "--env $e --src $D/full --chunks $c --run $run --out $D")
g=$(sub stage2 p1sg_$tag "--env $e --run $run --stage0 $D/stage0 --out $D --chunks $n --steps $st" $a:$b)
u=$(sub stage4c p1su_$tag "--env $e --run $run --model $D --chunks $n --unseen $D/unseen_$e.npz --out $D" $g)
echo "$tag $e $run stage0 $a split $b guess $g spread $u" | tee -a $P/seeds/jobs.txt
