#!/bin/bash
# Legacy: slurm/seeds.sh replaced this for the reported runs. Kept for reference.
# Queue N one-hour training chunks that run one after another.
# Usage: bash slurm/train_chain.sh RULE N [ENV_WEIGHT] [SUFFIX]
#   e.g. bash slurm/train_chain.sh random 3
#        bash slurm/train_chain.sh none 3 0          (BC: no collision/off-road loss)
# Extra training flags: EXTRA="--seed 1" bash slurm/train_chain.sh random 3 1 _s1
RULE=$1; N=$2; ENV=${3:-1}; SUFFIX=${4:-}
mkdir -p logs
prev=$(sbatch --parsable --export=ALL,RULE=$RULE,ENV=$ENV,SUFFIX=$SUFFIX slurm/train.sbatch)
echo "submitted $prev"
for i in $(seq 2 $N); do
  prev=$(sbatch --parsable --dependency=afterany:$prev \
         --export=ALL,RULE=$RULE,ENV=$ENV,SUFFIX=$SUFFIX slurm/train.sbatch)
  echo "submitted $prev (after the previous one)"
done
