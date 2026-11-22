#!/bin/bash
# Extra training seeds for the rule comparison, fully chained:
#   train(rule,seed) chunk 1 -> chunk 2 -> next rule/seed ...   (one GPU at a time)
#   each finished model -> log + idm evaluation, 2 parts x 100 scenarios
# Results land in results/RULE_sS_{log,idm}_p{0,1}.csv, models in runs/RULE_sS/.
# Usage (repo root):  bash slurm/seeds.sh            (default: random clearance drift, seeds 1 2)
#                     RULES="drift" SEEDS="3" bash slurm/seeds.sh
RULES=${RULES:-"random clearance drift"}
SEEDS=${SEEDS:-"1 2"}
CHUNKS=${CHUNKS:-2}
mkdir -p logs results
prev=""
for s in $SEEDS; do
  for r in $RULES; do
    name=${r}_s${s}
    if [ -f runs/$name/final.pt ]; then echo "skip $name (already trained)"; continue; fi
    for c in $(seq 1 $CHUNKS); do
      dep=""; if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; fi
      prev=$(sbatch --parsable $dep \
             --export=ALL,RULE=$r,ENV=1,SUFFIX=_s$s,EXTRA="--seed $s" slurm/train.sbatch) || exit 1
      echo "train $name chunk $c: $prev"
    done
    for a in log idm; do
      bash slurm/eval_parts.sh $name $a 2 200 $prev || exit 1
    done
  done
done
