#!/bin/bash
# Extra training seeds for the rule comparison, fully chained:
#   train(rule,seed) chunk 1 -> chunk 2 -> next rule/seed ...   (one GPU at a time)
#   each finished model -> log + idm evaluation, 2 parts x 100 scenarios
# Results land in results/RULE[TAG]_sS_{log,idm}_p{0,1}.csv, models in runs/RULE[TAG]_sS/.
# Usage (repo root):  bash slurm/seeds.sh            (default: random clearance drift, seeds 1 2)
#                     RULES="drift" SEEDS="3" bash slurm/seeds.sh
#                     RULES="none" ENV=0 TAG=_x24 SEEDS="0" CHUNKS=5 bash slurm/seeds.sh   (-> runs/none_x24_s0)
# ENV is the collision/off-road loss weight (default 1). TAG is added to every run and CSV name.
# A run that already has final.pt is not retrained; only its missing evaluation CSVs are submitted.
# Don't rerun while this command's jobs are still queued or running: it would submit them again.
RULES=${RULES:-"random clearance drift"}
SEEDS=${SEEDS:-"1 2"}
CHUNKS=${CHUNKS:-2}
ENV=${ENV:-1}; TAG=${TAG:-}
case "$TAG" in ""|_*) ;; *) echo "TAG must start with an underscore, e.g. TAG=_x24"; exit 1 ;; esac
# With --export=ALL, a variable already exported in your shell overrides the value passed below.
for v in RULE SUFFIX EXTRA; do
  if printenv "$v" > /dev/null; then echo "$v is exported in your shell and would override this script; run: unset $v"; exit 1; fi
done
echo "seeds.sh: RULES='$RULES' SEEDS='$SEEDS' CHUNKS=$CHUNKS ENV=$ENV TAG='$TAG'"
mkdir -p logs results
prev=""
for s in $SEEDS; do
  for r in $RULES; do
    name=${r}${TAG}_s${s}
    if [ -f runs/$name/final.pt ]; then
      echo "skip training $name (final.pt exists); submitting only its missing evaluation parts"
      for a in log idm; do
        ONLY_MISSING=1 bash slurm/eval_parts.sh $name $a 2 200 || exit 1
      done
      continue
    fi
    for c in $(seq 1 $CHUNKS); do
      dep=""; if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; fi
      prev=$(sbatch --parsable $dep \
             --export=ALL,RULE=$r,ENV=$ENV,SUFFIX=${TAG}_s$s,EXTRA="--seed $s" slurm/train.sbatch) || exit 1
      echo "train $name chunk $c: $prev"
    done
    for a in log idm; do
      bash slurm/eval_parts.sh $name $a 2 200 $prev || exit 1
    done
  done
done
