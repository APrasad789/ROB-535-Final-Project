#!/bin/bash
# Extra training seeds, fully chained:
#   train(rule,seed) chunk 1 -> chunk 2 -> next rule/seed ...   (one GPU at a time)
#   each finished model -> log + idm evaluation, 2 parts x 100 scenarios
# Results: results/RULE${TAG}_sS_{log,idm}_p{0,1}.csv, models: runs/RULE${TAG}_sS/.
# Usage (repo root):  bash slurm/seeds.sh            (default: random clearance drift, seeds 1 2)
#                     RULES="drift" SEEDS="3" bash slurm/seeds.sh
# Ablations / variants (ENV = collision+off-road loss weight, TAG = extra name part,
# TRAIN_ARGS = extra flags for avproj.train):
#   RULES="random" ENV=0 TAG=_env0 SEEDS="0 1 2" bash slurm/seeds.sh   -> runs/random_env0_s0 ...
#   RULES="none" ENV=0 TAG=_long TRAIN_ARGS="--epochs 45" SEEDS="0 1 2" CHUNKS=3 bash slurm/seeds.sh
# A run that already has final.pt is not retrained, but any of its missing evaluation
# parts are (re)submitted, so rerunning the same command repairs failed evaluations.
# Don't keep RULE, SUFFIX or EXTRA exported in your shell (Slurm lets the caller's value win).
RULES=${RULES:-"random clearance drift"}
ENV=${ENV:-1}; TAG=${TAG:-}; TRAIN_ARGS=${TRAIN_ARGS:-}
SEEDS=${SEEDS:-"1 2"}
CHUNKS=${CHUNKS:-2}
NPARTS=2; NSCEN=200
mkdir -p logs results
prev=""
for s in $SEEDS; do
  for r in $RULES; do
    name=${r}${TAG}_s${s}
    if [ -f runs/$name/final.pt ]; then
      for a in log idm; do
        for ((p=0; p<NPARTS; p++)); do
          f=results/${name}_${a}_p${p}.csv
          if [ ! -f $f ] && ! squeue -h -u $USER -o "%j %k" | grep -q "eval.*${name}_${a}_p${p}"; then
            j=$(sbatch --parsable --job-name=eval --comment=${name}_${a}_p${p} \
                --export=ALL,POLICY=runs/$name/final.pt,NAME=$name,AGENTS=$a,PART=$p,NPARTS=$NPARTS,NSCEN=$NSCEN,GIFS=0 \
                slurm/eval.sbatch) || exit 1
            echo "missing $f -> resubmitted eval: $j"
          fi
        done
      done
      echo "skip training $name (already trained)"; continue
    fi
    for c in $(seq 1 $CHUNKS); do
      dep=""; if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; fi
      prev=$(sbatch --parsable $dep \
             --export=ALL,RULE=$r,ENV=$ENV,SUFFIX=${TAG}_s$s,EXTRA="--seed $s $TRAIN_ARGS" slurm/train.sbatch) || exit 1
      echo "train $name chunk $c: $prev"
    done
    for a in log idm; do
      bash slurm/eval_parts.sh $name $a $NPARTS $NSCEN $prev || exit 1
    done
  done
done
