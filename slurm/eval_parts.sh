#!/bin/bash
# Submit one evaluation split into parallel parts.
# Usage: bash slurm/eval_parts.sh NAME AGENTS NPARTS NSCEN [AFTER_JOBID]
#   e.g. bash slurm/eval_parts.sh clearance idm 4 200
#        bash slurm/eval_parts.sh drift log 4 200 66610000   (start after job 66610000 succeeds)
# Optional overrides (e.g. evaluating someone else's model under a new name):
#   MODEL=/path/to/final.pt   model file (default runs/NAME/final.pt)
#   OUTNAME=random_full       name used for results/OUTNAME_AGENTS_pK.csv (default NAME)
#   GIFS=0                    GIFs from part 0 (default 10)
#   RESDIR=results/v2full     output folder (default results/v2)
# Parts whose CSV already exists, or that are already queued, are skipped, so rerunning
# the same command only resubmits what's missing (e.g. after a TIMEOUT).
NAME=$1; AGENTS=$2; NPARTS=$3; NSCEN=$4; AFTER=$5
POL=${MODEL:-runs/$NAME/final.pt}; OUT=${OUTNAME:-$NAME}
if [ -z "$AFTER" ] && [ ! -f "$POL" ]; then echo "model not found: $POL"; exit 1; fi
DEP=""; if [ -n "$AFTER" ]; then DEP="--dependency=afterok:$AFTER"; fi
RD=${RESDIR:-results/v2}
mkdir -p logs $RD
for ((p=0; p<NPARTS; p++)); do
  tag=$(basename $RD)_${OUT}_${AGENTS}_p${p}
  if [ -f $RD/${OUT}_${AGENTS}_p${p}.csv ]; then echo "done already: $RD/${OUT}_${AGENTS}_p${p}.csv"; continue; fi
  if [ -z "$AFTER" ] && squeue -h -u $USER -o "%k" | grep -qx "$tag"; then echo "queued already: $tag"; continue; fi
  j=$(sbatch --parsable $DEP --comment=$tag --export=ALL,RESDIR=$RD,POLICY=$POL,NAME=$OUT,AGENTS=$AGENTS,PART=$p,NPARTS=$NPARTS,NSCEN=$NSCEN,GIFS=${GIFS:-10} slurm/eval.sbatch) || exit 1
  echo "eval $OUT/$AGENTS part $p/$NPARTS: $j"
done
