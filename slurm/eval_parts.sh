#!/bin/bash
# Submit one evaluation split into parallel parts.
# Usage: bash slurm/eval_parts.sh NAME AGENTS NPARTS NSCEN [AFTER_JOBID]
#   e.g. bash slurm/eval_parts.sh clearance idm 4 200
#        bash slurm/eval_parts.sh drift log 4 200 66610000   (start after job 66610000 succeeds)
NAME=$1; AGENTS=$2; NPARTS=$3; NSCEN=$4; AFTER=$5
DEP=""; if [ -n "$AFTER" ]; then DEP="--dependency=afterok:$AFTER"; fi
mkdir -p logs results
for ((p=0; p<NPARTS; p++)); do
  j=$(sbatch --parsable $DEP --export=ALL,POLICY=runs/$NAME/final.pt,NAME=$NAME,AGENTS=$AGENTS,PART=$p,NPARTS=$NPARTS,NSCEN=$NSCEN,GIFS=10 slurm/eval.sbatch)
  echo "eval $NAME/$AGENTS part $p/$NPARTS: $j"
done
