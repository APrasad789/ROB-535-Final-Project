#!/bin/bash
# Submit one evaluation split into parallel parts.
# Usage: bash slurm/eval_parts.sh NAME AGENTS NPARTS NSCEN [AFTER_JOBID]
#   e.g. bash slurm/eval_parts.sh clearance idm 4 200
#        bash slurm/eval_parts.sh drift log 4 200 66610000   (start after job 66610000 succeeds)
# Optional overrides (e.g. evaluating someone else's model under a new name):
#   MODEL=/path/to/final.pt   model file (default runs/NAME/final.pt)
#   OUTNAME=random_full       name used for results/OUTNAME_AGENTS_pK.csv (default NAME)
#   GIFS=0                    GIFs from part 0 (default 10)
#   ONLY_MISSING=1            submit only the parts whose CSV doesn't exist yet (seeds.sh uses this)
# With --export=ALL, a variable already exported in your shell overrides the value passed to the job.
for v in POLICY NAME AGENTS PART NPARTS NSCEN DRIFT FILES; do
  if printenv "$v" > /dev/null; then echo "$v is exported in your shell and would override this script; run: unset $v"; exit 1; fi
done
NAME=$1; AGENTS=$2; NPARTS=$3; NSCEN=$4; AFTER=$5
POL=${MODEL:-runs/$NAME/final.pt}; OUT=${OUTNAME:-$NAME}
if [ -z "$AFTER" ] && [ ! -f "$POL" ]; then echo "model not found: $POL"; exit 1; fi
DEP=""; if [ -n "$AFTER" ]; then DEP="--dependency=afterok:$AFTER"; fi
mkdir -p logs results
for ((p=0; p<NPARTS; p++)); do
  CSV=results/${OUT}_${AGENTS}_p$p.csv; if [ "$NPARTS" -eq 1 ]; then CSV=results/${OUT}_${AGENTS}.csv; fi
  if [ -n "$ONLY_MISSING" ] && [ -f "$CSV" ]; then echo "eval $OUT/$AGENTS part $p/$NPARTS: $CSV exists, skipped"; continue; fi
  j=$(sbatch --parsable $DEP --export=ALL,POLICY=$POL,NAME=$OUT,AGENTS=$AGENTS,PART=$p,NPARTS=$NPARTS,NSCEN=$NSCEN,GIFS=${GIFS:-10} slurm/eval.sbatch) || exit 1
  echo "eval $OUT/$AGENTS part $p/$NPARTS: $j"
done
