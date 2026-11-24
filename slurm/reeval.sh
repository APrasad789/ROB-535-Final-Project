#!/bin/bash
# Re-evaluate finished models with metric v2 (no training). Safe to rerun: parts that are
# done or already queued are skipped, so rerunning after a TIMEOUT resubmits only the gaps.
# Usage (repo root):
#   MODELS="RUNDIR ..." [AGENTS="log idm"] [NPARTS=2] [NSCEN=200] [RESDIR=results/v2] bash slurm/reeval.sh
# RUNDIR is a run folder, yours or a teammate's, e.g.
#   A=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/ankurpr/final_project/runs
#   MODELS="$A/none $A/random" bash slurm/reeval.sh                                       # 200 scenarios, log+idm
#   MODELS="$A/drift $A/drift_s1" AGENTS=idm NPARTS=6 NSCEN=1000 RESDIR=results/v2full bash slurm/reeval.sh
# Results are named after the run folder: results/v2/none_log_p0.csv, ...
AGENTS=${AGENTS:-"log idm"}; NPARTS=${NPARTS:-2}; NSCEN=${NSCEN:-200}
export RESDIR=${RESDIR:-results/v2}
for m in $MODELS; do
  m=${m%/}; name=$(basename $m)
  if [ ! -f $m/final.pt ]; then echo "no model: $m/final.pt (skipped)"; continue; fi
  for a in $AGENTS; do
    MODEL=$m/final.pt OUTNAME=$name GIFS=0 bash slurm/eval_parts.sh $name $a $NPARTS $NSCEN | grep -v "done already"
  done
done
