#!/bin/bash
# Closed-loop evaluation on CPU, optionally one part of a split evaluation.
# Usually submitted by slurm/eval_parts.sh. Env vars (default):
#   POLICY (required: .pt path, or constvel/logreplay), NAME, AGENTS (log|idm),
#   PART (0), NPARTS (1), NSCEN (200), RESDIR (results/v2), FILES (data/womd/val/*),
#   GIFS (10, part 0 only), DRIFT (unset; set to save drift samples)
# Writes RESDIR/NAME_AGENTS[_pPART].csv; poses go to results/poses/ (gitignored).
# Drift logging (training files, one job):
#   sbatch --export=ALL,POLICY=runs/random/final.pt,NAME=random_trainfiles,AGENTS=log,DRIFT=results/drift_random.npz,FILES="data/womd/train/*",GIFS=0 slurm/eval.sbatch
#SBATCH --job-name=eval
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
source $HOME/miniforge3/bin/activate av
case "$POLICY" in *.pt) if [ ! -f "$POLICY" ]; then echo "model not found: $POLICY (training unfinished?)"; exit 1; fi;; esac
PART=${PART:-0}; NPARTS=${NPARTS:-1}
RESDIR=${RESDIR:-results/v2}     # metric v2 (path-based recovery). results/v1/ = old v1, frozen
mkdir -p $RESDIR
OUT=$RESDIR/${NAME}_${AGENTS}.csv
if [ "$NPARTS" -gt 1 ]; then OUT=$RESDIR/${NAME}_${AGENTS}_p${PART}.csv; fi
EXTRA=""
if [ -n "$DRIFT" ]; then EXTRA="--drift_out $DRIFT"; fi
GIFN=${GIFS:-10}; if [ "$PART" -ne 0 ]; then GIFN=0; fi     # GIFs from part 0 only
python -m avproj.closed_loop --policy $POLICY --files "${FILES:-data/womd/val/*}" --agents $AGENTS \
    --out $OUT --num_scenarios ${NSCEN:-200} --part $PART --num_parts $NPARTS $EXTRA \
    --poses_out results/poses/$(basename $RESDIR)/$(basename $OUT .csv).npz \
    --gif_dir results/gifs_$(basename $RESDIR)_${NAME}_${AGENTS} --gif_n $GIFN
