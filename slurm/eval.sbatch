#!/bin/bash
# Closed-loop evaluation on CPU (Waymax runs on CPU; the small model is fine on CPU).
# Drift logging (on TRAINING files, not validation):
#   sbatch --export=ALL,POLICY=runs/random/final.pt,NAME=random_trainfiles,AGENTS=log,DRIFT=results/drift_random.npz,FILES="data/womd/train/*",GIFS=0 slurm/eval.sbatch
# Usage: sbatch --export=ALL,POLICY=runs/random/final.pt,NAME=random,AGENTS=log slurm/eval.sbatch
#SBATCH --job-name=eval
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
source $HOME/miniforge3/bin/activate av
EXTRA=""
if [ -n "$DRIFT" ]; then EXTRA="--drift_out $DRIFT"; fi
python -m avproj.closed_loop --policy $POLICY --files "${FILES:-data/womd/val/*}" --agents $AGENTS \
    --out results/${NAME}_${AGENTS}.csv --num_scenarios ${NSCEN:-200} $EXTRA \
    --gif_dir results/gifs_${NAME}_${AGENTS} --gif_n ${GIFS:-10}
