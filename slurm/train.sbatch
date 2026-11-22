#!/bin/bash
# One 59-minute GPU chunk (jobs <= 1 hour use the course GPU reservation).
# The script resumes from runs/RULE/last.pt automatically.
# Optional: EXTRA="--recovery_weight 0.5" adds training flags.
# Usage (repo root):  sbatch --export=RULE=random,ENV=1 slurm/train.sbatch
#SBATCH --job-name=train
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=gpu,spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:59:00
#SBATCH --output=logs/%x_%j.out
source $HOME/miniforge3/bin/activate av
nvidia-smi
python -m avproj.train --set data/sets/${RULE}.npz --out runs/${RULE}${SUFFIX} \
    --val "data/samples/val/*.npz" --env_weight ${ENV:-1} --workers 4 --time_limit_min 55 ${EXTRA}
