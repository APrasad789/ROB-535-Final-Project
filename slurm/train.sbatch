#!/bin/bash
# One 59-minute GPU chunk (jobs <= 1 hour use the course GPU reservation).
# The script resumes from runs/RULE/last.pt automatically.
# Env vars: RULE (required; trains on data/sets/RULE.npz), ENV (collision/off-road loss
# weight, default 1), SUFFIX (appended to the run folder runs/RULE<SUFFIX>, default none).
# Optional: EXTRA="--recovery_weight 0.5" adds training flags.
# Usage (repo root):  sbatch --export=RULE=random,ENV=1 slurm/train.sbatch
# A40s (spgpu) only: the gpu partition's V100s (sm_70) have no kernels in the CUDA 13
# PyTorch builds pip installs now ("CUDA error: no kernel image is available").
#SBATCH --job-name=train
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:59:00
#SBATCH --output=logs/%x_%j.out
source $HOME/miniforge3/bin/activate av
nvidia-smi
python -m avproj.train --set data/sets/${RULE}.npz --out runs/${RULE}${SUFFIX} \
    --val "data/samples/val/*.npz" --env_weight ${ENV:-1} --workers 4 --time_limit_min 55 ${EXTRA}
