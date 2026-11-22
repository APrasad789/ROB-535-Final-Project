#!/bin/bash
# CPU job array: each task builds samples from a quarter of the files.
# Submit from the repo root:  sbatch slurm/build_samples.sbatch
# More files -> more parts (about 2 train files per part fits the 2-hour limit), e.g. 24 files:
#   sbatch --array=0-11 --export=ALL,NPARTS=12 slurm/build_samples.sbatch
#SBATCH --job-name=build_samples
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=7G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
source $HOME/miniforge3/bin/activate av
NP=${NPARTS:-4}
python -m avproj.build_dataset --files "data/womd/train/*" --out data/samples/train \
    --part $SLURM_ARRAY_TASK_ID --num_parts $NP
python -m avproj.build_dataset --files "data/womd/val/*" --out data/samples/val \
    --candidates 0 --part $SLURM_ARRAY_TASK_ID --num_parts $NP
