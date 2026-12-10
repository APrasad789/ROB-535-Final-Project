#!/bin/bash
# CPU job array: each task builds samples from 1/NPARTS of the files.
# Submit from the repo root:  sbatch slurm/build_samples.sbatch           (8 files, 4 parts)
# More files -> more parts (about 2 train files per part fits the 2-hour limit), e.g.:
#   sbatch --array=0-7 --export=ALL,NPARTS=8,TRAIN_FILES="data/womd/train_extra/*",PREFIX=x,SKIP_VAL=1 slurm/build_samples.sbatch
# Options (default): NPARTS (4, must match --array), TRAIN_FILES (data/womd/train/*),
#   TRAIN_OUT (data/samples/train), PREFIX (part; shard name prefix), SKIP_VAL=1 (don't build
#   validation; validation goes to data/samples/val with no perturbed candidates)
#SBATCH --job-name=build_samples
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=7G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail      # (no -u: conda activate reads unset variables)
source $HOME/miniforge3/bin/activate av
NP=${NPARTS:-4}
python -m avproj.build_dataset --files "${TRAIN_FILES:-data/womd/train/*}" --out ${TRAIN_OUT:-data/samples/train} \
    --prefix ${PREFIX:-part} --part $SLURM_ARRAY_TASK_ID --num_parts $NP
if [ -z "${SKIP_VAL:-}" ]; then
  python -m avproj.build_dataset --files "data/womd/val/*" --out data/samples/val \
      --candidates 0 --prefix ${PREFIX:-part} --part $SLURM_ARRAY_TASK_ID --num_parts $NP
fi
echo "BUILD PART $SLURM_ARRAY_TASK_ID OK"
