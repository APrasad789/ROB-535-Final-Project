#!/bin/bash
# CPU job array: each task builds samples from a quarter of the files.
# Submit from the repo root:  sbatch slurm/build_samples.sbatch
# More files -> more parts (about 2 train files per part fits the 2-hour limit), e.g. 24 files:
#   sbatch --array=0-11 --export=ALL,NPARTS=12 slurm/build_samples.sbatch
# A failed build fails the job. A part that already has shards is refused; delete them to rebuild it.
#SBATCH --job-name=build_samples
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=7G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
source $HOME/miniforge3/bin/activate av
set -e   # a failed build fails the job (parts without a validation file still exit 0)
NP=${NPARTS:-4}; P=$SLURM_ARRAY_TASK_ID
for d in data/samples/train data/samples/val; do   # never mix a rebuild with an earlier run's shards
  if ls $d/part${P}_*.npz > /dev/null 2>&1; then
    echo "$d already has shards for part $P. To rebuild this part, delete them first:"
    echo "  rm -f $d/part${P}_*.npz $d/label_stats_part${P}.json"
    exit 1
  fi
done
python -m avproj.build_dataset --files "data/womd/train/*" --out data/samples/train \
    --part $P --num_parts $NP
python -m avproj.build_dataset --files "data/womd/val/*" --out data/samples/val \
    --candidates 0 --part $P --num_parts $NP
