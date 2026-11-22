#!/bin/bash
# Runs smoke_test.sh as a small CPU job (keeps heavy work off the login node).
# Usage (repo root):  sbatch slurm/smoke.sbatch     then:  tail -f logs/smoke_<jobid>.out
#SBATCH --job-name=smoke
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
source $HOME/miniforge3/bin/activate av
bash smoke_test.sh
