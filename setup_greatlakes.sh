#!/bin/bash
# Run ONCE on Great Lakes from the repo root (~/final_project): bash setup_greatlakes.sh TEAMNAME
# Puts big files (Waymo data, samples, checkpoints) in the course scratch space
# and links them into the repo, so commands stay the same everywhere.
set -e
TEAM=${1:?usage: bash setup_greatlakes.sh TEAMNAME   (e.g. chauffeur)}
SCR=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class
DIR=$SCR/$TEAM
mkdir -p $DIR/data/womd/train $DIR/data/womd/val $DIR/runs logs
chmod -R g+rwX $DIR 2>/dev/null || true
for d in data runs; do
  if [ -e $d ] && [ ! -L $d ]; then echo "'$d' already exists as a real folder; move it into $DIR first"; exit 1; fi
  ln -sfn $DIR/$d $d
done
echo "data -> $DIR/data"
echo "runs -> $DIR/runs"
echo "Shared course datasets (check for Waymo Motion v1.3.1 before downloading):"
ls $SCR/shared_data 2>/dev/null || echo "  (shared_data not readable)"
