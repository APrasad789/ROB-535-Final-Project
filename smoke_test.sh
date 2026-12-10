#!/bin/bash
# End-to-end check on Waymax's small public sample file (no Waymo login needed).
# Takes ~5-10 minutes on a laptop CPU. Run from the repo root:  bash smoke_test.sh
# (or as a CPU job: sbatch slurm/smoke.sbatch). Expected: the train step prints
# "val ADE 7.228 m" and the script ends with ALL SMOKE TESTS PASSED.
set -e
export AVPROJ_PATH_SHAPE=30,200          # the sample file uses 30x200 route paths
mkdir -p smoke/womd
if [ ! -f smoke/womd/sample.tfrecord ]; then
  git clone --depth 1 -q https://github.com/waymo-research/waymax.git smoke/waymax_src
  cp smoke/waymax_src/waymax/dataloader/testdata/tfrecord_with_routes smoke/womd/sample.tfrecord
fi
echo "== 1/5 build samples"
python -m avproj.build_dataset --files "smoke/womd/*" --out smoke/samples --max_scenarios 4 --shard_size 200
echo "== 2/5 select training sets"
python -m avproj.select_sets --samples "smoke/samples/*.npz" --out smoke/sets --rules none random clearance
echo "== 3/5 train (1 epoch, tiny)"
python -m avproj.train --set smoke/sets/random.npz --out smoke/runs/random --val "smoke/samples/*.npz" \
    --epochs 1 --batch 16 --workers 0
echo "== 4/5 closed loop with the trained model (+ drift logging)"
python -m avproj.closed_loop --policy smoke/runs/random/final.pt --files "smoke/womd/*" --agents log \
    --out smoke/results/random_log.csv --num_scenarios 1 --steps 20 --drift_out smoke/results/drift.npz --poses_out smoke/results/poses_random.npz
echo "== 5/5 drift rule + IDM agents"
python -m avproj.select_sets --samples "smoke/samples/*.npz" --out smoke/sets --rules drift --drift smoke/results/drift.npz
python -m avproj.closed_loop --policy constvel --files "smoke/womd/*" --agents idm \
    --out smoke/results/constvel_idm.csv --num_scenarios 1 --steps 20 --poses_out smoke/results/poses_constvel.npz
echo "ALL SMOKE TESTS PASSED"
