# Selecting Recovery Perturbations for Imitation-Learned Driving

ROB 535 / NAVARCH 565 (Self-Driving Cars), University of Michigan, Fall 2026.
Team: Ankur Prasad, Mason Niu, Felix Tang, Angela Li.

Report: *link TBD* · Poster: *link TBD*

ChauffeurNet-style recovery training starts the ego car from a shifted or rotated pose and
trains the policy on a path back to the expert. ChauffeurNet samples these perturbations at
random. We ask whether *which* perturbations you train on matters when the budget is fixed.
From a pool of about 88k valid recovery examples (built from the Waymo Open Motion Dataset),
every rule trains on exactly 14,160. The examples are split into 18 bins (lateral offset ×
heading offset × straight/curve) and every rule takes the same quota from each bin, so rules
differ only in which examples they pick inside a bin:

| Rule | Picks within each bin |
|---|---|
| `none` | no recovery examples (plain behavior cloning) |
| `random` | uniformly at random (the ChauffeurNet baseline) |
| `clearance` | lowest clearance to other agents or the road edge |
| `drift` | offsets a trained policy actually reaches in closed loop |

The policy is a ResNet-18 on 128×128 top-down rasters that predicts 2 s of waypoints. It is
trained in PyTorch and evaluated closed-loop in Waymax, with the other cars either replaying
their logs or driving with IDM.

## Headline results

Every number below comes from [results/tables/final_numbers.csv](results/tables/final_numbers.csv)
(written by `avproj.final_numbers`). The rate is the share of perturbed-start rollouts that
recover (metric v2, defined below).

- **Recovery examples help, a lot.** On 200 validation scenarios with IDM traffic: none 10.7%
  (3 seeds), clearance 20.4% (3), random 23.7% (5), drift 25.6% (5). Every rule beats `none`
  by 10–15 pp, and that holds under both log-replay and IDM traffic. Under log replay the rates
  are none 10.2, clearance 19.9, random 21.9, drift 23.9.
- **Primary test (pre-registered): which examples you pick barely matters.** On 395 held-out
  scenarios (index 200+, IDM, 5 seeds each), drift recovers 25.8% vs random 24.3%:
  **drift − random = +1.45 pp, 95% CI [−0.94, +3.84], Holm p = 0.71**, not significant.
  Off-road −1.0 pp [−2.8, +0.8], collision +0.8 pp [−0.7, +2.4].
- Secondary (exploratory): drift − clearance = +5.2 pp (IDM, Holm p = 0.012).
- **Ablation** (IDM, recovered): none 10.7, none_long 12.8, none_env1 11.1, random_env0 24.5,
  random 23.7. The examples on their own beat the compute-matched baseline by
  +11.75 pp [+7.83, +15.86]. The collision/off-road losses showed no benefit on any metric.
- **Scaling** from 8 to 24 training files leaves the gap to `none` unchanged (random
  −1.17 pp [−5.15, +2.81], drift −0.21 pp [−3.97, +3.38]).
- 51.8% of candidate recovery labels pass the validity checks, at both 8 and 24 files.
  Drift selection converges after one round (38.5% overlap in round 2 vs 40.4% for a resample).

**Takeaway:** recovery examples roughly double the recovery rate, and which examples you pick
inside a size bin changes it by at most about 4 pp.

## Repository layout

```
avproj/                 Python package (run modules with python -m avproj.<module>)
  common.py             constants (raster geometry, 10 Hz timing, bins); CPU-only JAX/TF setup
  scene.py              WOMD loading through Waymax -> numpy dicts
  raster.py             10-channel top-down rasters in the ego frame
  perturb.py            perturbations, controller recovery labels, validity checks, clearance
  build_dataset.py      WOMD -> .npz sample shards (clean + perturbed candidates)
  select_sets.py        training sets per rule with equal per-bin quotas
  model.py              ResNet-18 policy, imitation loss, collision/off-road losses
  train.py              resumable, time-limited training
  closed_loop.py        Waymax closed-loop evaluation -> per-rollout CSV (+ drift logging)
  pathmetric.py         metric v2: recovery relative to the expert's path; route progress
  summarize.py          per-run rates with scenario-level bootstrap CIs
  paired.py             model-vs-model paired test (exact sign-flip, Holm)
  seeds_table.py        rule-vs-rule test across training seeds (bootstrap, Holm)
  contrast.py           intervals for weighted contrasts of rules (e.g. scaling gap change)
  final_numbers.py      the numbers of record -> results/tables/final_numbers*.csv
  figures.py            report and poster figures
  show_samples.py       picture grid of samples, for checking by eye
  check_losses.py       sanity check of the collision/off-road losses
slurm/                  Great Lakes job scripts (each has a usage header)
results/
  v2/                   metric v2, 200 validation scenarios, log + IDM traffic
  v2full/               metric v2, all ~595 validation scenarios (random/drift, IDM);
                        scenarios 200+ are the held-out primary test set
  tables/               analysis outputs, including final_numbers.csv
  v1/                   old metric v1 results (frozen, not used for any reported number)
setup_greatlakes.sh     one-time scratch-space setup
smoke_test.sh           end-to-end tiny run on Waymax's public sample file
```

Run naming: `RULE` is seed 0 and `RULE_sN` is seed N. Variants: `none_long` (none trained for
45 epochs instead of 30, the compute-matched baseline), `none_env1` (none plus the collision and
off-road losses), `random_env0` (random without those losses), and `*_x24` (24 training files).
Result files are named `RUN_AGENTS[_pK].csv`, where `_pK` marks one part of a split evaluation.

## Setup on Great Lakes

1. **Conda env.** The job scripts activate `$HOME/miniforge3/bin/activate av`, so use Miniforge
   with an env called `av`:
   ```bash
   conda create -y -n av python=3.11 && conda activate av
   pip install -r requirements.txt     # includes Waymax from github.com/waymo-research/waymax
   ```
   `requirements.lock` (exact versions, from `pip freeze` on Great Lakes) is not in the repo yet.
2. **Scratch space.** From the repo root (`~/final_project`), once:
   `bash setup_greatlakes.sh TEAMNAME`. This creates `data/` and `runs/` in the course scratch
   space and links them into the repo.
3. **Smoke test** (needs no Waymo login): `sbatch slurm/smoke.sbatch`, or `bash smoke_test.sh`.
   It must print `val ADE 7.228 m` and end with `ALL SMOKE TESTS PASSED`.

### Waymo Open Motion Dataset (v1.3.1, uncompressed tf_example)

The data is **not** included. You need a Google account registered with the
[Waymo Open Dataset](https://waymo.com/open/).

1. Install the Google Cloud CLI on Great Lakes and log in:
   ```bash
   cd ~
   curl -O https://dl.google.com/dl/cloudsdk/channels/rapid/downloads/google-cloud-cli-linux-x86_64.tar.gz
   tar -xf google-cloud-cli-linux-x86_64.tar.gz
   ./google-cloud-sdk/install.sh --quiet --path-update true
   source ~/.bashrc
   gcloud auth login --no-launch-browser
   gcloud auth application-default login --no-launch-browser
   ```
2. Check access (a 403 means the wrong Google account):
   ```bash
   gcloud storage ls -l gs://waymo_open_dataset_motion_v_1_3_1/uncompressed/tf_example/training/ | head -3
   ```
3. Download from the repo root, inside tmux (about 1.2 GB per file):
   ```bash
   B=gs://waymo_open_dataset_motion_v_1_3_1/uncompressed/tf_example
   # Main experiments: training shards 00000-00007 (8 files) -> data/womd/train/
   for i in $(seq 0 7); do gcloud storage cp $B/training/training_tfexample.tfrecord-$(printf %05d $i)-of-01000 data/womd/train/; done
   # Scaling experiment: shards 00008-00023 (16 more files) -> data/womd/train_extra/
   for i in $(seq 8 23); do gcloud storage cp $B/training/training_tfexample.tfrecord-$(printf %05d $i)-of-01000 data/womd/train_extra/; done
   # Validation: shards 00000-00001 (2 files) -> data/womd/val/
   for i in 0 1; do gcloud storage cp $B/validation/validation_tfexample.tfrecord-$(printf %05d $i)-of-00150 data/womd/val/; done
   ```
4. Lock down permissions (Waymo license): `chmod -R go-rwx data/`

Do not use the course `shared_data` folder for Waymo files.

## Reproducing the pipeline

All commands run from the repo root. GPU times are approximate.

| Stage | Command | Output | Compute |
|---|---|---|---|
| 1. Build samples | `sbatch slurm/build_samples.sbatch` (8 files, 4 parts). For the 16 extra files: `sbatch --array=0-7 --export=ALL,NPARTS=8,TRAIN_FILES="data/womd/train_extra/*",PREFIX=x,SKIP_VAL=1 slurm/build_samples.sbatch` | `data/samples/{train,val}/*.npz`, `label_stats_*.json` | CPU, ≤2 h per part |
| 2. Select training sets | `python -m avproj.select_sets --samples "data/samples/train/*.npz" --out data/sets --rules none random clearance` | `data/sets/RULE.npz` | CPU, minutes |
| 3. Train | `bash slurm/seeds.sh` (default: random, clearance, drift, seeds 1 2), e.g. `RULES="drift" SEEDS="3" bash slurm/seeds.sh`. One run directly: `sbatch --export=RULE=random,ENV=1 slurm/train.sbatch` (one 59-min chunk; resubmit to continue) | `runs/RUN/final.pt` | ~2 A40 GPU-hours per run (2 chunks; `none_long` 3) |
| 4. Drift measurement (for the drift rule) | `sbatch --export=ALL,POLICY=runs/random/final.pt,NAME=random_trainfiles,AGENTS=log,DRIFT=results/drift_random.npz,FILES="data/womd/train/*",GIFS=0 slurm/eval.sbatch`, then `python -m avproj.select_sets --samples "data/samples/train/*.npz" --out data/sets --rules drift --drift results/drift_random.npz` | `results/drift_random.npz`, `data/sets/drift.npz` | CPU, ≤3 h |
| 5. Closed-loop eval | `seeds.sh` submits these itself. For existing models: `MODELS="runs/none runs/random" bash slurm/reeval.sh` (200 scenarios, log + IDM); full set: `MODELS="runs/drift runs/drift_s1" AGENTS=idm NPARTS=6 NSCEN=1000 RESDIR=results/v2full bash slurm/reeval.sh` | `results/v2/*.csv`, `results/v2full/*.csv` | CPU, ≤3 h per part |
| 6. Analysis | see the next section | `results/tables/*.csv` | CPU, seconds to minutes |

Ablation variants use `seeds.sh` options, e.g.
`RULES="random" ENV=0 TAG=_env0 SEEDS="0 1 2" bash slurm/seeds.sh` and
`RULES="none" ENV=0 TAG=_long TRAIN_ARGS="--epochs 45" SEEDS="0 1 2" CHUNKS=3 bash slurm/seeds.sh`.
<!-- TODO(Ankur): exact commands used for the *_x24 sets and runs -->

## Reproducing the numbers without a GPU

The rollout CSVs are committed, so all statistics rerun from them with only numpy and pandas.
Bootstraps are seeded: `final_numbers.csv` and the `seeds_*` tables reproduce exactly.
(`summary_v2.csv` can differ in the third decimal of a few descriptive columns with older
pandas versions.)

```bash
# every number in the report and poster -> results/tables/final_numbers.csv (+ _descriptive.csv)
python -m avproj.final_numbers

# primary test: drift vs random across seeds, IDM, perturbed starts, held-out scenarios 200+
python -m avproj.seeds_table --agents idm --rules random drift --starts perturbed \
    --results results/v2full --scenarios 200:

# all four rules across seeds (200 scenarios)
python -m avproj.seeds_table --agents idm --rules none random clearance drift --starts perturbed

# one model vs another on identical rollouts; per-run rates with CIs
python -m avproj.paired --agents idm --policies none random clearance drift --starts perturbed
python -m avproj.summarize --csv results/v2/*.csv --out results/tables/summary_v2.csv
```

Statistics notes:
- The unit of analysis is the scenario, because its 7 starts are correlated. CIs use a cluster
  bootstrap over scenarios, and `paired.py` uses an exact scenario-level sign-flip test.
- Claims about rules (`seeds_table.py`, `contrast.py`) resample training seeds as well. A
  claim needs at least 3 seeds per rule, and Holm correction is applied within each table.
- The primary comparison (drift − random, recovered, IDM, perturbed starts, scenarios 200+,
  5 seeds) was fixed on Nov 24 before those scenarios were evaluated. Everything on scenarios
  0–199 is exploratory.

## Metrics

Each scenario is rolled out from 7 starts (lateral offset m, heading offset rad):
(0, 0), (±0.75, 0), (0, ±0.25), (0.75, −0.25), (−0.75, 0.25). Each rollout runs 6 s
(60 steps at 10 Hz).

- **collision**: the ego box overlaps another object at any step (Waymax `overlap`),
  including the start pose itself.
- **off-road**: the ego is off the road at any step (Waymax `is_offroad`, ego only),
  including the start pose.
- **recovered (v2)**: the ego gets within 0.5 m and 0.15 rad of the expert's logged *path*,
  stays there for 10 consecutive steps (1 s), finishes that hold within 5 s of the start, and
  has no collision or off-road. The path ignores timing, so being on the path but behind the
  expert counts. If the expert barely moves (path shorter than 1 m, `path_ok = 0`), the
  check falls back to the time-matched version below.
- **recovered_tangent (v1)**: the same thresholds measured against the expert's pose at the
  same timestep. Reported for reference only.
- **progress_ratio**: arc length the ego covered along the expert path divided by what the
  expert covered in the same time. Empty if the expert moved less than 1 m.
- **kinematic_infeasibility**: Waymax's per-step kinematic infeasibility metric, averaged over
  the rollout.

## Legacy files (kept on purpose)

- `slurm/train_chain.sh`: replaced by `slurm/seeds.sh`.
- `kaggle/train_cells.py`: early Kaggle training cells.
- `results/COMMANDS.md`: an unused run-log template.
- `results/v1/`: results under the old time-matched metric.

## Data and license

This project uses the Waymo Open Motion Dataset under the
[Waymo Dataset License Agreement for Non-Commercial Use](https://waymo.com/open/terms/). The repo
contains no Waymo data or anything derived per-frame from it: no TFRecords, sample shards,
rasters, poses, GIFs or model checkpoints (`.gitignore` excludes them). Only the aggregate
per-rollout metrics are committed. Registered users can rebuild everything else with the
pipeline above.

## Acknowledgements and references

Compute was provided by the University of Michigan Great Lakes cluster
(account `rob535_navarch565_f26_class`).

- M. Bansal, A. Krizhevsky, A. Ogale. *ChauffeurNet: Learning to Drive by Imitating the Best
  and Synthesizing the Worst.* RSS 2019.
- C. Gulino et al. *Waymax: An Accelerated, Data-Driven Simulator for Large-Scale Autonomous
  Driving Research.* NeurIPS 2023 Datasets and Benchmarks.
- S. Ettinger et al. *Large Scale Interactive Motion Forecasting for Autonomous Driving: The
  Waymo Open Motion Dataset.* ICCV 2021.
