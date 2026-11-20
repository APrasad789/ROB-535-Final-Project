# final_project: selecting recovery perturbations for imitation-learned driving

Starter code for the self-driving final project (repo: final_project; Python package: avproj). Full step-by-step instructions
are in the team build guide (shared doc). Quick start:

    conda create -y -n av python=3.11 && conda activate av
    pip install -r requirements.txt
    bash smoke_test.sh            # must print ALL SMOKE TESTS PASSED

Pipeline (each step is `python -m avproj.<module> --help` for options):

| Step | Module | Runs on |
|---|---|---|
| Waymo files -> samples (.npz) | build_dataset | CPU |
| Look at samples | show_samples | CPU |
| Check collision/off-road losses | check_losses | CPU |
| Pick training sets (none/random/clearance/drift) | select_sets | CPU |
| Train (resumable, time-limited chunks) | train | GPU |
| Closed-loop evaluation + drift logging + GIFs | closed_loop | CPU |
| Results table with 95% intervals | summarize | CPU |

Great Lakes job scripts are in `slurm/`; Kaggle notebook cells in `kaggle/`.
Never commit anything under `data/` or `runs/` (Waymo license; size).
