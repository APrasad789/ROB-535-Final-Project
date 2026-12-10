# Legacy, kept for reference. The final runs were trained with slurm/ on Great Lakes.
# OWNER below is a placeholder.
# ===== Kaggle training notebook. Paste each block into its own cell. =====
# Settings panel: Accelerator = GPU P100 (or T4 x2), Internet = On,
# Input = your private "avproj-samples" dataset, Add-ons > Secrets = GITHUB_TOKEN.

# --- Cell 1: get the code
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
!git clone -q https://{token}@github.com/OWNER/final_project.git /kaggle/working/final_project
%cd /kaggle/working/final_project
!pip install -q "git+https://github.com/waymo-research/waymax.git@main#egg=waymo-waymax" opencv-python-headless

# --- Cell 2: settings (edit these two lines)
RULE = "random"          # none | random | clearance | drift
ENV_WEIGHT = 1           # 0 for the plain BC baseline
SAMPLES = "/kaggle/input/avproj-samples"   # check the exact folder name in the Input panel

# --- Cell 3: (only when continuing a run) copy the previous checkpoint
# Add the PREVIOUS version's output as an input first, then uncomment:
# !mkdir -p runs && cp -r /kaggle/input/PREVIOUS-NOTEBOOK-OUTPUT/final_project/runs/{RULE} runs/

# --- Cell 4: build the training set and train (up to ~11.5 h per session)
extra = "--drift results/drift_random.npz" if RULE == "drift" else ""
!python -m avproj.select_sets --samples "{SAMPLES}/train/*.npz" --out data/sets --rules {RULE} {extra}
!python -m avproj.train --set data/sets/{RULE}.npz --out runs/{RULE} --val "{SAMPLES}/val/*.npz" \
    --env_weight {ENV_WEIGHT} --workers 4 --time_limit_min 690
!ls -la runs/{RULE}
