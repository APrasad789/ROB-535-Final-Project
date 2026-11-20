"""Sanity check for the collision / off-road losses.

On clean samples the expert's own path should score low; the same path
shifted 3 m sideways should score clearly higher. Run:
  python -m avproj.check_losses --samples "data/samples/train/*.npz"
"""
import argparse
import glob

import numpy as np
import torch

from avproj.model import env_losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--n", type=int, default=256)
    args = ap.parse_args()
    d = np.load(sorted(glob.glob(args.samples))[0])
    idx = np.flatnonzero(d["kind"] == 0)[:args.n]
    target = torch.from_numpy(d["target"][idx])
    drivable = torch.from_numpy(d["drivable"][idx])
    occ = torch.from_numpy(d["occ"][idx])
    for name, shift in (("expert path", 0.0), ("shifted 3 m left", 3.0), ("shifted 6 m left", 6.0)):
        t = target.clone()
        t[..., 1] += shift
        off, col = env_losses(t, drivable, occ)
        print(f"{name:18s} off-road {off.item():.3f}   collision {col.item():.3f}")
    print("Expect the expert path to have the lowest off-road value.")


if __name__ == "__main__":
    main()
