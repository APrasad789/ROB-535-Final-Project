"""Build the training sets: which samples each rule trains on.

Every set contains ALL clean samples plus the same number of recovery
samples per (offset, heading, curvature) bin. Only WHICH candidates are
picked inside each bin differs between rules: random (uniform), clearance (lowest
clearance first) or drift (weighted by how often a trained policy reached that offset in
closed loop, from closed_loop --drift_out).

Output: OUT/<rule>.npz (shard, row, kind, files) for avproj.train, and OUT/quota.json.

Example:
  python -m avproj.select_sets --samples "data/samples/train/*.npz" \
      --out data/sets --rules none random clearance
  python -m avproj.select_sets --samples "data/samples/train/*.npz" \
      --out data/sets --rules drift --drift results/drift_random.npz
  Round 2 (drift measured on the drift policy), saved as data/sets/drift2.npz:
  python -m avproj.select_sets --samples "data/samples/train/*.npz" \
      --out data/sets --rules drift --drift results/drift_drift.npz --name drift2
"""
import argparse
import glob
import json
import os

import numpy as np

from avproj.common import DLAT_BINS, DYAW_BINS, MAX_DLAT, MAX_DYAW


def load_meta(files):
    """Per-sample metadata of every shard (no rasters), as one record array."""
    rows = []
    for si, f in enumerate(files):
        d = np.load(f)
        n = len(d["kind"])
        rows.append(np.rec.fromarrays(
            [np.full(n, si), np.arange(n), d["kind"], d["dlat"], d["dyaw"],
             d["curve"], d["bin"], d["clearance"]],
            names="shard,row,kind,dlat,dyaw,curve,bin,clearance"))
    return np.concatenate(rows)


def drift_density(drift_file):
    """2D histogram of (dlat, dyaw) the policy actually reached, per curvature bin.

    12 x 12 cells over the candidate range; drift beyond the range is clipped into
    the edge cells."""
    d = np.load(drift_file)
    edges_l = np.linspace(-MAX_DLAT, MAX_DLAT, 13)
    edges_y = np.linspace(-MAX_DYAW, MAX_DYAW, 13)
    hists = []
    for c in (0, 1):
        m = d["curve"] == c
        h, _, _ = np.histogram2d(np.clip(d["dlat"][m], -MAX_DLAT, MAX_DLAT),
                                 np.clip(d["dyaw"][m], -MAX_DYAW, MAX_DYAW),
                                 bins=[edges_l, edges_y])
        hists.append(h + 1e-3)          # tiny floor so every cell stays possible
    return hists, edges_l, edges_y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rules", nargs="+", default=["none", "random", "clearance"],
                    choices=["none", "random", "clearance", "drift"])
    ap.add_argument("--recovery_frac", type=float, default=0.5,
                    help="recovery samples per clean sample (same for every rule)")
    ap.add_argument("--drift", help="drift file from closed_loop.py (needed for rule=drift)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", help="output name instead of the rule name (one rule only)")
    args = ap.parse_args()
    if args.name and len(args.rules) != 1:
        raise SystemExit("--name works with exactly one rule")

    files = sorted(glob.glob(args.samples))
    meta = load_meta(files)
    clean = meta[meta["kind"] == 0]
    cand = meta[meta["kind"] == 1]
    total = int(round(args.recovery_frac * len(clean)))
    n_bins = int(cand["bin"].max()) + 1
    counts = np.bincount(cand["bin"], minlength=n_bins)
    quota = np.floor(total * counts / counts.sum()).astype(int)   # same for every rule
    print(f"{len(clean)} clean, {len(cand)} candidates, {quota.sum()} recovery per rule")
    os.makedirs(args.out, exist_ok=True)

    for rule in args.rules:
        # fresh RNG per rule: a rule's set doesn't depend on which rules ran before it
        rng = np.random.default_rng(args.seed)
        picked = []
        if rule != "none":
            if rule == "drift":
                hists, el, ey = drift_density(args.drift)
            for b in range(n_bins):
                pool = cand[cand["bin"] == b]
                q = min(quota[b], len(pool))
                if q == 0:
                    continue
                if rule == "random":
                    idx = rng.choice(len(pool), q, replace=False)
                elif rule == "clearance":
                    # shuffle first so ties (many candidates have clearance 0) are broken
                    # at random instead of always favoring the first sample files
                    perm = rng.permutation(len(pool))
                    idx = perm[np.argsort(pool["clearance"][perm], kind="stable")[:q]]
                else:  # drift
                    il = np.clip(np.digitize(pool["dlat"], el) - 1, 0, len(el) - 2)
                    iy = np.clip(np.digitize(pool["dyaw"], ey) - 1, 0, len(ey) - 2)
                    w = np.array([hists[c][i, j] for c, i, j in zip(pool["curve"], il, iy)])
                    idx = rng.choice(len(pool), q, replace=False, p=w / w.sum())
                picked.append(pool[idx])
        chosen = np.concatenate([clean] + picked)
        path = os.path.join(args.out, f"{args.name or rule}.npz")
        if args.name and os.path.exists(path):
            raise SystemExit(f"{path} exists; delete it first if you really want to rebuild")
        np.savez(path, shard=chosen["shard"], row=chosen["row"], kind=chosen["kind"],
                 files=np.array(files))
        print(f"{rule}: {len(chosen)} samples -> {path} "
              f"(mean clearance of recovery samples: "
              f"{np.mean(np.concatenate([p['clearance'] for p in picked])) if picked else float('nan'):.2f} m)")
    with open(os.path.join(args.out, "quota.json"), "w") as f:
        json.dump({"bins_dlat": DLAT_BINS, "bins_dyaw": DYAW_BINS,
                   "quota": quota.tolist()}, f, indent=1)


if __name__ == "__main__":
    main()