"""Turn WOMD scenarios into training samples (.npz shards).

For every kept time step we save one CLEAN sample (expert pose) and up to
`--candidates` PERTURBED candidates. Each candidate's recovery label is driven
by a kinematic bicycle model under pure pursuit (perturb.controller_recovery)
and kept only if it passes perturb.check_label. Rejection counts are printed
and saved to label_stats_part*.json. The selection rules later choose which
candidates go into each training set, so this runs only once.

Output: OUT/<prefix><part>_NNNN.npz shards (raster, target, drivable, occ, kind 0/1,
dlat m, dyaw rad, curve, bin, clearance m, scenario, t) plus label_stats_<prefix><part>.json.
Shards are written to .tmp and renamed, so a killed job never leaves a half shard.
On Great Lakes this runs as a job array: slurm/build_samples.sbatch.

Example:
  python -m avproj.build_dataset --files "data/womd/train/*" \
      --out data/samples/train --max_scenarios 2000
"""
import argparse
import glob
import json
import os
import time
from collections import Counter

import numpy as np

from avproj import common
from avproj.common import FIRST_T, HORIZON, KEY_STEPS, MAX_DLAT, MAX_DYAW
from avproj.perturb import (bin_index, check_label, clearance, controller_recovery,
                            curvature_bin, ego_trail, footprint_mask_stats,
                            is_feasible, perturbed_pose, recovery_target)
from avproj.raster import drivable_mask, occupancy_masks, render
from avproj.scene import iterate_states, to_numpy_scene


def make_sample(scene, t, pose, target):
    """Raster, target and the masks the env losses need, all in the frame of `pose`."""
    raster = render(scene, t, pose, ego_trail(scene, t, pose))
    return {
        "raster": raster,
        "target": target,
        "drivable": drivable_mask(raster),
        "occ": occupancy_masks(scene, t, pose, KEY_STEPS),
    }


def clean_sample(scene, t):
    """The expert's own future from the logged pose (no perturbation)."""
    pose = perturbed_pose(scene, t, 0.0, 0.0)
    target = recovery_target(scene, t, pose)
    if target is None or not is_feasible(target):
        return None, pose
    return make_sample(scene, t, pose, target), pose


def recovery_sample(scene, t, pose, expert_off, expert_hit):
    """Controller-generated recovery label + validity checks.
    Returns (sample, None) if valid, else (None, reason)."""
    target, info = controller_recovery(scene, t, pose)
    if target is None:
        return None, info
    s = make_sample(scene, t, pose, target)
    off, hit = footprint_mask_stats(target, s["drivable"], s["occ"], KEY_STEPS)
    reason = check_label(info, off, hit, expert_off, expert_hit)
    return (None, reason) if reason else (s, None)


class ShardWriter:
    """Buffers sample dicts and writes them out shard_size at a time."""

    def __init__(self, out_dir, shard_size, prefix):
        self.out_dir, self.shard_size, self.prefix = out_dir, shard_size, prefix
        self.buf, self.n_shards = [], 0
        os.makedirs(out_dir, exist_ok=True)

    def add(self, rec):
        self.buf.append(rec)
        if len(self.buf) >= self.shard_size:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        keys = self.buf[0].keys()
        arrays = {k: np.stack([np.asarray(r[k]) for r in self.buf]) for k in keys}
        path = os.path.join(self.out_dir, f"{self.prefix}_{self.n_shards:04d}.npz")
        tmp = path + ".tmp"   # write then rename: a killed job never leaves a partial .npz
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **arrays)
        os.replace(tmp, path)
        print(f"wrote {path} ({len(self.buf)} samples)", flush=True)
        self.buf, self.n_shards = [], self.n_shards + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True, help='glob, e.g. "data/womd/train/*"')
    ap.add_argument("--out", required=True)
    ap.add_argument("--candidates", type=int, default=6)
    ap.add_argument("--stride", type=int, default=5, help="steps between samples")
    ap.add_argument("--max_scenarios", type=int, default=10**9)
    ap.add_argument("--min_speed", type=float, default=1.0, help="skip near-stationary steps (m/s)")
    ap.add_argument("--shard_size", type=int, default=2000)
    ap.add_argument("--part", type=int, default=0, help="this job's index (split work)")
    ap.add_argument("--num_parts", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="part", help="shard file prefix (use a new one when adding files to an existing pool)")
    args = ap.parse_args()

    files = sorted(glob.glob(args.files))[args.part::args.num_parts]
    print(f"{len(files)} files for part {args.part}/{args.num_parts}")
    rng = np.random.default_rng(args.seed + args.part)    # perturbation draws only
    prefix = f"{args.prefix}{args.part}"
    stale = glob.glob(os.path.join(args.out, f"{prefix}_*.npz")) + \
        glob.glob(os.path.join(args.out, f"label_stats_{prefix}.json"))
    for f in stale:            # a rerun of this part replaces its old shards instead of mixing with them
        os.remove(f)
    if stale:
        print(f"removed {len(stale)} old files of part {prefix}")
    writer = ShardWriter(args.out, args.shard_size, prefix=prefix)
    n_scen, n_clean, n_cand, t0 = 0, 0, 0, time.time()
    rejected, tried_per_bin, kept_per_bin = Counter(), Counter(), Counter()

    for state in iterate_states(files):
        if n_scen >= args.max_scenarios:
            break
        scene = to_numpy_scene(state)
        sdc = scene["sdc"]
        scen_id = args.part * 10**6 + n_scen
        for t in range(FIRST_T, scene["x"].shape[1] - HORIZON - 1, args.stride):
            if not scene["valid"][sdc, t]:
                continue
            if np.hypot(scene["vel_x"][sdc, t], scene["vel_y"][sdc, t]) < args.min_speed:
                continue
            curve = curvature_bin(scene, t)
            clean, log_pose = clean_sample(scene, t)
            if clean is None:
                continue
            expert_off, expert_hit = footprint_mask_stats(
                clean["target"], clean["drivable"], clean["occ"], KEY_STEPS)
            clean.update(kind=0, dlat=0.0, dyaw=0.0, curve=curve, bin=-1,
                         clearance=clearance(scene, t, log_pose), scenario=scen_id, t=t)
            writer.add(clean)
            n_clean += 1
            for _ in range(args.candidates):
                dlat = rng.uniform(-MAX_DLAT, MAX_DLAT)
                dyaw = rng.uniform(-MAX_DYAW, MAX_DYAW)
                pose = perturbed_pose(scene, t, dlat, dyaw)
                b = bin_index(dlat, dyaw, curve)
                tried_per_bin[b] += 1
                cand, reason = recovery_sample(scene, t, pose, expert_off, expert_hit)
                if cand is None:
                    rejected[reason] += 1
                    continue
                kept_per_bin[b] += 1
                cand.update(kind=1, dlat=dlat, dyaw=dyaw, curve=curve, bin=b,
                            clearance=clearance(scene, t, pose), scenario=scen_id, t=t)
                writer.add(cand)
                n_cand += 1
        n_scen += 1
        if n_scen % 20 == 0:
            print(f"{n_scen} scenarios, {n_clean} clean, {n_cand} candidates, "
                  f"{time.time() - t0:.0f}s", flush=True)
    writer.flush()
    print(f"DONE: {n_scen} scenarios, {n_clean} clean, {n_cand} candidates")
    tried = sum(tried_per_bin.values())
    if tried:
        print(f"Recovery labels: kept {n_cand}/{tried} ({100 * n_cand / tried:.0f}%). "
              f"Rejected: " + ", ".join(f"{k} {v}" for k, v in rejected.most_common()))
        stats = {"tried": tried, "kept": n_cand, "rejected": dict(rejected),
                 "kept_fraction_per_bin": {int(b): round(kept_per_bin[b] / n, 3)
                                           for b, n in sorted(tried_per_bin.items())}}
        path = os.path.join(args.out, f"label_stats_{prefix}.json")
        with open(path, "w") as f:
            json.dump(stats, f, indent=1)
        print(f"label stats -> {path}")


if __name__ == "__main__":
    main()
