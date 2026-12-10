"""Train one policy on one training set. Safe to stop and restart at any time.

Inputs: a set file from select_sets and (optionally) validation shards (clean samples only).
Outputs in --out: last.pt (resumable checkpoint, written atomically), log.csv (per-epoch
losses and val ADE in m), and at the end final.pt (weights + args) and an empty DONE file.
After --time_limit_min it saves last.pt and exits with status 0; rerunning the same
command resumes. A resume with different settings is refused. On Great Lakes:
slurm/train.sbatch (one 59-min GPU chunk), chained by slurm/seeds.sh.

Example (one ~55-minute chunk; run the same command again to continue):
  python -m avproj.train --set data/sets/random.npz --out runs/random \
      --val "data/samples/val/*.npz" --time_limit_min 55
"""
import argparse
import csv
import glob
import math
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from avproj.common import EGO_PAST_CH
from avproj.model import Policy, env_losses, imitation_loss


class ShardStream(IterableDataset):
    """Streams samples shard by shard so RAM use stays small."""

    def __init__(self, files, rows_per_shard, shuffle, seed, past_dropout=0.0,
                 recovery_weight=1.0, mix=3):
        self.files, self.rows, self.mix = files, rows_per_shard, mix
        self.shuffle, self.seed, self.epoch = shuffle, seed, 0
        self.past_dropout, self.recovery_weight = past_dropout, recovery_weight

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng(self.seed + 1000 * self.epoch + wid)
        order = [i for i in range(len(self.files)) if self.rows.get(i) is not None]
        if self.shuffle:
            rng.shuffle(order)
        mine = order[wid::nw]
        group = self.mix if self.shuffle else 1
        for g in range(0, len(mine), group):
            # Load a few files at once and shuffle their samples together, so a batch
            # mixes many scenarios. Each array is decompressed ONCE per file (indexing
            # d["raster"][r] directly re-reads the whole array per sample and runs out
            # of memory).
            arrays, index = [], []
            for k, si in enumerate(mine[g:g + group]):
                with np.load(self.files[si]) as d:
                    arrays.append((d["raster"], d["target"], d["drivable"], d["occ"], d["kind"]))
                index += [(k, r) for r in self.rows[si]]
            if self.shuffle:
                rng.shuffle(index)
            for k, r in index:
                raster_all, target_all, drivable_all, occ_all, kind_all = arrays[k]
                raster = raster_all[r].copy()
                if self.past_dropout and rng.random() < self.past_dropout:
                    raster[EGO_PAST_CH] = 0          # past-motion dropout (ChauffeurNet)
                w = self.recovery_weight if kind_all[r] == 1 else 1.0
                yield (torch.from_numpy(raster), torch.from_numpy(target_all[r]),
                       torch.from_numpy(drivable_all[r]), torch.from_numpy(occ_all[r]),
                       torch.tensor(w, dtype=torch.float32))
            del arrays


def rows_from_set(set_file):
    """(shard paths, {shard index: [rows]}) from a select_sets .npz."""
    s = np.load(set_file)
    files = [str(f) for f in s["files"]]
    rows = {}
    for sh, r in zip(s["shard"], s["row"]):
        rows.setdefault(int(sh), []).append(int(r))
    return files, rows


def rows_all_clean(pattern):
    """Same format, with every clean (kind 0) sample of the matching shards."""
    files = sorted(glob.glob(pattern))
    rows = {}
    for i, f in enumerate(files):
        with np.load(f) as d:
            rows[i] = np.flatnonzero(d["kind"] == 0).tolist()
    return files, rows


@torch.no_grad()
def evaluate_ade(model, loader, device):
    """Average displacement error (m): L2 over the 20 waypoints, averaged per sample."""
    model.eval()
    err, n = 0.0, 0
    for raster, target, *_ in loader:
        pred = model(raster.to(device))
        err += (pred[..., :2] - target.to(device)[..., :2]).norm(dim=-1).mean(1).sum().item()
        n += len(raster)
    model.train()
    return err / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, help="data/sets/<rule>.npz")
    ap.add_argument("--out", required=True, help="run folder, e.g. runs/random")
    ap.add_argument("--val", help='glob of validation shards, e.g. "data/samples/val/*.npz"')
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--env_weight", type=float, default=1.0, help="0 = no collision/off-road loss")
    ap.add_argument("--past_dropout", type=float, default=0.5)
    ap.add_argument("--recovery_weight", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--time_limit_min", type=float, default=55.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    start = time.time()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "last.pt")
    if os.path.exists(os.path.join(args.out, "DONE")):
        print("Already finished. Delete the DONE file to train more.")
        return

    files, rows = rows_from_set(args.set)
    ds = ShardStream(files, rows, shuffle=True, seed=args.seed,
                     past_dropout=args.past_dropout, recovery_weight=args.recovery_weight)
    loader = DataLoader(ds, batch_size=args.batch, num_workers=args.workers)
    val_loader = None
    if args.val:
        vf, vr = rows_all_clean(args.val)
        if not vf or sum(len(v) for v in vr.values()) == 0:
            raise SystemExit(f"--val {args.val!r} matched no validation samples (an empty set would report ADE 0.0)")
        val_loader = DataLoader(ShardStream(vf, vr, shuffle=False, seed=0),
                                batch_size=args.batch, num_workers=args.workers)

    model = Policy().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    # Learning rate: short warmup, then cosine decay to ~0 by the last epoch, so the
    # final checkpoint is a settled model rather than wherever training happened to stop.
    n_samples = sum(len(v) for v in rows.values())
    total_steps = max(1, args.epochs * math.ceil(n_samples / args.batch))
    warmup = min(500, total_steps // 10)
    def lr_factor(i):
        if i < warmup:
            return (i + 1) / max(1, warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (i - warmup) / max(1, total_steps - warmup))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    epoch, step = 0, 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        # refuse to continue a run that was started with different settings
        keys = ("set", "env_weight", "seed", "epochs", "lr", "batch", "past_dropout", "recovery_weight")
        old = ck.get("args", {})
        diff = {k: (old.get(k), getattr(args, k)) for k in keys if k in old and old.get(k) != getattr(args, k)}
        if diff:
            raise SystemExit(f"{ckpt_path} was trained with different settings (saved, now): {diff}. "
                             f"Use a new --out folder.")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        epoch, step = ck["epoch"], ck["step"]
        if "sched" in ck:
            sched.load_state_dict(ck["sched"])
        print(f"Resumed from epoch {epoch}, step {step}")

    def save(ep):
        tmp = ckpt_path + ".tmp"   # write then rename, so a killed job never leaves a half-written file
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep, "step": step,
                    "args": vars(args)}, tmp)
        os.replace(tmp, ckpt_path)

    log_path = os.path.join(args.out, "log.csv")
    while epoch < args.epochs:
        ds.epoch = epoch
        totals, nb = np.zeros(3), 0
        for raster, target, drivable, occ, w in loader:
            raster, target = raster.to(device), target.to(device)
            with torch.autocast(device_type=device, enabled=(device == "cuda")):
                pred = model(raster)
            pred = pred.float()
            l_imit = imitation_loss(pred, target, w.to(device))
            l_off, l_col = env_losses(pred, drivable.to(device), occ.to(device))
            loss = l_imit + args.env_weight * (l_off + l_col)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            totals += [l_imit.item(), l_off.item(), l_col.item()]; nb += 1; step += 1
            if step % 100 == 0:
                print(f"epoch {epoch} step {step} lr {sched.get_last_lr()[0]:.2e} imit {totals[0]/nb:.3f} "
                      f"offroad {totals[1]/nb:.3f} collision {totals[2]/nb:.3f}", flush=True)
            if (time.time() - start) / 60 > args.time_limit_min:
                save(epoch)   # mid-epoch: the next run restarts this epoch
                print("Time limit reached. Checkpoint saved. Run the same command again to continue.")
                # exits 0 so a normal mid-run chunk doesn't show as FAILED. If the LAST chunk
                # ends unfinished, eval.sbatch refuses to start (no final.pt) and rerunning
                # seeds.sh resumes training and resubmits the missing evaluations.
                return
        epoch += 1
        ade = evaluate_ade(model, val_loader, device) if val_loader is not None else float("nan")
        save(epoch)
        new = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            wr = csv.writer(f)
            if new:
                wr.writerow(["epoch", "imitation", "offroad", "collision", "val_ADE_m"])
            wr.writerow([epoch, *(totals / max(nb, 1)).round(4), round(ade, 3)])
        print(f"== epoch {epoch} done, val ADE {ade:.3f} m", flush=True)

    torch.save({"model": model.state_dict(), "args": vars(args)}, os.path.join(args.out, "final.pt.tmp"))
    os.replace(os.path.join(args.out, "final.pt.tmp"), os.path.join(args.out, "final.pt"))
    open(os.path.join(args.out, "DONE"), "w").close()
    print("TRAINING COMPLETE")


if __name__ == "__main__":
    main()
