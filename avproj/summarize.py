"""Combine evaluation CSVs into one table with scenario-level 95% confidence intervals.

  python -m avproj.summarize --csv results/v2/*.csv --out results/tables/summary_v2.csv

Input files must look like NAME_AGENTS.csv or NAME_AGENTS_pK.csv (split evaluations).
Files that aren't rollout CSVs (paired/seeds tables, summaries) are skipped. Training-file
diagnostics (*_trainfiles) are left out unless --include_diagnostics is given.
Intervals: percentile bootstrap over scenarios (a scenario's 7 starts are correlated, so
treating rollouts as independent gives intervals about half as wide as they should be).
A one-policy interval can't show that two policies differ: use paired.py / seeds_table.py.
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

KEY = ["scenario", "dlat", "dyaw"]
NEEDED = {"scenario", "dlat", "dyaw", "agents", "collision", "offroad", "recovered"}


def cluster_ci(values, scen, n_boot, rng):
    """95% percentile interval for the mean of values, resampling whole scenarios."""
    s = pd.Series(values.astype(float)).groupby(scen).agg(["sum", "count"])
    sm, ct = s["sum"].to_numpy(), s["count"].to_numpy()
    idx = rng.integers(0, len(sm), size=(n_boot, len(sm)))
    boots = sm[idx].sum(1) / ct[idx].sum(1)
    return np.percentile(boots, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--out", default="results/tables/summary.csv")
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--include_diagnostics", action="store_true")
    ap.add_argument("--scenarios", default=None, help="e.g. 200: = only scenarios 200 and up")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    files = {}
    for path in args.csv:
        base = os.path.basename(path)
        if not base.endswith(".csv"):
            continue
        df = pd.read_csv(path, nrows=1)
        if not NEEDED.issubset(df.columns):
            print(f"skipping {path} (not a rollout CSV)")
            continue
        m = re.fullmatch(r"(.+)_(log|idm)(?:_p(\d+))?\.csv", base)
        if not m:
            print(f"skipping {path} (name is not NAME_AGENTS[_pK].csv)")
            continue
        name, agents, part = m.group(1), m.group(2), m.group(3)
        if name.endswith("_trainfiles") and not args.include_diagnostics:
            print(f"skipping {path} (training-file diagnostic)")
            continue
        files.setdefault((name, agents), {"whole": [], "parts": []})["parts" if part else "whole"].append(path)

    rows = []
    for (name, agents), f in sorted(files.items()):
        if f["whole"] and f["parts"]:
            raise SystemExit(f"{name}_{agents}: both a whole CSV and split parts exist; "
                             f"delete one set (they would be counted twice)")
        df = pd.concat([pd.read_csv(p) for p in f["whole"] + f["parts"]], ignore_index=True)
        if df.duplicated(KEY).any():
            raise SystemExit(f"{name}_{agents}: {int(df.duplicated(KEY).sum())} duplicate rollouts")
        if args.scenarios:
            lo, hi = (args.scenarios.split(":") + [""])[:2]
            df = df[(df.scenario >= (int(lo) if lo else -1)) & (df.scenario < (int(hi) if hi else 10**9))]
        df["start"] = np.where((df.dlat == 0) & (df.dyaw == 0), "unperturbed", "perturbed")
        for start, g in list(df.groupby("start")) + [("all", df)]:
            scen = g.scenario.to_numpy()
            row = {"policy": name, "agents": agents, "starts": start, "rollouts": len(g),
                   "scenarios": len(np.unique(scen))}
            for m in ("collision", "offroad", "recovered"):
                lo, hi = cluster_ci(g[m].to_numpy(), scen, args.n_boot, rng)
                row[m] = round(g[m].mean(), 3)
                row[f"{m}_95ci"] = f"[{lo:.3f}, {hi:.3f}]"
            row["log_divergence_m"] = round(g.mean_log_divergence.mean(), 2)
            if "kinematic_infeasibility" in g:
                row["kinematic_infeasibility"] = round(g.kinematic_infeasibility.mean(), 3)
            if "progress_ratio" in g:
                row["progress_ratio"] = round(pd.to_numeric(g.progress_ratio, errors="coerce").mean(), 3)
            if "recovered_tangent" in g:
                row["recovered_tangent_v1"] = round(g.recovered_tangent.mean(), 3)
            if "start_collision" in g:
                row["start_collision"] = round(g.start_collision.mean(), 3)
            rows.append(row)
    out = pd.DataFrame(rows).sort_values(["agents", "starts", "policy"])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
