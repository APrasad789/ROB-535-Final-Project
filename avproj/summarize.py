"""Combine evaluation CSVs into one table with 95% confidence intervals.

  python -m avproj.summarize --csv results/*.csv --out results/summary.csv
File names must look like NAME_AGENTS.csv (e.g. random_log.csv).
"""
import argparse
import os

import pandas as pd
import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half, mid + half)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--out", default="results/summary.csv")
    args = ap.parse_args()
    import re
    frames = {}
    for path in args.csv:
        base = os.path.basename(path)
        if base.startswith("summary"):
            continue
        # results/NAME_AGENTS.csv or results/NAME_AGENTS_pK.csv (split evaluations)
        stem = re.sub(r"_p\d+$", "", base[:-4])
        frames.setdefault(stem, []).append(pd.read_csv(path))
    rows = []
    for stem, parts in frames.items():
        df = pd.concat(parts, ignore_index=True)
        policy = stem.rsplit("_", 1)[0]
        df["start"] = np.where((df.dlat == 0) & (df.dyaw == 0), "unperturbed", "perturbed")
        for start, g in list(df.groupby("start")) + [("all", df)]:
            n = len(g)
            row = {"policy": policy, "agents": g.agents.iloc[0], "starts": start, "rollouts": n}
            for m in ("collision", "offroad", "recovered"):
                k = int(g[m].sum())
                lo, hi = wilson(k, n)
                row[m] = round(k / n, 3)
                row[f"{m}_95ci"] = f"[{lo:.3f}, {hi:.3f}]"
            row["log_divergence_m"] = round(g.mean_log_divergence.mean(), 2)
            rows.append(row)
    out = pd.DataFrame(rows).sort_values(["agents", "starts", "policy"])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
