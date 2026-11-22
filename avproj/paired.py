"""Paired comparison of policies on the SAME rollouts (same scenario + same start).

  python -m avproj.paired --agents log --policies none random clearance drift
  python -m avproj.paired --agents idm --policies none random clearance drift

Reads results/POLICY_AGENTS.csv or results/POLICY_AGENTS_pK.csv.
For every pair (A, B) and metric it reports:
  diff      = rate(B) - rate(A)  (negative collision/offroad diff = B is better)
  95% CI    = cluster bootstrap over scenarios (the 7 starts of one scenario are correlated)
  p_mcnemar = exact McNemar test on discordant rollouts (b: A bad / B good, c: A good / B bad)
  p_holm    = Holm-corrected p over all comparisons in the table
Do NOT mix policies evaluated on different files (e.g. random_trainfiles): rows are
matched on (scenario, dlat, dyaw) and would silently pair different scenes.
"""
import argparse
import glob
import itertools
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import binomtest

KEY = ["scenario", "dlat", "dyaw"]
METRICS = ("collision", "offroad", "recovered")


def load(results, policy, agents):
    paths = [p for p in glob.glob(os.path.join(results, f"{policy}_{agents}*.csv"))
             if re.fullmatch(rf"{re.escape(policy)}_{agents}(_p\d+)?\.csv", os.path.basename(p))]
    if not paths:
        raise SystemExit(f"no CSVs for {policy}_{agents} in {results}")
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    dup = df.duplicated(KEY).sum()
    if dup:
        raise SystemExit(f"{policy}_{agents}: {dup} duplicate rollouts (stale CSV next to split parts?)")
    return df.set_index(KEY)[list(METRICS)]


def cluster_boot(a, b, scen, n_boot, rng):
    d = (b - a).astype(float)
    sums = pd.Series(d).groupby(scen).agg(["sum", "count"])
    s, c = sums["sum"].to_numpy(), sums["count"].to_numpy()
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    return np.percentile(boots, [2.5, 97.5])


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", required=True)
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--starts", default="all", choices=["all", "perturbed", "unperturbed"])
    ap.add_argument("--results", default="results")
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    data = {p: load(args.results, p, args.agents) for p in args.policies}
    common = None
    for df in data.values():
        common = df.index if common is None else common.intersection(df.index)
    for p, df in data.items():
        if len(df) != len(common):
            print(f"warning: {p} has {len(df)} rollouts, {len(common)} shared with all policies")
    if args.starts != "all":
        unpert = (common.get_level_values("dlat") == 0) & (common.get_level_values("dyaw") == 0)
        common = common[unpert if args.starts == "unperturbed" else ~unpert]
    scen = common.get_level_values("scenario").to_numpy()

    rows = []
    for pa, pb in itertools.combinations(args.policies, 2):
        A, B = data[pa].loc[common], data[pb].loc[common]
        for m in METRICS:
            a, b = A[m].to_numpy().astype(int), B[m].to_numpy().astype(int)
            n01 = int(((a == 1) & (b == 0)).sum())   # A had event, B did not
            n10 = int(((a == 0) & (b == 1)).sum())   # B had event, A did not
            p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
            lo, hi = cluster_boot(a, b, scen, args.n_boot, rng)
            rows.append({"A": pa, "B": pb, "metric": m, "n": len(a),
                         "rate_A": round(a.mean(), 3), "rate_B": round(b.mean(), 3),
                         "diff_B_minus_A": round(b.mean() - a.mean(), 3),
                         "diff_95ci": f"[{lo:+.3f}, {hi:+.3f}]",
                         "A_only": n01, "B_only": n10, "p_mcnemar": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p_mcnemar.to_numpy())
    out["sig"] = np.where(out.p_holm < 0.05, "*", "")
    out["p_mcnemar"] = out.p_mcnemar.map(lambda x: f"{x:.2g}")
    out["p_holm"] = out.p_holm.map(lambda x: f"{x:.2g}")
    print(f"agents={args.agents} starts={args.starts} shared rollouts={len(common)} "
          f"scenarios={len(np.unique(scen))}")
    print(out.to_string(index=False))
    path = args.out or os.path.join(args.results, f"paired_{args.agents}_{args.starts}.csv")
    out.to_csv(path, index=False)
    print(f"saved {path}")


if __name__ == "__main__":
    main()