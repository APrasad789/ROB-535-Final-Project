"""Paired comparison of policies on the SAME rollouts (same scenario + same start).

  python -m avproj.paired --agents log --policies none random clearance drift
  python -m avproj.paired --agents idm --policies none random clearance drift

Reads RESULTS/POLICY_AGENTS.csv or RESULTS/POLICY_AGENTS_pK.csv, RESULTS = --results
(default results/v2, metric v2; results/v2full = all scenarios; results/v1 = old v1 metric).
Use --scenarios 200: for scenarios not looked at before Nov 24.
For every pair (A, B) and metric it reports:
  diff      = rate(B) - rate(A)  (negative collision/offroad diff = B is better)
  95% CI    = cluster bootstrap over scenarios (the 7 starts of one scenario are correlated)
  p_scen    = exact scenario-level sign-flip test: under "no difference", swapping the two
              policies' outcomes for a WHOLE scenario (all 7 starts together) is equally
              likely; every one of the 2^n swaps is counted exactly. (Rollout-level McNemar
              treats the 7 starts as independent and overstates significance.)
  p_holm    = Holm-corrected p_scen over all comparisons in the table
  A_only / B_only = rollouts where only A / only B had the event (descriptive)
This compares two specific trained MODELS. For claims about RULES across training
seeds use avproj.seeds_table.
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

KEY = ["scenario", "dlat", "dyaw"]
METRICS = ("collision", "offroad", "recovered")


def scenario_filter(spec):
    """'200:' -> scenarios >= 200; ':200' -> < 200; '200:400' -> 200..399; None -> all."""
    if not spec:
        return lambda s: np.ones(len(s), bool)
    lo, hi = (spec.split(":") + [""])[:2]
    lo = int(lo) if lo else -1; hi = int(hi) if hi else 10**9
    return lambda s: (np.asarray(s) >= lo) & (np.asarray(s) < hi)


def load(results, policy, agents):
    """One model's rollouts (whole CSV or its _pK parts), indexed by (scenario, dlat, dyaw)."""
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
    """95% percentile interval for mean(b - a), resampling whole scenarios."""
    d = (b - a).astype(float)
    sums = pd.Series(d).groupby(scen).agg(["sum", "count"])
    s, c = sums["sum"].to_numpy(), sums["count"].to_numpy()
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    return np.percentile(boots, [2.5, 97.5])


def scenario_flip_p(a, b, scen):
    """Exact two-sided sign-flip test on per-scenario sums of (b - a)."""
    d = pd.Series(b.astype(int) - a.astype(int)).groupby(scen).sum().to_numpy()
    d = np.abs(d[d != 0]).astype(int)
    if len(d) == 0:
        return 1.0
    off = int(d.sum())
    dist = np.zeros(2 * off + 1); dist[off] = 1.0
    for k in d:                           # convolve with 0.5 at -k and 0.5 at +k
        new = np.zeros_like(dist)
        new[: len(dist) - k] += 0.5 * dist[k:]
        new[k:] += 0.5 * dist[: len(dist) - k]
        dist = new
    obs = abs(int((b.astype(int) - a.astype(int)).sum()))
    vals = np.arange(-off, off + 1)
    return float(min(1.0, dist[np.abs(vals) >= obs].sum()))


def holm(p):
    """Holm step-down adjusted p-values (same order as the input)."""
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
    ap.add_argument("--results", default="results/v2",
                    help="results/v2 (200 scenarios), results/v2full (all), results/v1 (old v1 metric)")
    ap.add_argument("--scenarios", default=None,
                    help="scenario range, e.g. 200: = only scenarios 200 and up (not looked at before Nov 24)")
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
    common = common[scenario_filter(args.scenarios)(common.get_level_values("scenario"))]
    scen = common.get_level_values("scenario").to_numpy()

    rows = []
    for pa, pb in itertools.combinations(args.policies, 2):
        A, B = data[pa].loc[common], data[pb].loc[common]
        for m in METRICS:
            a, b = A[m].to_numpy().astype(int), B[m].to_numpy().astype(int)
            n01 = int(((a == 1) & (b == 0)).sum())   # A had event, B did not
            n10 = int(((a == 0) & (b == 1)).sum())   # B had event, A did not
            p = scenario_flip_p(a, b, scen)
            lo, hi = cluster_boot(a, b, scen, args.n_boot, rng)
            rows.append({"A": pa, "B": pb, "metric": m, "n": len(a),
                         "rate_A": round(a.mean(), 3), "rate_B": round(b.mean(), 3),
                         "diff_B_minus_A": round(b.mean() - a.mean(), 3),
                         "diff_95ci": f"[{lo:+.3f}, {hi:+.3f}]",
                         "A_only": n01, "B_only": n10, "p_scen": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p_scen.to_numpy())
    out["sig"] = np.where(out.p_holm < 0.05, "*", "")
    out["p_scen"] = out.p_scen.map(lambda x: f"{x:.2g}")
    out["p_holm"] = out.p_holm.map(lambda x: f"{x:.2g}")
    print(f"results={args.results} scenarios={args.scenarios or 'all'} agents={args.agents} starts={args.starts} shared rollouts={len(common)} "
          f"scenarios={len(np.unique(scen))}")
    print(out.to_string(index=False))
    os.makedirs("results/tables", exist_ok=True)
    path = args.out or os.path.join("results/tables",
                                    f"paired_{os.path.basename(args.results.rstrip('/'))}_{args.agents}_{args.starts}"
                                    f"{'_sc' + args.scenarios.replace(':', '-') if args.scenarios else ''}_{'-'.join(args.policies)}.csv")
    out.to_csv(path, index=False)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
