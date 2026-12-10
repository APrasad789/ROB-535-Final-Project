"""Compare RULES across training seeds (the test the report's claims should rest on).

  python -m avproj.seeds_table --agents idm --rules random clearance drift
  python -m avproj.seeds_table --agents log --rules none none_env1 random_env0 random
  python -m avproj.seeds_table --agents idm --rules random random_x24 --starts perturbed

A rule's runs are found as RESULTS/RULE_AGENTS[_pK].csv (seed 0, Ankur's naming) and
RESULTS/RULE_sN_AGENTS[_pK].csv (seed N), RESULTS = --results. Only rollouts shared by
every run are used.

Primary test of the report (pre-registered Nov 24, held-out scenarios 200+):
  python -m avproj.seeds_table --agents idm --rules random drift --starts perturbed \
      --results results/v2full --scenarios 200:

Why not paired.py? paired.py compares two specific trained MODELS on the same rollouts.
Two seeds of the same rule already differ "significantly" there (training noise), so a
single-seed paired test cannot tell whether one RULE beats another. Here the bootstrap
resamples BOTH the training seeds of each rule and the scenarios (7 starts of a scenario
stay together; scenarios are shared across rules, so the comparison stays paired).

Output 1, per rule and metric: rate for each seed, mean, min-max across seeds.
Output 2, per pair of rules (B - A): mean difference, 95% CI, bootstrap p-value, Holm-
  corrected p over the whole table, and the range of differences over all seed pairings.
  claim = yes only if both rules have >= --min_seeds seeds, p_holm < 0.05, the CI excludes 0
  AND every seed pairing has the same sign. Name ONE primary comparison in the report
  (planned: drift - random, recovered, IDM, --starts perturbed); the rest are secondary.
Rollouts missing from any run are dropped from every comparison; the script reports how many.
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


def find_runs(results, rule, agents):
    """{seed: DataFrame} for one rule. 'drift' matches drift_* and drift_sN_* but not
    drift_x24_*, so variants never leak into the base rule."""
    runs = {}
    for p in glob.glob(os.path.join(results, f"{rule}*_{agents}*.csv")):
        m = re.fullmatch(rf"{re.escape(rule)}(?:_s(\d+))?_{agents}(?:_p\d+)?\.csv", os.path.basename(p))
        if m:
            seed = int(m.group(1)) if m.group(1) else 0
            tag = "bare" if m.group(1) is None else "s"
            runs.setdefault(seed, {}).setdefault(tag, []).append(p)
    out = {}
    for seed, tags in sorted(runs.items()):
        if len(tags) > 1:
            print(f"warning: {rule} seed {seed} exists as both {rule} and {rule}_s{seed}; using {rule}_s{seed}")
        paths = tags.get("s", tags.get("bare"))
        df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        if df.duplicated(KEY).any():
            raise SystemExit(f"{rule} seed {seed}: duplicate rollouts (stale CSV next to split parts?)")
        out[seed] = df.set_index(KEY)[list(METRICS)]
    if not out:
        raise SystemExit(f"no CSVs for rule {rule} with agents {agents} in {results}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", required=True)
    ap.add_argument("--rules", nargs="+", required=True)
    ap.add_argument("--starts", default="all", choices=["all", "perturbed", "unperturbed"])
    ap.add_argument("--results", default="results/v2",
                    help="results/v2 (200 scenarios), results/v2full (all), results/v1 (old v1 metric)")
    ap.add_argument("--scenarios", default=None,
                    help="scenario range, e.g. 200: = only scenarios 200 and up (not looked at before Nov 24)")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--min_seeds", type=int, default=3, help="no claims for rules with fewer seeds")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    runs = {r: find_runs(args.results, r, args.agents) for r in args.rules}
    common = None
    for r in runs.values():
        for df in r.values():
            common = df.index if common is None else common.intersection(df.index)
    biggest = max(len(df) for r in runs.values() for df in r.values())
    for rule, by_seed in runs.items():
        for seed, df in by_seed.items():
            if len(df) < biggest:
                print(f"WARNING: {rule} seed {seed} has {len(df)} rollouts, others up to {biggest}: "
                      f"missing evaluation parts? Every comparison is cut to the shared rollouts.")
    if len(common) < biggest:
        print(f"WARNING: using {len(common)} shared rollouts out of up to {biggest}.")
    if args.starts != "all":
        unp = (common.get_level_values("dlat") == 0) & (common.get_level_values("dyaw") == 0)
        common = common[unp if args.starts == "unperturbed" else ~unp]
    common = common[scenario_filter(args.scenarios)(common.get_level_values("scenario"))]
    common = common.sort_values()
    scen = common.get_level_values("scenario").to_numpy()
    uniq, inv = np.unique(scen, return_inverse=True)
    n_scen = len(uniq)
    counts = np.bincount(inv, minlength=n_scen).astype(float)
    sizes = {r: len(v) for r, v in runs.items()}
    if min(sizes.values()) < args.min_seeds:
        print(f"NOTE: a rule has fewer than {args.min_seeds} seeds: its comparisons make no claims.")
    print(f"results={args.results} scenario range={args.scenarios or 'all'} "
          f"agents={args.agents} starts={args.starts} rollouts={len(common)} scenarios={n_scen} "
          f"seeds per rule: " + ", ".join(f"{r}={n}" for r, n in sizes.items()))

    # per-scenario event sums: rule -> metric -> array (n_seeds, n_scen)
    sums, seeds_of = {}, {}
    for r, by_seed in runs.items():
        seeds_of[r] = list(by_seed)
        sums[r] = {m: np.stack([np.bincount(inv, weights=by_seed[s].loc[common, m].to_numpy(float),
                                            minlength=n_scen) for s in by_seed]) for m in METRICS}

    rows1 = []
    for r in args.rules:
        for m in METRICS:
            rates = sums[r][m].sum(1) / counts.sum()
            rows1.append({"rule": r, "metric": m, "seeds": len(rates),
                          "per_seed": " ".join(f"s{s}={x:.3f}" for s, x in zip(seeds_of[r], rates)),
                          "mean": round(rates.mean(), 3),
                          "range": f"[{rates.min():.3f}, {rates.max():.3f}]"})
    t1 = pd.DataFrame(rows1)

    # bootstrap weights over scenarios (shared by all rules -> paired)
    w = np.stack([np.bincount(rng.integers(0, n_scen, n_scen), minlength=n_scen)
                  for _ in range(args.n_boot)]).astype(float)          # (n_boot, n_scen)
    tot = w @ counts                                                   # (n_boot,)
    boot_rates = {}
    for r in args.rules:
        k = len(seeds_of[r])
        pick = rng.integers(0, k, size=(args.n_boot, k))               # resample seeds
        boot_rates[r] = {}
        for m in METRICS:
            per_seed = (sums[r][m] @ w.T) / tot                        # (k, n_boot)
            boot_rates[r][m] = np.take_along_axis(per_seed.T, pick, 1).mean(1)

    rows2 = []
    for a, b in itertools.combinations(args.rules, 2):
        for m in METRICS:
            ra = sums[a][m].sum(1) / counts.sum()
            rb = sums[b][m].sum(1) / counts.sum()
            diff = rb.mean() - ra.mean()
            d = boot_rates[b][m] - boot_rates[a][m]
            lo, hi = np.percentile(d, [2.5, 97.5])
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            pair = (rb[None, :] - ra[:, None]).ravel()
            consistent = (pair > 0).all() or (pair < 0).all()
            rows2.append({"A": a, "B": b, "metric": m, "seeds_A": " ".join(map(str, seeds_of[a])),
                          "seeds_B": " ".join(map(str, seeds_of[b])), "rollouts": len(common),
                          "diff_B_minus_A": round(diff, 3),
                          "diff_95ci": f"[{lo:+.3f}, {hi:+.3f}]", "p_boot": p,
                          "seed_pair_range": f"[{pair.min():+.3f}, {pair.max():+.3f}]",
                          "_ok": (lo > 0 or hi < 0) and consistent,
                          "_seeds_ok": min(len(seeds_of[a]), len(seeds_of[b])) >= args.min_seeds})
    t2 = pd.DataFrame(rows2)
    pv = t2.p_boot.to_numpy(float)
    # Holm over every row of this table (all pairs x 3 metrics); same as paired.holm
    order, adj, run_max = np.argsort(pv), np.empty(len(pv)), 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, (len(pv) - rank) * pv[i]); adj[i] = min(1.0, run_max)
    t2["p_holm"] = adj
    t2["claim"] = np.where(~t2._seeds_ok, f"no: <{args.min_seeds} seeds",
                           np.where(t2._ok & (t2.p_holm < 0.05), "yes", ""))
    t2 = t2.drop(columns=["_ok", "_seeds_ok"])
    t2["p_boot"] = t2.p_boot.map(lambda x: f"{x:.2g}")
    t2["p_holm"] = t2.p_holm.map(lambda x: f"{x:.2g}")

    print("\nPer rule (rates over the shared rollouts):")
    print(t1.to_string(index=False))
    print("\nRule differences (B - A), bootstrap over seeds and scenarios:")
    print(t2.to_string(index=False))
    os.makedirs("results/tables", exist_ok=True)
    path = args.out or os.path.join("results/tables",
                                    f"seeds_{os.path.basename(args.results.rstrip('/'))}_{args.agents}_{args.starts}"
                                    f"{'_sc' + args.scenarios.replace(':', '-') if args.scenarios else ''}_{'-'.join(args.rules)}.csv")
    t2.assign(agents=args.agents, starts=args.starts).to_csv(path, index=False)
    t1.to_csv(path.replace(".csv", "_per_rule.csv"), index=False)
    print(f"\nsaved {path} and {path.replace('.csv', '_per_rule.csv')}")


if __name__ == "__main__":
    main()
