"""Compare RULES across training seeds (the test the report's claims should rest on).

  python -m avproj.seeds_table --agents idm --rules random clearance drift
  python -m avproj.seeds_table --agents log --rules none none_env1 random_env0 random
  python -m avproj.seeds_table --agents idm --rules random random_x24 --starts perturbed

A rule's runs are found as results/RULE_AGENTS[_pK].csv (seed 0, Ankur's naming) and
results/RULE_sN_AGENTS[_pK].csv (seed N). Only rollouts shared by every run are used.

Why not paired.py? paired.py compares two specific trained MODELS on the same rollouts.
Two seeds of the same rule already differ "significantly" there (training noise), so a
single-seed paired test cannot tell whether one RULE beats another. Here the bootstrap
resamples BOTH the training seeds of each rule and the scenarios (7 starts of a scenario
stay together; scenarios are shared across rules, so the comparison stays paired).

Output 1, per rule and metric: rate for each seed, mean, min-max across seeds.
Output 2, per pair of rules (B - A): mean difference, 95% CI, bootstrap p-value, and the
  range of differences over all seed pairings. With 3 seeds per rule the CI is coarse;
  claim a difference only if the CI excludes 0 AND the seed-pair range has one sign.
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


def find_runs(results, rule, agents):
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
    ap.add_argument("--results", default="results")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    runs = {r: find_runs(args.results, r, args.agents) for r in args.rules}
    common = None
    for r in runs.values():
        for df in r.values():
            common = df.index if common is None else common.intersection(df.index)
    if args.starts != "all":
        unp = (common.get_level_values("dlat") == 0) & (common.get_level_values("dyaw") == 0)
        common = common[unp if args.starts == "unperturbed" else ~unp]
    common = common.sort_values()
    scen = common.get_level_values("scenario").to_numpy()
    uniq, inv = np.unique(scen, return_inverse=True)
    n_scen = len(uniq)
    counts = np.bincount(inv, minlength=n_scen).astype(float)
    sizes = {r: len(v) for r, v in runs.items()}
    print(f"agents={args.agents} starts={args.starts} rollouts={len(common)} scenarios={n_scen} "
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
            rows2.append({"A": a, "B": b, "metric": m, "diff_B_minus_A": round(diff, 3),
                          "diff_95ci": f"[{lo:+.3f}, {hi:+.3f}]", "p_boot": f"{p:.2g}",
                          "seed_pair_range": f"[{pair.min():+.3f}, {pair.max():+.3f}]",
                          "claim": "yes" if (lo > 0 or hi < 0) and consistent else ""})
    t2 = pd.DataFrame(rows2)

    print("\nPer rule (rates over the shared rollouts):")
    print(t1.to_string(index=False))
    print("\nRule differences (B - A), bootstrap over seeds and scenarios:")
    print(t2.to_string(index=False))
    if min(sizes.values()) < 3:
        print("\nnote: a rule with fewer than 3 seeds gives a CI that ignores most training noise.")
    path = args.out or os.path.join(args.results, f"seeds_{args.agents}_{args.starts}.csv")
    t2.assign(agents=args.agents, starts=args.starts).to_csv(path, index=False)
    t1.to_csv(path.replace(".csv", "_per_rule.csv"), index=False)
    print(f"\nsaved {path} and {path.replace('.csv', '_per_rule.csv')}")


if __name__ == "__main__":
    main()
