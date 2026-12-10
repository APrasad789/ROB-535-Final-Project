"""Interval for a contrast of RULES, e.g. the change in a gap between two conditions.

  python -m avproj.contrast --agents idm --starts perturbed \
      --terms random_x24:+1 none_x24:-1 random:-1 none:+1
  = (random_x24 - none_x24) - (random - none): does 3x data change the recovery-training gain?

Each term is RULE:WEIGHT. A rule's runs are found exactly as in seeds_table (RULE = seed 0,
RULE_sN = seed N) in --results (default results/v2). The estimate is sum(weight * mean rate
over the rule's seeds). The 95% interval is a bootstrap that resamples each rule's training
seeds and the shared scenarios (the 7 starts of a scenario stay together), so it includes
both training noise and scenario noise. Only rollouts shared by every run are used.
"""
import argparse

import numpy as np

from avproj.seeds_table import METRICS, find_runs, scenario_filter

_RUNS = {}


def load_runs(results, rule, agents):
    """seeds_table.find_runs, cached: final_numbers asks for the same rules many times."""
    key = (results, rule, agents)
    if key not in _RUNS:
        _RUNS[key] = find_runs(results, rule, agents)
    return _RUNS[key]


def compute(terms, agents, results="results/v2", starts="all", scenarios=None,
            n_boot=10000, seed=0, metrics=METRICS):
    """terms: list of (rule, weight). Returns (info, {metric: (est, lo, hi, p)}).

    est is in rate units (0.0145 = +1.45 pp). p is the two-sided bootstrap p-value,
    not Holm-corrected. The RNG draws (scenario weights first, then seed picks per
    term and metric) are in a fixed order, so results are reproducible for a given seed.
    """
    rng = np.random.default_rng(seed)
    runs = {r: load_runs(results, r, agents) for r, _ in terms}
    common = None
    for by_seed in runs.values():
        for df in by_seed.values():
            common = df.index if common is None else common.intersection(df.index)
    if starts != "all":
        unp = (common.get_level_values("dlat") == 0) & (common.get_level_values("dyaw") == 0)
        common = common[unp if starts == "unperturbed" else ~unp]
    common = common[scenario_filter(scenarios)(common.get_level_values("scenario"))].sort_values()
    uniq, inv = np.unique(common.get_level_values("scenario").to_numpy(), return_inverse=True)
    if len(uniq) == 0:
        raise SystemExit(f"no shared rollouts for {terms} ({results}, {agents}, starts={starts}, scenarios={scenarios})")
    counts = np.bincount(inv, minlength=len(uniq)).astype(float)
    # bootstrap scenario counts in one vectorized draw (the same as resampling scenarios)
    w = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=n_boot).astype(float)
    tot = w @ counts
    out = {}
    for m in metrics:
        est, boot = 0.0, np.zeros(n_boot)
        for r, wt in terms:
            sums = np.stack([np.bincount(inv, weights=df.loc[common, m].to_numpy(float), minlength=len(uniq))
                             for df in runs[r].values()])                 # (seeds, scenarios)
            est += wt * (sums.sum(1) / counts.sum()).mean()
            per_seed = (sums @ w.T) / tot                                   # (seeds, n_boot)
            pick = rng.integers(0, len(sums), size=(n_boot, len(sums)))
            boot += wt * np.take_along_axis(per_seed.T, pick, 1).mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
        out[m] = (est, lo, hi, p)
    info = {"rollouts": len(common), "scenarios": len(uniq),
            "seeds": "; ".join(f"{r}={len(runs[r])}" for r, _ in terms)}
    return info, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", required=True)
    ap.add_argument("--terms", nargs="+", required=True, help="RULE:WEIGHT, e.g. random_x24:+1")
    ap.add_argument("--starts", default="all", choices=["all", "perturbed", "unperturbed"])
    ap.add_argument("--results", default="results/v2")
    ap.add_argument("--scenarios", default=None)
    ap.add_argument("--n_boot", type=int, default=10000)
    args = ap.parse_args()
    terms = [(t.rsplit(":", 1)[0], float(t.rsplit(":", 1)[1])) for t in args.terms]
    info, out = compute(terms, args.agents, args.results, args.starts, args.scenarios, args.n_boot)
    print(f"results={args.results} agents={args.agents} starts={args.starts} "
          f"rollouts={info['rollouts']} scenarios={info['scenarios']}")
    print("seeds: " + info["seeds"].replace("; ", ", "))
    for m, (est, lo, hi, p) in out.items():
        print(f"{m:10s} contrast {est:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  p_boot {p:.2g}")


if __name__ == "__main__":
    main()