"""Numbers of record: every number the poster and report quote, computed from results CSVs.

  python -m avproj.final_numbers            -> results/tables/final_numbers.csv

Quote numbers ONLY from that file. Each row: section, claim, agents, starts, scenario set,
metric, value, 95% interval, bootstrap p, seeds used, and where it came from.

Rates are means over a rule's training seeds; intervals resample seeds and scenarios
(avproj/contrast.py). Intervals here are unadjusted 95% intervals. Which differences count
as significant after multiple-comparison correction comes from avproj.seeds_table (Holm),
noted in the 'note' column for the comparisons the report makes claims about.
Values that don't come from rollout CSVs (label statistics, round-2 overlap, drift-histogram
saturation) are entered as fixed numbers with their source.
"""
import argparse
import os

import numpy as np
import pandas as pd

from avproj.contrast import compute

RULES4 = ["none", "random", "clearance", "drift"]
AGENTS = ["idm", "log"]
METRICS = ("collision", "offroad", "recovered")
V2, V2FULL = "results/v2", "results/v2full"


def add(rows, section, claim, terms, agents, starts="perturbed", results=V2, scenarios=None,
        n_boot=5000, note=""):
    """Append one row per metric for the contrast `terms` (list of (rule, weight))."""
    info, out = compute(terms, agents, results, starts, scenarios, n_boot)
    for m, (est, lo, hi, p) in out.items():
        rows.append({"section": section, "claim": claim, "agents": agents, "starts": starts,
                     "scenario_set": f"{results}{' scen ' + scenarios if scenarios else ''}",
                     "metric": m, "value": round(est, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                     "p_boot": round(p, 4), "seeds": info["seeds"], "rollouts": info["rollouts"],
                     "note": note, "source": "avproj.contrast " + " ".join(f"{r}:{w:+g}" for r, w in terms)})


def descriptive(results, rules, agents_list, starts):
    """Per rule and agents: progress_ratio, kinematic infeasibility, v1 (tangent) recovery
    and start-pose collision rate. Mean over seeds of the per-seed means; no intervals."""
    import glob
    import re
    out = []
    for rule in rules:
        for agents in agents_list:
            per_seed = []
            for p in glob.glob(os.path.join(results, f"{rule}*_{agents}*.csv")):
                m = re.fullmatch(rf"{re.escape(rule)}(?:_s(\d+))?_{agents}(?:_p\d+)?\.csv", os.path.basename(p))
                if m:
                    per_seed.append((m.group(1) or "0", p))
            if not per_seed:
                continue
            df = pd.concat([pd.read_csv(p).assign(_seed=s) for s, p in per_seed], ignore_index=True)
            unp = (df.dlat == 0) & (df.dyaw == 0)
            df = df[~unp] if starts == "perturbed" else df[unp] if starts == "unperturbed" else df
            g = df.groupby("_seed")
            row = {"rule": rule, "agents": agents, "starts": starts, "seeds": g.ngroups}
            for col in ("progress_ratio", "kinematic_infeasibility", "recovered_tangent", "start_collision"):
                if col in df:
                    row[col] = round(g[col].apply(lambda s: pd.to_numeric(s, errors="coerce").mean()).mean(), 4)
            out.append(row)
    return pd.DataFrame(out)


# Numbers that don't come from rollout CSVs. The label counts are from the label_stats
# JSONs written by build_dataset; the drift numbers are from the (gitignored) drift .npz
# files written by closed_loop --drift_out.
FIXED = [
    # section, claim, metric, value, source
    ("labels", "candidate labels kept, 8 training files", "kept_fraction", 88055 / 170022,
     "data/samples/train/label_stats_part*.json (Ankur): kept 88055 of 170022"),
    ("labels", "rejected: no convergence, 8 files", "share_of_candidates", 47565 / 170022, "same files"),
    ("labels", "rejected: hits agent, 8 files", "share_of_candidates", 14508 / 170022, "same files"),
    ("labels", "rejected: leaves road, 8 files", "share_of_candidates", 13006 / 170022, "same files"),
    ("labels", "rejected: lateral acceleration (rounding artifact, review issue 12), 8 files",
     "share_of_candidates", 6888 / 170022, "same files"),
    ("labels", "candidate labels kept, all 24 files", "kept_fraction", 268413 / 518652,
     "Mason, Dec 2: label_stats over 24 files: kept 268413 of 518652"),
    ("labels", "rejected: no convergence, 24 files", "share_of_candidates", 145841 / 518652, "same"),
    ("labels", "rejected: hits agent, 24 files", "share_of_candidates", 43478 / 518652, "same"),
    ("labels", "rejected: leaves road, 24 files", "share_of_candidates", 39696 / 518652, "same"),
    ("labels", "rejected: lateral acceleration, 24 files", "share_of_candidates", 21224 / 518652, "same"),
    ("drift", "round-2 set overlap with round 1 (recovery samples)", "fraction", 0.385,
     "select_sets drift2 vs drift, Nov 24"),
    ("drift", "resample of round 1 overlap with round 1 (selection-noise baseline)", "fraction", 0.404,
     "select_sets drift --seed 1 vs drift, Nov 24"),
    ("drift", "random model mean |lateral drift| (m)", "meters", 0.613, "results/drift_random.npz"),
    ("drift", "drift model mean |lateral drift| (m)", "meters", 0.603, "results/drift_drift.npz"),
    ("drift", "random model drift beyond +/-1.5 m (clipped into edge bins)", "fraction", 0.093,
     "results/drift_random.npz"),
    ("drift", "random model drift beyond +/-0.6 rad", "fraction", 0.021, "results/drift_random.npz"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tables/final_numbers.csv")
    ap.add_argument("--n_boot", type=int, default=5000)
    args = ap.parse_args()
    rows = []
    for a in AGENTS:
        # main result: each rule's rates, and each rule vs plain imitation
        for r in RULES4:
            add(rows, "main", f"{r} rate", [(r, 1)], a, n_boot=args.n_boot)
            add(rows, "main_clean_starts", f"{r} rate, unperturbed starts", [(r, 1)], a,
                starts="unperturbed", n_boot=args.n_boot)
        for r in RULES4[1:]:
            add(rows, "main", f"{r} - none", [(r, 1), ("none", -1)], a, n_boot=args.n_boot,
                note="Holm-corrected claims: seeds_table --rules none random clearance drift")
        # secondary (exploratory: scenarios 0-199 were looked at before the design was fixed)
        for b, c in [("drift", "clearance"), ("random", "clearance"), ("drift", "random")]:
            add(rows, "secondary", f"{b} - {c}", [(b, 1), (c, -1)], a, n_boot=args.n_boot,
                note="exploratory; scenarios 0-199")
        # ablation
        for claim, terms in [("none_long - none (compute-matched baseline)", [("none_long", 1), ("none", -1)]),
                             ("none_env1 - none (extra losses only)", [("none_env1", 1), ("none", -1)]),
                             ("random_env0 - none (perturbations only)", [("random_env0", 1), ("none", -1)]),
                             ("random_env0 - none_long (perturbations vs matched compute)",
                              [("random_env0", 1), ("none_long", -1)]),
                             ("random - random_env0 (losses on top of perturbations)",
                              [("random", 1), ("random_env0", -1)])]:
            add(rows, "ablation", claim, terms, a, n_boot=args.n_boot)
        for r in ["none_long", "none_env1", "random_env0"]:
            add(rows, "ablation", f"{r} rate", [(r, 1)], a, n_boot=args.n_boot)
        # scaling (24 files, 10 epochs = same optimizer steps as 8 files, 30 epochs)
        for r in ["none_x24", "random_x24", "drift_x24"]:
            add(rows, "scaling", f"{r} rate", [(r, 1)], a, n_boot=args.n_boot)
        for r in ["random", "drift"]:
            add(rows, "scaling", f"change in {r} - none gap, 24 vs 8 files",
                [(f"{r}_x24", 1), ("none_x24", -1), (r, -1), ("none", 1)], a, n_boot=args.n_boot)
    # headline (pre-specified primary comparison; confirmatory scenarios only)
    add(rows, "headline", "drift - random (PRIMARY)", [("drift", 1), ("random", -1)], "idm",
        results=V2FULL, scenarios="200:", n_boot=args.n_boot,
        note="primary, fixed Nov 24 before results; Holm over 3 metrics in seeds_table")
    for r in ["random", "drift"]:
        add(rows, "headline", f"{r} rate", [(r, 1)], "idm", results=V2FULL, scenarios="200:",
            n_boot=args.n_boot)
    add(rows, "headline", "drift - random, all ~595 scenarios", [("drift", 1), ("random", -1)], "idm",
        results=V2FULL, n_boot=args.n_boot)
    for section, claim, metric, value, source in FIXED:
        rows.append({"section": section, "claim": claim, "metric": metric, "value": round(value, 4),
                     "note": "fixed value", "source": source})
    table = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    table.to_csv(args.out, index=False)
    desc = pd.concat([descriptive(V2, RULES4 + ["none_long", "none_env1", "random_env0",
                                               "none_x24", "random_x24", "drift_x24"], AGENTS, s)
                      for s in ("perturbed", "unperturbed")], ignore_index=True)
    desc_path = args.out.replace(".csv", "_descriptive.csv")
    desc.to_csv(desc_path, index=False)
    pd.set_option("display.width", 250)
    show = table[table.metric.isin(METRICS)]
    print(show[["section", "claim", "agents", "starts", "metric", "value", "ci_lo", "ci_hi", "seeds"]]
          .to_string(index=False))
    print(f"\nsaved {args.out} ({len(table)} rows) and {desc_path}")


if __name__ == "__main__":
    main()
