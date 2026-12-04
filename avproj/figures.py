"""Report and poster figures, made only from results/v2*/ and results/tables/.

  python -m avproj.figures              # every figure -> figures/fig*.png
  python -m avproj.figures --only 3     # just the scaling figure

Every bar is a rule's mean rate over its training seeds, on the perturbed starts shared
by every run in that figure (the same rollouts seeds_table uses). Error bars are 95%
intervals from the seeds_table bootstrap: resample the training seeds AND the scenarios,
with a scenario's starts kept together. Dots are the individual seeds. So the means match
seeds_table exactly. The intervals match it up to bootstrap noise, about +-0.002.
Each PNG also gets a CSV with the plotted numbers (figures/figN_*.csv). Use it to check
the figure against the tables.

Only numpy and matplotlib are needed, and no Waymo data, so this also runs on a laptop.
Figure 5 (drift distributions) plots Ankur's results/tables/drift_distributions.csv.
Figure 6 (a label example) is made on Great Lakes with avproj.show_samples, not here.
"""
import argparse
import csv
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

METRICS = ("collision", "offroad", "recovered")
METRIC_NAMES = {"collision": "Collision", "offroad": "Off-road", "recovered": "Recovered"}
AGENT_NAMES = {"idm": "IDM agents", "log": "Log-replay agents"}

# One fixed color per selection rule, the same in every figure (validated categorical
# palette: adjacent pairs pass colorblind separation on white). Conditions within a rule
# (8 vs 24 files, extra losses off vs on) use a light hatched tint of the rule's color.
RULE_COLORS = {"none": "#2a78d6", "random": "#eb6834", "clearance": "#1baf7a", "drift": "#eda100"}
RULE_NAMES = {"none": "None", "random": "Random", "clearance": "Clearance", "drift": "Drift"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"

# The six perturbed starts, in report order: heading only, offset only, offset + heading.
# dlat > 0 = shifted left, dyaw > 0 = rotated left (counter-clockwise).
STARTS = [(0.0, 0.25), (0.0, -0.25), (0.75, 0.0), (-0.75, 0.0), (-0.75, 0.25), (0.75, -0.25)]


def tint(hex_color, amount=0.55):
    """Blend a color toward white (for the lighter condition in a pair)."""
    rgb = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(rgb + (1 - rgb) * amount)


def base_rule(rule):
    return rule.split("_")[0]


def read_run(paths):
    """Rollouts of one trained model: {(scenario, dlat, dyaw): (collision, offroad, recovered)}."""
    rows = {}
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                key = (int(r["scenario"]), round(float(r["dlat"]), 3), round(float(r["dyaw"]), 3))
                if key in rows:
                    raise SystemExit(f"{p}: duplicate rollout {key} (stale CSV next to split parts?)")
                rows[key] = tuple(float(r[m]) for m in METRICS)
    return rows


def find_runs(results, rule, agents):
    """Same naming as seeds_table: RULE_AGENTS[_pK].csv is seed 0, RULE_sN_AGENTS[_pK].csv seed N."""
    found = {}
    for p in glob.glob(os.path.join(results, f"{rule}*_{agents}*.csv")):
        m = re.fullmatch(rf"{re.escape(rule)}(?:_s(\d+))?_{agents}(?:_p\d+)?\.csv", os.path.basename(p))
        if m:
            seed = int(m.group(1)) if m.group(1) else 0
            found.setdefault(seed, {}).setdefault("bare" if m.group(1) is None else "s", []).append(p)
    if not found:
        raise SystemExit(f"no CSVs for rule {rule} with agents {agents} in {results}")
    return {seed: read_run(tags.get("s", tags.get("bare"))) for seed, tags in sorted(found.items())}


def rule_stats(results, rules, agents, n_boot, starts=None):
    """Mean, 95% interval and per-seed rates for each rule and metric.

    starts: list of (dlat, dyaw) to keep; None = every perturbed start.
    Returns {rule: {metric: dict(mean, lo, hi, seeds)}} and the number of rollouts used.
    """
    runs = {r: find_runs(results, r, agents) for r in rules}
    common = set.intersection(*(set(run) for by_seed in runs.values() for run in by_seed.values()))
    keep = (lambda k: (k[1], k[2]) != (0.0, 0.0)) if starts is None else (lambda k: (k[1], k[2]) in starts)
    keys = sorted(k for k in common if keep(k))
    scen = np.array([k[0] for k in keys])
    uniq, inv = np.unique(scen, return_inverse=True)
    counts = np.bincount(inv, minlength=len(uniq)).astype(float)

    rng = np.random.default_rng(0)
    w = np.stack([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
                  for _ in range(n_boot)]).astype(float)              # (n_boot, n_scen)
    tot = w @ counts
    out = {}
    for r in rules:
        seeds = list(runs[r])
        pick = rng.integers(0, len(seeds), size=(n_boot, len(seeds)))  # resample seeds
        out[r] = {}
        for mi, m in enumerate(METRICS):
            sums = np.stack([np.bincount(inv, weights=[runs[r][s][k][mi] for k in keys],
                                         minlength=len(uniq)) for s in seeds])  # (n_seeds, n_scen)
            per_seed = sums.sum(1) / counts.sum()
            boot = np.take_along_axis(((sums @ w.T) / tot).T, pick, 1).mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            out[r][m] = {"mean": per_seed.mean(), "lo": lo, "hi": hi, "seeds": per_seed}
    return out, len(keys)


def style_axes(ax, ylabel=None):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelcolor=INK, labelsize=7, width=0.6, length=2.5)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7.5, color=INK)


def draw_bar(ax, x, width, s, color, hatch=None, edgecolor="white"):
    """One bar with its 95% interval and the individual seeds as dots."""
    ax.bar(x, s["mean"], width, color=color, edgecolor=edgecolor, linewidth=0.8 if edgecolor == "white" else 1.2,
           hatch=hatch, zorder=2)
    ax.errorbar(x, s["mean"], yerr=[[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]],
                fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, capthick=0.8, zorder=3)
    jitter = np.linspace(-width * 0.2, width * 0.2, len(s["seeds"])) if len(s["seeds"]) > 1 else [0]
    ax.scatter(x + np.asarray(jitter), s["seeds"], s=7, color=INK, edgecolor="white",
               linewidth=0.4, zorder=4)


def save(fig, path, rows):
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with open(path.replace(".png", ".csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["figure_group", "agents", "rule", "metric", "seeds", "mean", "ci_lo", "ci_hi", "per_seed"])
        wr.writerows(rows)
    print(f"saved {path} (+ .csv)")


def stat_rows(group, agents, stats):
    return [[group, agents, r, m, len(s["seeds"]), f"{s['mean']:.3f}", f"{s['lo']:.3f}", f"{s['hi']:.3f}",
             " ".join(f"{x:.3f}" for x in s["seeds"])] for r, by_m in stats.items() for m, s in by_m.items()]


def fig_main(args):
    """1. Main results: every rule, grouped by metric, IDM and log agents side by side."""
    # Keep only rules that have CSVs for every agent type, so this also works on
    # results/v2full (random and drift, IDM only).
    rules = [r for r in ["none", "random", "clearance", "drift"]
             if all(glob.glob(os.path.join(args.results, f"{r}*_{a}*.csv")) for a in args.agents)]
    if len(rules) < 2:
        raise SystemExit(f"figure 1 needs at least 2 rules in {args.results}, found {rules}")
    if args.poster:
        return fig_main_poster(args, rules)
    fig, axes = plt.subplots(1, len(args.agents), figsize=(3.58 * len(args.agents), 2.3),
                             sharey=True, squeeze=False)
    axes = axes[0]
    rows, width = [], 0.76 / len(rules)
    for ax, agents in zip(axes, args.agents):
        stats, n = rule_stats(args.results, rules, agents, args.n_boot)
        rows += stat_rows("main", agents, stats)
        for mi, m in enumerate(METRICS):
            for ri, r in enumerate(rules):
                draw_bar(ax, mi + (ri - (len(rules) - 1) / 2) * width, width, stats[r][m], RULE_COLORS[r])
        style_axes(ax, "Rate (perturbed starts)" if ax is axes[0] else None)
        ax.set_xticks(range(len(METRICS)), [METRIC_NAMES[m] for m in METRICS])
        title = ("Reactive traffic, IDM agents only" if len(args.agents) == 1 and agents == "idm"
                 else AGENT_NAMES[agents])
        ax.set_title(f"{title} ({n:,} rollouts)", fontsize=8, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=RULE_COLORS[r]) for r in rules]
    fig.legend(handles, [RULE_NAMES[r] for r in rules], loc="upper center", ncol=len(rules), frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.5, 1.07))
    save(fig, os.path.join(args.out, "fig1_main_results.png"), rows)


def fig_main_poster(args, rules):
    """1, poster style: one agent type, Arial, percent axis, touching bars, legend below,
    95% interval whiskers (no seed dots), to sit next to the poster's native charts."""
    from matplotlib.ticker import MultipleLocator, PercentFormatter
    if len(args.agents) != 1:
        raise SystemExit("--poster draws one panel: pass --agents idm (or log)")
    agents = args.agents[0]
    navy, tick, grid, axis = "#1f3864", "#595959", "#e3e8ee", "#bfbfbf"
    plt.rcParams.update({"font.family": "Arial"})
    stats, n = rule_stats(args.results, rules, agents, args.n_boot)
    fig, ax = plt.subplots(figsize=(7.5, 2.75))
    width = 0.92 / (len(rules) + 0.2)
    for mi, m in enumerate(METRICS):
        for ri, r in enumerate(rules):
            s = stats[r][m]
            x = mi + (ri - (len(rules) - 1) / 2) * width
            ax.bar(x, s["mean"], width, color=RULE_COLORS[r], linewidth=0, zorder=2)
            ax.errorbar(x, s["mean"], yerr=[[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]], fmt="none",
                        ecolor="#333333", elinewidth=1.0, capsize=3.5, capthick=1.0, zorder=3)
    traffic = "Reactive traffic" if agents == "idm" else "Log-replay traffic"
    ax.set_title(f"{traffic} ({n:,} perturbed rollouts per policy)", fontsize=15, fontweight="bold",
                 color=navy, pad=8)
    ax.set_xticks(range(len(METRICS)), [METRIC_NAMES[m] for m in METRICS])
    ax.set_xlim(-0.55, len(METRICS) - 0.45)
    ax.set_ylim(0, 0.45)
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.yaxis.grid(True, color=grid, linewidth=1.0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(axis)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(labelsize=12, labelcolor=tick, length=0, pad=6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=RULE_COLORS[r]) for r in rules]
    ax.legend(handles, [RULE_NAMES[r] for r in rules], loc="upper center", ncol=len(rules), frameon=False,
               fontsize=12, labelcolor=tick, handlelength=0.6, handleheight=0.6, handletextpad=0.3,
               columnspacing=0.8, bbox_to_anchor=(0.5, -0.11), borderaxespad=0)
    save(fig, os.path.join(args.out, f"fig1_main_results_poster_{agents}.png"),
         stat_rows("main", agents, stats))


def paired_bars(args, name, title, groups, light_label, dark_label, fname, extra=None):
    """Shared layout for figures 2 and 3: for each group (x position), a light hatched bar
    (first rule) and a solid bar (second rule) in that group's color; rows = agents,
    columns = metrics. groups: list of (x label, color rule, light rule, dark rule).
    extra: optional (group index, rule, legend label), an outlined bar placed between
    that group's two bars."""
    rules = [g[2] for g in groups] + [g[3] for g in groups] + ([extra[1]] if extra else [])
    fig, axes = plt.subplots(len(args.agents), 3, figsize=(7.16, 2.0 * len(args.agents)), squeeze=False)
    rows, width = [], 0.36
    for ri, agents in enumerate(args.agents):
        stats, n = rule_stats(args.results, rules, agents, args.n_boot)
        rows += stat_rows(name, agents, stats)
        for ci, m in enumerate(METRICS):
            ax = axes[ri][ci]
            for gi, (_, color_rule, light, dark) in enumerate(groups):
                c = RULE_COLORS[color_rule]
                if extra and extra[0] == gi:                           # three bars: light, extra, dark
                    w = width * 0.72
                    draw_bar(ax, gi - w, w, stats[light][m], tint(c), hatch="////")
                    draw_bar(ax, gi, w, stats[extra[1]][m], "white", edgecolor=c)
                    draw_bar(ax, gi + w, w, stats[dark][m], c)
                else:
                    draw_bar(ax, gi - width / 2, width, stats[light][m], tint(c), hatch="////")
                    draw_bar(ax, gi + width / 2, width, stats[dark][m], c)
            style_axes(ax, f"{AGENT_NAMES[agents]}\nrate" if ci == 0 else None)
            ax.set_xticks(range(len(groups)), [g[0] for g in groups])
            ax.set_ylim(0, None)
            if ri == 0:
                ax.set_title(METRIC_NAMES[m], fontsize=8, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=tint("#8a8984"), hatch="////", edgecolor="white"),
               plt.Rectangle((0, 0), 1, 1, color="#8a8984")]
    labels = [f"{title}: {light_label}", dark_label]
    if extra:
        handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#8a8984", linewidth=1.2))
        labels.append(extra[2])
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(handles, labels, loc="upper center", ncol=len(labels),
               frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    save(fig, os.path.join(args.out, fname), rows)


def fig_ablation(args):
    """2. Angela's 2x2: perturbations (none vs random) x extra losses (ENV=0 vs ENV=1),
    plus none_long (no perturbations, trained longer) as an outlined bar next to none."""
    groups = [("No\nperturbations", "none", "none", "none_env1"),
              ("Perturbations\n(random)", "random", "random_env0", "random")]
    paired_bars(args, "ablation", "Extra collision/off-road losses", groups,
                "off (ENV=0)", "on (ENV=1)", "fig2_ablation.png",
                extra=(0, "none_long", "No perturbations, trained longer"))


def fig_scaling(args):
    """3. Scaling: each rule trained on 8 vs 24 training files (same optimizer steps)."""
    groups = [(RULE_NAMES[r], r, r, f"{r}_x24") for r in ("none", "random", "drift")]
    paired_bars(args, "scaling", "Training data", groups, "8 files", "24 files", "fig3_scaling.png")


def fig_per_start(args):
    """4. Recovered rate by starting perturbation, one line per rule."""
    rules = ["none", "random", "clearance", "drift"]
    labels = ["+0.25\nrad", "−0.25\nrad", "+0.75\nm", "−0.75\nm",
              "−0.75 m\n+0.25", "+0.75 m\n−0.25"]
    fig, axes = plt.subplots(1, len(args.agents), figsize=(7.16, 2.4), sharey=True, squeeze=False)
    rows = []
    for ax, agents in zip(axes[0], args.agents):
        per = [rule_stats(args.results, rules, agents, args.n_boot, starts=[st])[0] for st in STARTS]
        for st, stats in zip(STARTS, per):
            rows += stat_rows(f"start dlat={st[0]} dyaw={st[1]}", agents,
                              {r: {"recovered": stats[r]["recovered"]} for r in rules})
        x = np.arange(len(STARTS))
        for ri, r in enumerate(rules):
            mean = np.array([p[r]["recovered"]["mean"] for p in per])
            lo = np.array([p[r]["recovered"]["lo"] for p in per])
            hi = np.array([p[r]["recovered"]["hi"] for p in per])
            off = (ri - 1.5) * 0.06                                   # small dodge so bars don't overlap
            ax.errorbar(x + off, mean, yerr=[mean - lo, hi - mean], color=RULE_COLORS[r], linewidth=1.5,
                        marker="o", markersize=4, markeredgecolor="white", markeredgewidth=0.6,
                        elinewidth=0.8, capsize=1.5, label=RULE_NAMES[r], zorder=3)
        style_axes(ax, "Recovered rate" if ax is axes[0][0] else None)
        ax.set_xticks(x, labels, fontsize=6.5)
        ax.set_ylim(0, max(0.5, ax.get_ylim()[1]))
        for sep in (1.5, 3.5):                                        # heading / offset / both
            ax.axvline(sep, color=GRID, linewidth=0.8, zorder=1)
        for xc, txt in ((0.5, "heading only"), (2.5, "lateral offset only"), (4.5, "both")):
            ax.text(xc, ax.get_ylim()[1] * 0.97, txt, ha="center", va="top", fontsize=6.5, color=INK2)
        ax.set_title(AGENT_NAMES[agents], fontsize=8, color=INK)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=4, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 1.07))
    save(fig, os.path.join(args.out, "fig4_per_start.png"), rows)


def folded_quantile(lo, hi, counts, q):
    """q-quantile of |offset| from a histogram whose bins don't straddle 0, interpolating
    linearly inside the |offset| bin where the cumulative share crosses q."""
    folded = {}
    for a, b, c in zip(np.abs(lo), np.abs(hi), counts):
        key = (min(a, b), max(a, b))
        folded[key] = folded.get(key, 0) + c
    edges = sorted(folded)
    cum = np.cumsum([folded[e] for e in edges]) / counts.sum()
    i = int(np.searchsorted(cum, q))
    prev = cum[i - 1] if i else 0.0
    a, b = edges[i]
    return a + (b - a) * (q - prev) / (cum[i] - prev)


def fig_drift(args):
    """5. Where each model drifts: lateral and heading offset histograms (Ankur's
    results/tables/drift_distributions.csv). The outermost bins hold everything beyond them."""
    path = os.path.join("results", "tables", "drift_distributions.csv")
    with open(path) as f:
        table = list(csv.DictReader(f))
    sources = [("random_model", "random", "Random model"), ("drift_model", "drift", "Drift model")]
    panels = [("dlat", "Lateral offset (m)", "m", 2), ("dyaw", "Heading offset (rad)", "rad", 0.8)]
    # The only numbers printed on the figure are Ankur's numbers of record.
    with open(os.path.join("results", "tables", "final_numbers.csv")) as f:
        record = {r["claim"]: float(r["value"]) for r in csv.DictReader(f) if r["section"] == "drift"}
    mean_lat = {name: record[f"{name.split()[0].lower()} model mean |lateral drift| (m)"] for _, _, name in sources}
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.2))
    rows = []
    for ax, (var, xlabel, unit, edge) in zip(axes, panels):
        for src, rule, name in sources:
            sel = [r for r in table if r["source"] == src and r["variable"] == var]
            lo = np.array([float(r["bin_lo"]) for r in sel])
            hi = np.array([float(r["bin_hi"]) for r in sel])
            counts = np.array([int(r["count"]) for r in sel])
            n = int(sel[0]["n"])
            if counts.sum() != n:
                raise SystemExit(f"{path}: {src} {var} counts sum to {counts.sum()}, not n={n}")
            order = np.argsort(lo)
            lo, hi, counts = lo[order], hi[order], counts[order]
            share = 100 * counts / n
            med, p90 = (folded_quantile(lo, hi, counts, q) for q in (0.5, 0.9))
            edge_share = (counts[0] + counts[-1]) / n
            rows.append([src, var, n, f"{med:.3f}", f"{p90:.3f}", f"{edge_share:.3f}"])
            c = RULE_COLORS[rule]
            x = np.append(lo, hi[-1])
            ax.stairs(share, x, color=c, linewidth=1.4, label=name, zorder=3)
            ax.stairs(share, x, fill=True, color=c, alpha=0.15, zorder=2)
        style_axes(ax, "Share of samples (%)" if ax is axes[0] else None)
        ticks = np.linspace(-edge, edge, 5)
        names = [f"{t:g}".replace("-", "−") for t in ticks]
        names[0], names[-1] = f"≤{names[0]}", f"≥{names[-1]}"
        ax.set_xticks(ticks, names)
        ax.set_xlim(-edge, edge)
        ax.set_ylim(0, None)
        ax.set_xlabel(xlabel, fontsize=7.5, color=INK)
        if var == "dlat":
            ax.text(0.98, 0.95, "Mean |lateral drift|\n" + "\n".join(
                f"{name.split()[0]} {mean_lat[name]:.2f} m" for _, _, name in sources),
                transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=2, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 1.02))
    out = os.path.join(args.out, "fig5_drift.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with open(out.replace(".png", ".csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["source", "variable", "n", "median_abs", "p90_abs", "share_in_edge_bins"])
        wr.writerows(rows)
    print(f"saved {out} (+ .csv)")


FIGURES = {1: fig_main, 2: fig_ablation, 3: fig_scaling, 4: fig_per_start, 5: fig_drift}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, nargs="+", choices=sorted(FIGURES), help="figure numbers to make")
    ap.add_argument("--results", default="results/v2", help="metric v2, 200 validation scenarios")
    ap.add_argument("--agents", nargs="+", default=["idm", "log"], choices=["idm", "log"])
    ap.add_argument("--n_boot", type=int, default=4000)
    ap.add_argument("--out", default="figures")
    ap.add_argument("--poster", action="store_true",
                    help="fig 1 only: one-panel poster style (use with --only 1 --agents idm)")
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "hatch.color": "white", "hatch.linewidth": 0.6})
    os.makedirs(args.out, exist_ok=True)
    for k in args.only or sorted(FIGURES):
        FIGURES[k](args)
    print("not drawn here: fig 6 (label example, avproj.show_samples on Great Lakes)")


if __name__ == "__main__":
    main()
