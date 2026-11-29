#!/usr/bin/env python3
"""Plot the manuscript market comparison and paired insurer portfolio results."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STAGES = ("initial", "regulation_only", "full_fl_imdr")
COLORS = {"initial": "#686d73", "regulation_only": "#405772", "full_fl_imdr": "#067568"}
LABELS = {"initial": "Initial portfolio", "regulation_only": "Regulation alone",
          "full_fl_imdr": "Full FL-IMDR"}
METRICS = ["portfolio_size", "high_risk_count", "high_risk_share_pct", "risk_percentile_p90",
           "risk_percentile_p90_p10"]


def load_portfolios(results):
    manifest = json.loads((results / "portfolio_manifest.json").read_text())
    data = pd.read_csv(results / "portfolio_snapshots.csv", float_precision="round_trip")
    if manifest["status"] != "complete":
        raise ValueError("Portfolio simulation is incomplete")
    patients = manifest["patients_per_market"]
    expected = pd.MultiIndex.from_product(
        (manifest["seeds"], STAGES, range(1, patients + 1)), names=["seed", "stage", "patient"],
    ).sort_values()
    observed = pd.MultiIndex.from_frame(data[["seed", "stage", "patient"]]).sort_values()
    if not expected.equals(observed):
        raise ValueError("Expected each synthetic patient once per stage and market")
    if not data["insurer"].isin(range(1 + len(manifest["profiles"]))).all():
        raise ValueError("Unknown insurer")
    start = data[data["stage"].eq("initial")].copy()
    start["rank"] = start.groupby("seed")["latent_risk"].rank(method="average")
    start["risk_percentile"] = 100 * (start["rank"] - 0.5) / patients
    joined = data.merge(start[["seed", "patient", "risk_percentile", "latent_risk"]],
                        on=["seed", "patient"], suffixes=("", "_initial"), validate="many_to_one")
    if not joined["latent_risk"].eq(joined["latent_risk_initial"]).all():
        raise ValueError("The two arms must use the same fixed risks for each patient")
    return joined, manifest


def summarize_portfolios(data, manifest, results):
    insurers = range(1, len(manifest["profiles"]) + 1)
    focus = manifest["focal_insurer"]
    threshold = 100 * manifest["high_risk_quantile_of_initial_market"]
    by_market = {(seed, stage, insurer):g["risk_percentile"].to_numpy()
                 for (seed, stage, insurer), g in data.groupby(["seed", "stage", "insurer"])}
    summaries, comparisons = [], []
    portfolios = {}
    for seed in manifest["seeds"]:
        for insurer in insurers:
            for stage in STAGES:
                ranks = by_market.get((seed, stage, insurer), np.empty(0))
                high = int((ranks > threshold).sum())
                p10, p90 = np.quantile(ranks, [0.1, 0.9]) if ranks.size else (np.nan, np.nan)
                summaries.append(dict(seed=seed, stage=stage, insurer=insurer, portfolio_size=ranks.size,
                                      high_risk_count=high,
                                      high_risk_share_pct=100 * high / ranks.size if ranks.size else np.nan,
                                      risk_percentile_p90=p90, risk_percentile_p90_p10=p90-p10))
                if insurer == focus:
                    portfolios[seed, stage] = ranks

    summary = pd.DataFrame(summaries)
    summary.to_csv(results / "portfolio_seed_metrics.csv", index=False, float_format="%.10g")
    for insurer in insurers:
        subset = summary[summary["insurer"].eq(insurer)].set_index(["stage", "seed"])
        difference = subset.loc["full_fl_imdr", METRICS] - subset.loc["regulation_only", METRICS]
        for metric in METRICS:
            sample = difference[metric].dropna().to_numpy()
            if not sample.size:
                continue
            rng = np.random.default_rng(10138)
            draw = rng.integers(0, sample.size, size=(20000, sample.size))
            lower, upper = np.quantile(sample[draw].mean(axis=1), [.025, .975])
            comparisons.append(dict(insurer=insurer, metric=metric, paired_seeds=sample.size,
                                    mean_difference=sample.mean(), ci95_lower=lower, ci95_upper=upper))
    contrasts = pd.DataFrame(comparisons)
    contrasts.to_csv(results / "portfolio_paired_effects.csv", index=False, float_format="%.10g")

    # Equal weight per market. Include the same markets for all three curves.
    complete = [seed for seed in manifest["seeds"] if all(portfolios[seed, s].size for s in STAGES)]
    curves = []
    if complete:
        for stage in STAGES:
            for q in range(101):
                fractions = [np.mean(portfolios[seed, stage] > q) for seed in complete]
                curves.append(dict(stage=stage, market_risk_percentile=q, share_above_pct=100*np.mean(fractions),
                                   paired_seeds=len(complete)))
    curves = pd.DataFrame(curves, columns=["stage", "market_risk_percentile", "share_above_pct", "paired_seeds"])
    curves.to_csv(results / "portfolio_risk_curves.csv", index=False, float_format="%.10g")
    return curves, contrasts, threshold


def bar_pair(ax, values, title, value_labels):
    labels = ["Regulation\nalone", "Full\nFL-IMDR"]
    colors = [COLORS[stage] for stage in STAGES[1:]]
    ax.bar([0, 1], values, width=.57, color=colors, zorder=3)
    ax.set_title(title, loc="left", fontsize=11, pad=8)
    ax.set_xticks([0, 1], labels)
    top = max(values)
    ax.set_ylim(0, top * 1.27)
    for x, y, value in zip([0, 1], values, value_labels):
        ax.text(x, y + .032 * top, value, ha="center", va="bottom", fontsize=10, weight="bold")
    ax.set_xlim(-.62, 1.62)


def plot(results, market, manifest, curves, contrasts, threshold):
    fonts = {font.name for font in fontManager.ttflist}
    plt.rcParams.update({
        "font.family": "Times New Roman" if "Times New Roman" in fonts else "DejaVu Serif",
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "grid.color": "#d6dbe0", "grid.alpha": .65, "grid.linewidth": .65,
        "legend.frameon": False, "pdf.fonttype": 42,
    })
    fig, axs = plt.subplots(2, 2, figsize=(8.3, 6.15))
    fig.subplots_adjust(left=.093, right=.968, top=.861, bottom=.103, hspace=.88, wspace=.30)
    fig.text(.093, .955, "Reported market outcomes (manuscript Table 3)", fontsize=13, weight="bold")
    fig.text(.093, .921, "50 runs summarized over 120 months", fontsize=9)
    fig.text(.093, .486, f"Insurer {manifest['focal_insurer']} portfolios in paired simulations",
             fontsize=13, weight="bold")
    n = int(curves["paired_seeds"].max()) if not curves.empty else 0
    fig.text(.093, .455, f"Initial assignments and month 120 | {n} markets with all three portfolios",
             fontsize=9)

    uninsured = (100 - market["insured_pct"]).to_numpy()
    profit = market["profit_usd_per_insurer"].to_numpy()
    bar_pair(axs[0, 0], uninsured, "(a) Uninsured patients per 100", [f"{v:g}" for v in uninsured])
    bar_pair(axs[0, 1], profit, "(b) Reported profit per insurer", [f"${v:,.0f}" for v in profit])
    uninsured_change = 100 * (uninsured[1]/uninsured[0] - 1)
    profit_change = 100 * (profit[1]/profit[0] - 1)
    axs[0, 0].text(.96, .95, f"{abs(uninsured_change):.0f}% fewer uninsured", ha="right", va="top",
                   transform=axs[0, 0].transAxes, color=COLORS["full_fl_imdr"], fontsize=9)
    axs[0, 1].text(.96, .95, f"{profit_change:+.1f}%", ha="right", va="top",
                   transform=axs[0, 1].transAxes, color=COLORS["full_fl_imdr"], fontsize=9)
    axs[0, 1].yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    for ax in axs[0]:
        ax.grid(axis="y")

    ax = axs[1, 0]
    ax.grid()
    ax.axvspan(threshold, 100, color="#f0f5f4", zorder=0)
    curve_styles = {"initial": ("--", 1.65), "full_fl_imdr": ("-", 2.05),
                    "regulation_only": (":", 1.25)}
    for stage, (style, width) in curve_styles.items():
        row = curves[curves["stage"].eq(stage)]
        if not row.empty:
            ax.plot(row["market_risk_percentile"], row["share_above_pct"], color=COLORS[stage],
                    linestyle=style, lw=width, label=LABELS[stage])
    ax.set(xlim=(0, 100), ylim=(0, 100), xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 100],
           xlabel="Percentile of risk in the initial market", ylabel="Portfolio share above percentile (%)")
    ax.set_title("(c) Risk distribution of insured patients", loc="left", fontsize=11, pad=8)
    if n:
        handles, labels = ax.get_legend_handles_labels()
        in_order = dict(zip(labels, handles))
        ax.legend([in_order[LABELS[s]] for s in STAGES], [LABELS[s] for s in STAGES],
                  loc="upper right", fontsize=8, handlelength=2, borderaxespad=.15)
    else:
        ax.text(.5, .54, "No complete portfolios", ha="center", transform=ax.transAxes)

    focal = contrasts[(contrasts["insurer"].eq(manifest["focal_insurer"])) &
                      (contrasts["metric"].eq("high_risk_count"))].iloc[0]
    ax = axs[1, 1]
    est, low, high = (float(focal[k]) for k in ("mean_difference", "ci95_lower", "ci95_upper"))
    half = max(.5, 1.23 * max(map(abs, (low, high))))
    ax.axvline(0, ymin=.27, ymax=.60, color="#71777c", linestyle="--", lw=1)
    ax.errorbar(est, .48, xerr=[[est-low], [high-est]], color=COLORS["full_fl_imdr"],
                marker="o", markersize=5, lw=1.65, capsize=4, zorder=5)
    estimate_label = f"{est:+.2f}" if est else "0.00"
    ax.text(.5, .77, f"{estimate_label} patients per market", transform=ax.transAxes, ha="center", fontsize=10)
    ax.text(.5, .65, f"95% interval {low:+.2f} to {high:+.2f}", transform=ax.transAxes,
            ha="center", fontsize=9)
    ax.text(.5, .18, f"{int(focal['paired_seeds'])} paired markets", transform=ax.transAxes,
            ha="center", fontsize=9)
    ax.set(xlim=(-half, half), ylim=(0, 1), yticks=[], xlabel="Full FL-IMDR minus regulation alone")
    ax.set_title("(d) Change in upper-quartile enrollment", loc="left", fontsize=11, pad=8)
    ax.spines["left"].set_visible(False)

    for ext in (".pdf", ".png"):
        fig.savefig(results / f"regulation_comparison{ext}", facecolor="white", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--table-3", type=Path, default=HERE / "results/table_3_comparison.csv")
    args = parser.parse_args()
    data, manifest = load_portfolios(args.results)
    table = pd.read_csv(args.table_3).set_index("market_configuration").loc[
        ["Regulator (No FL)", "FL-IMDR (Proposed)"]
    ]
    plot(args.results, table, manifest, *summarize_portfolios(data, manifest, args.results))


if __name__ == "__main__":
    main()
