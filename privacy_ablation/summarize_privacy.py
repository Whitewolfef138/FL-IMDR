#!/usr/bin/env python3
"""Summarize the completed RDP ablation and plot utility against epsilon."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

METRICS = {
    "insured_pct": "Insured patients (%)",
    "hhi": "Enrollment HHI",
    "risk_mse": "Holdout risk MSE",
    "insurer_mse_gap": "Between-insurer MSE gap",
    "risk_group_mse_gap": "Between-quartile MSE gap",
    "raw_risk_mse": "Unbounded holdout risk MSE",
}
PANELS = ("insured_pct", "hhi", "risk_mse")
COLORS = ("#405772", "#067568", "#935e24")


def check_run(monthly, budget, manifest):
    settings = manifest["settings"]
    months = settings["months"]
    seeds = manifest["seeds"]
    arms = manifest["arms"]
    if manifest["status"] != "complete" or set(budget["arm"]) != set(arms):
        raise ValueError("Expected a completed experiment and matching privacy budget table")
    index = pd.MultiIndex.from_product((seeds, arms, range(1, months + 1)), names=["seed", "arm", "month"])
    actual = pd.MultiIndex.from_frame(monthly[["seed", "arm", "month"]])
    if not actual.is_unique or not actual.sort_values().equals(index.sort_values()):
        raise ValueError("The runs must include all paired seeds and months for every arm")
    interval = settings["federation_interval"]
    if not monthly["released"].eq(monthly["month"].mod(interval).eq(0).astype(int)).all():
        raise ValueError("Release indicator does not match the expected schedule")
    if not np.isfinite(monthly[list(METRICS)]).all().all():
        raise ValueError("Utility metrics must be finite")
    final = monthly[monthly["month"].eq(months)].merge(
        budget[["arm", "epsilon"]], on="arm", validate="many_to_one",
    )
    private = np.isfinite(final["epsilon"])
    if not np.allclose(final.loc[private, "epsilon_to_date"], final.loc[private, "epsilon"]):
        raise ValueError("The realized final epsilon does not match the budget table")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.results / "manifest.json").read_text())
    monthly = pd.read_csv(args.results / "monthly.csv")
    budget = pd.read_csv(args.results / "privacy_budget.csv")
    check_run(monthly, budget, manifest)

    keys = ["arm", "seed"]
    final_month = manifest["settings"]["months"]
    windows = {"final_10": final_month - 9, "all_months": 1}
    summaries = []
    per_seed_frames = []
    for window, first_month in windows.items():
        per_seed = monthly[monthly["month"].ge(first_month)].groupby(keys, sort=False)[list(METRICS)].mean()
        per_seed_frames.append(per_seed.assign(window=window).reset_index())
        for arm, frame in per_seed.groupby("arm", sort=False):
            row = {"window": window, "first_month": first_month, "last_month": final_month,
                   "arm": arm, "seeds": len(frame)}
            for metric in METRICS:
                values = frame[metric]
                mean = values.mean()
                sd = values.std(ddof=1) if len(values) > 1 else np.nan
                half = 1.96 * sd / np.sqrt(len(values))
                row.update({
                    f"{metric}_mean": mean, f"{metric}_sd": sd,
                    f"{metric}_ci95_lower": mean - half, f"{metric}_ci95_upper": mean + half,
                })
            summaries.append(row)

    pd.concat(per_seed_frames, ignore_index=True).to_csv(args.results / "seed_utility.csv", index=False)
    summary = budget.merge(pd.DataFrame(summaries), on="arm", validate="one_to_many")
    summary.to_csv(args.results / "utility_summary.csv", index=False, float_format="%.12g")

    final = summary[summary["window"].eq("final_10")]
    finite = final[np.isfinite(final["epsilon"])].sort_values("target_epsilon")
    baseline = final[final["arm"].eq("zero_noise")]
    if finite.empty:
        return
    available_fonts = {font.name for font in fontManager.ttflist}
    font = "Times New Roman" if "Times New Roman" in available_fonts else "DejaVu Serif"
    plt.rcParams.update({
        "font.family": font, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "axes.grid": True, "grid.alpha": 0.22,
        "legend.frameon": False, "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(8.25, 2.82), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.988, bottom=0.30, top=0.857, wspace=0.39)
    x = finite["target_epsilon"]
    for ax, metric, color in zip(axes, PANELS, COLORS):
        y = finite[f"{metric}_mean"]
        half = y - finite[f"{metric}_ci95_lower"]
        ax.plot(x, y, "-o", c=color, lw=1.5, markersize=4.6, zorder=4)
        if np.isfinite(half).any():
            ax.errorbar(x, y, yerr=half, c=color, fmt="none", capsize=3, lw=1, zorder=3)
        if not baseline.empty:
            ax.axhline(baseline.iloc[0][f"{metric}_mean"], color="#59616a", ls="--", lw=1.1)
        ax.set_title(METRICS[metric], fontsize=11, pad=9)
        ax.set_xticks(x, [f"{v:g}" for v in x])
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(x=0.14, y=0.15)

    fig.supxlabel("Privacy budget ε", y=0.14, fontsize=10, x=0.53)
    handles = [Line2D([], [], c=COLORS[0], marker="o", lw=1.5, label="Calibrated Gaussian noise")]
    if not baseline.empty:
        handles.append(Line2D([], [], c="#59616a", ls="--", label="Zero-noise FedAvg"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.005), ncol=len(handles))
    stem = args.results / "epsilon_utility"
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), facecolor="white", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
