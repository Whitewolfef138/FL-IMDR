#!/usr/bin/env python3
"""Plot patient premium distributions from a completed original-simulator run."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARMS = {"regulation_only": "(a) Regulation Alone", "full_fl_imdr": "(b) Full FL-IMDR"}

# Zero is an actual premium for some subsidized contracts. Archive quotes have a USD 200 floor.
PRICE_CUTS = np.array([0, 200, 250, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000])
PRICE_LABELS = (
    "$0", ">$0 to <$200", "$200 to <$250", "$250 to <$500", "$500 to <$1,000",
    "$1,000 to <$2,000", "$2,000 to <$5,000", "$5,000 to <$10,000",
    "$10,000 to <$20,000", "$20,000 to <$50,000", "$50,000 and above",
)


def load_results(root):
    manifest = json.loads((root/"premium_run_manifest.json").read_text())
    file = root/"patient_premiums.csv.gz"
    if manifest["status"] != "complete" or hashlib.sha256(file.read_bytes()).hexdigest() != manifest["data_sha256"]:
        raise ValueError("Expected the full premium data recorded in the run manifest")
    data = pd.read_csv(file, dtype={"arm": "category"}, float_precision="round_trip")
    keys = ["seed", "arm", "month", "patient"]
    if (
        len(data) != manifest["record_count"]
        or data.duplicated(keys).any()
        or set(data["arm"]) != set(ARMS)
        or set(data["seed"]) != set(manifest["seeds"])
        or set(data["month"]) != set(range(manifest["months"]+1))
        or set(data["patient"]) != set(range(1, manifest["patients_per_market"]+1))
    ):
        raise ValueError("Expected each patient exactly once per seed, arm, and month")
    insured = data["insurer"].ne(0)
    effective = data["effective_premium_usd"]
    if (
        not np.isfinite(effective[insured]).all() or effective[insured].lt(0).any()
        or effective[~insured].notna().any()
    ):
        raise ValueError("Uninsured patients must have no recorded premium")
    return data, manifest


def bin_results(data, manifest, root):
    months = list(range(manifest["months"]+1))
    population = manifest["patients_per_market"] * len(manifest["seeds"])
    eligible = data["insurer"].ne(0)
    insured = data.loc[eligible, ["arm","month","effective_premium_usd"]].copy()
    premium = insured["effective_premium_usd"]
    insured["bin"] = np.where(premium.eq(0), 0, np.searchsorted(PRICE_CUTS, premium, side="right"))
    panels = {}
    bins, summaries = [], []
    for arm in ARMS:
        rows = insured[insured["arm"].eq(arm)]
        counts = rows.groupby(["bin", "month"]).size().unstack(fill_value=0).reindex(
            index=range(len(PRICE_LABELS)), columns=months, fill_value=0,
        )
        totals = counts.sum(axis=0)
        medians = rows.groupby("month")["effective_premium_usd"].median().reindex(months)
        if totals.gt(population).any():
            raise ValueError("A month contains more insured records than patients")
        shares = 100 * counts.to_numpy() / population
        panels[arm] = shares, totals, medians
        for j, month in enumerate(months):
            for i, label in enumerate(PRICE_LABELS):
                bins.append({
                    "arm":arm, "month":month, "premium_bin":label, "insured_patients":counts.iat[i,j],
                    "all_patients":population, "share_of_all_patients_pct":shares[i,j],
                })
            summaries.append({
                "arm":arm, "month":month, "insured_patients":totals[month],
                "population":population, "insured_pct":100*totals[month]/population,
                "uninsured_pct":100*(population-totals[month])/population,
                "median_effective_premium_usd":medians[month],
            })
    pd.DataFrame(bins).to_csv(root/"premium_heatmap_bins.csv", index=False, float_format="%.10g")
    pd.DataFrame(summaries).to_csv(root/"premium_monthly_summary.csv", index=False, float_format="%.10g")
    return panels


def plot(panels, manifest, root):
    n = len(manifest["seeds"])
    months = manifest["months"]
    settings = manifest["comparison_settings"]
    fonts = {font.name for font in fontManager.ttflist}
    edge = "#c5c5c5"
    plt.rcParams.update({
        "font.family": "Times New Roman" if "Times New Roman" in fonts else "DejaVu Serif",
        "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 12,
        "axes.edgecolor": edge, "axes.linewidth": .85, "axes.axisbelow": True,
        "text.color": "#262626", "axes.labelcolor": "#262626",
        "xtick.color": "#262626", "ytick.color": "#262626", "pdf.fonttype": 42,
    })
    maximum = max(shares.max() for shares, _, _ in panels.values())
    levels = np.arange(0, max(20, 10*np.ceil(maximum/10))+1, 10)
    ramp = LinearSegmentedColormap.from_list(
        "manuscript_blue", ["#e4eaf4", "#b5c4de", "#819ac4", "#4c72b0", "#365786"],
    )
    cmap = ListedColormap(ramp(np.linspace(0, 1, len(levels)-1)))
    norm = BoundaryNorm(levels, cmap.N, clip=True)

    fig, axes = plt.subplots(1, 2, figsize=(8.85, 4.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.192, right=.879, top=.876, bottom=.231, wspace=.095)
    for (arm, title), ax in zip(ARMS.items(), axes):
        shares, totals, medians = panels[arm]
        mesh = ax.pcolormesh(
            np.arange(-.5, months+1.5), np.arange(-.5, len(PRICE_LABELS)+.5),
            np.ma.masked_equal(shares,0), cmap=cmap, norm=norm, shading="flat", rasterized=True,
        )
        ax.axvline(settings["lock_in_rounds"]+.5, c="#bd713f", ls=":", lw=1.4)
        release = manifest["federation_settings"][arm]["fl_every_rounds"]
        if release <= months:
            ax.axvline(release+.5,c="#48845b",ls="--",lw=1.15)
        ax.set_title(title, pad=24)
        ax.set(xlim=(-.5,months+.5), ylim=(-.5,len(PRICE_LABELS)-.5),
               xticks=[0,30,60,90,120], xlabel="Simulated Month")
        ax.text(
            .5, 1.035, f"Month {months}: {totals[months]/(n*manifest['patients_per_market']):.1%} insured"
                        f" | median premium ${medians[months]:,.0f}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9, color="#315783",
        )
        ax.tick_params(length=3, width=.65)
        ax.grid(axis="x",color="#d9d9d9",alpha=.55,linewidth=.65)
        ax.hlines(np.arange(.5,len(PRICE_LABELS)-.5), -.5, months+.5, color="#dedede", lw=.42, zorder=2)
    tick_labels = [label.replace("$", r"\$") for label in PRICE_LABELS]
    axes[0].set_yticks(range(len(PRICE_LABELS)), tick_labels)
    axes[0].set_ylabel("Effective Premium Paid",labelpad=8)
    bar = fig.colorbar(mesh, cax=fig.add_axes([.903,.231,.018,.645]),
                        ticks=np.unique(np.append(levels[::2], levels[-1])))
    bar.set_label("Share of All Patients in Price Bin (%)",labelpad=7)
    bar.outline.set_edgecolor(edge)
    bar.outline.set_linewidth(.85)
    handles = [
        Line2D([], [], c="#bd713f", ls=":", lw=1.4, label="Regulation Begins"),
        Line2D([], [], c="#48845b", ls="--", lw=1.15, label="First Month after FL Release"),
    ]
    legend = fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.53,.073),ncol=2,
                        fontsize=9,frameon=True,fancybox=False,edgecolor=edge,framealpha=1)
    legend.get_frame().set_linewidth(.75)
    fig.text(.192,.034,f"{n} paired markets. Month 0 is the initial assignment. Uninsured patients have no premium.",
             fontsize=8.7)
    for suffix in (".pdf", ".png"):
        fig.savefig(root/("market_premium_heatmap"+suffix),dpi=300,facecolor="white")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=HERE/"results")
    args=parser.parse_args()
    data,manifest=load_results(args.results)
    plot(bin_results(data,manifest,args.results),manifest,args.results)


if __name__=="__main__":
    main()
