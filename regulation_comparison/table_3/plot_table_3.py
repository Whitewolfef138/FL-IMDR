#!/usr/bin/env python3
"""Render the reported Table 3 enrollment and accepted premiums."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.font_manager import fontManager
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

HERE = Path(__file__).resolve().parent
ARMS = ("Regulator (No FL)", "FL-IMDR (Proposed)")
LABELS = ("Regulation Alone", "Full FL-IMDR")
COLORS = ("#4c72b0", "#55a868")


def load_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    by_arm = {r["market_configuration"]:r for r in rows}
    if len(rows) != len(ARMS) or set(by_arm) != set(ARMS):
        raise ValueError("Expected the two reported Table 3 rows")
    return [by_arm[arm] for arm in ARMS]


def draw_panel(axis, values, annotations, title, axis_label):
    x = range(len(ARMS))
    axis.bar(x, values, color=COLORS, edgecolor="white", linewidth=.85, width=.54)
    high = max(values)
    for i, (y, annotation) in enumerate(zip(values, annotations)):
        axis.text(i, y+.044*high, annotation, ha="center", va="bottom", fontsize=10.6)
    axis.set(title=title, ylabel=axis_label, ylim=(0, high*1.23), xlim=(-.57, 1.57))
    axis.set_xticks(x, LABELS)
    axis.tick_params(length=3, width=.6)
    axis.grid(axis="y", color="#dddddd", linewidth=.64, alpha=.66)


def plot(rows, output):
    names = {font.name for font in fontManager.ttflist}
    plt.rcParams.update({
        "font.family":"Times New Roman" if "Times New Roman" in names else "DejaVu Serif",
        "font.size":10.5, "axes.titlesize":11.5, "axes.edgecolor":"#c5c5c5",
        "axes.linewidth":.85, "axes.axisbelow":True, "pdf.fonttype":42,
    })
    coverage = [float(row["insured_pct"]) for row in rows]
    prices = [float(row["accepted_price_usd_per_patient"]) for row in rows]
    spreads = [float(row["accepted_price_reported_spread_usd"]) for row in rows]
    uninsured = [100-value for value in coverage]
    fig, axes = plt.subplots(1,2,figsize=(8.15,3.12))
    fig.subplots_adjust(left=.112,right=.978,top=.843,bottom=.17,wspace=.325)
    draw_panel(axes[0],uninsured,[f"{v:g} ({c:g}% insured)" for v,c in zip(uninsured,coverage)],
               "(a) Patients Remaining Uninsured","Uninsured per 100 Patients")
    draw_panel(axes[1],prices,[f"${p:,.2f} ± {s:,.2f}" for p,s in zip(prices,spreads)],
               "(b) Accepted Premium per Patient","Reported Mean Premium (USD)")
    axes[1].yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    output.mkdir(parents=True,exist_ok=True)
    for ext in (".pdf",".png"):
        fig.savefig(output/("table_3_regulation_comparison"+ext),facecolor="white",dpi=300)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table",type=Path,default=HERE.parent/"results/table_3_comparison.csv")
    parser.add_argument("--output",type=Path,default=HERE.parent/"results")
    args=parser.parse_args()
    plot(load_rows(args.table),args.output)


if __name__=="__main__":
    main()
