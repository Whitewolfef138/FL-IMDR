# Regulation alone and full FL-IMDR

## Manuscript Table 3

[Table 3 comparison figure](results/table_3_regulation_comparison.pdf) · [PNG preview](results/table_3_regulation_comparison.png) · [Reported Table 3 data](results/table_3_comparison.csv) · [Plotting script](table_3/plot_table_3.py)

The figure plots the values reported for regulation alone and full FL-IMDR. Enrollment is 96% and 98%, respectively. Mean accepted premiums are USD 214.48 and USD 234.45, with the spreads shown as printed in Table 3. Reported profit per insurer is USD 5,837 and USD 6,847. The figure and CSV are based on the manuscript's aggregate values. The patient-level records and exact run configuration behind Table 3 were unavailable in the workspace.

Regenerate this figure with `python regulation_comparison/table_3/plot_table_3.py` from the repository root.

## Supplementary original-simulator rerun

[Patient premium heatmap, run code, and data](premium_heatmap/README.md)

The heatmap uses individual effective premiums from 50 new paired markets with a 90% enrollment target. At month 120, enrollment was 90.44% with regulation alone and 90.54% with full FL-IMDR. The heatmap uses premiums paid after vouchers, and its endpoint labels are medians. Table 3 reports mean accepted prices.

**Averaging window.** Table 3's caption says it averages all 120 months. With five lock-in months at 10% enrollment, even full enrollment in the remaining 115 months would give an all-month average of at most 96.25%. Verifying the reported 98% requires the original enrollment series or its calculation window.

[Combined comparison and portfolio figure](results/regulation_comparison.pdf) · [PNG preview](results/regulation_comparison.png). Its top panels show Table 3 and its lower panels show the paired original-simulator experiment described below.

## Paired portfolio comparison

Panels (c) and (d) use a supplementary run of the submitted simulator. We paired seeds 101–150 and verified that the arms started with identical patient populations, insurer and governor model weights, and initial contracts. Regulation was active in both arms. The full implementation added the archived federated release and cross-insurer imitation. The archived risk release used a noise standard deviation of 0.05. The simulation records each insured patient once and follows each patient's fixed initial latent risk.

Insurer 1, the first configured risk-averse insurer, is the focal portfolio. Panel (c) shows the initial and month-120 risk distributions, weighting each of the 48 markets with a nonempty portfolio at all three snapshots equally. Risk percentiles use all 100 patients in that market at initialization. Panel (d) counts insured patients ranked above the 75th initial market percentile and averages the paired difference over all 50 seeds, including seeds with empty books. Its interval uses 20,000 bootstrap resamples of the paired seeds.

Insurer 1 averaged 21.18 upper-quartile-risk patients under each configuration. The mean paired difference was 0.00 patients per market, with a 95% interval of −0.10 to +0.12. The difference in the P90–P10 risk-percentile width was 0.01 percentile points, with a 95% interval of −0.09 to +0.11. The final risk distributions were nearly identical in this experiment.

- [Patient risk and ownership at initialization and month 120](results/portfolio_snapshots.csv)
- [Seed-level portfolio metrics for all four insurers](results/portfolio_seed_metrics.csv)
- [Paired differences and bootstrap intervals](results/portfolio_paired_effects.csv)
- [Risk-curve plot data](results/portfolio_risk_curves.csv)
- [Run settings and source hashes](results/portfolio_manifest.json)

## Reproduce

From the root of the original FL-IMDR repository with this folder installed:

```sh
python -m pip install -r regulation_comparison/requirements.txt
MPLBACKEND=Agg python regulation_comparison/run_portfolio_comparison.py --output /tmp/flimdr-portfolios --workers 4
python regulation_comparison/plot_comparison.py --results /tmp/flimdr-portfolios
```

Use a fresh output directory. Pass `--original-code /path/to/original/FL-IMDR` to the run script if the archived simulator is in a separate checkout. To regenerate the figure from the included data, pass `--results regulation_comparison/results` to the plot script.
