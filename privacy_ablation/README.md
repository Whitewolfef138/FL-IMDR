# Privacy–utility ablation in the revised manuscript

## Manuscript results

The results in this folder correspond to Figure 9 and Table 4 of the manuscript. The 50 paired-seed experiment used the revised simulator with monthly contract expiry probability 1/12 and target-limited enrollment assistance. The reported means use months 111–120. Mean enrollment was 99.08% at zero noise and 96.97%–97.84% across the finite budgets.

- [Figure 9 PDF](results/privacy_utility_expiry_55.pdf) is the exact figure used in the manuscript.
- [Figure 9 data](results/figure_9_data.csv) contain the three plotted metrics, their bootstrap intervals, and zero-noise reference values.
- [Table 4 data](results/table_4_utility.csv) combine the privacy parameters and utility means and standard deviations.
- [Monthly utility](results/utility_monthly.csv) and [per-seed summaries](results/market_seed_summary.csv) provide the values behind the figure and table.
- [Full summaries](results/market_summary.csv), [privacy budgets](results/privacy_budget.csv), [release audit](results/privacy_releases.csv), and [run manifest](results/run_manifest.json) record the archived run.

Arm C is the zero-noise control. Arms F, E, and D correspond to ε = 0.5, 1, and 2. The zero-noise comparison is drawn as a reference line in each panel.

## Original-simulator scripts

The included Python scripts can run a new privacy ablation against the submitted simulator. The paper's archived Figure 9 and Table 4 data above were produced by the revised simulator identified in the run manifest.

```sh
python -m pip install -r privacy_ablation/requirements.txt
MPLBACKEND=Agg python privacy_ablation/run_privacy.py --output /tmp/flimdr-original-privacy --workers 4
python privacy_ablation/summarize_privacy.py --results /tmp/flimdr-original-privacy
```
