# Supplementary patient premium distributions from the original simulator

[Heatmap PDF](results/market_premium_heatmap.pdf) · [PNG preview](results/market_premium_heatmap.png)

The heatmap shows effective premiums recorded for individual synthetic patients in 50 paired runs of the original FL-IMDR simulator. The four original simulator modules are verified against the submitted source at commit `644182fdb5384368458c8bbeb9897c971f9e6bfa`. The recorder observes patients after each original market round. It also records the initial assignment before month 1.

Each pair uses the same 100 patients, four insurers, model initialization, and starting contracts for 120 simulated months. Both arms begin regulation at month 6. Full FL-IMDR also uses the original risk-model federation and cross-insurer imitation. In that arm the first release is at the end of month 10. The original comparison uses Gaussian noise standard deviation 0.05 and clipping norm 1. The calibrated privacy ablation has its own run settings.

Each colored cell counts insured patients whose effective premium fell in a given price bin and divides by all 5,000 synthetic patients across the 50 markets. The two panels share the price bins and color scale. Price bands are categorical. The USD 0 bin contains fully subsidized or otherwise zero-price contracts. Uninsured patients have no premium and are excluded from the bins. The monthly summary includes their share separately.

- [Patient-level premium records](results/patient_premiums.csv.gz) contain the nominal and effective premiums, with blank premiums for uninsured patients.
- [Heatmap bin counts and percentages](results/premium_heatmap_bins.csv) give the values plotted in every cell.
- [Monthly summary](results/premium_monthly_summary.csv) contains enrollment and median effective premiums.
- [Run manifest](results/premium_run_manifest.json) records the settings, source hashes, and data fingerprint.

## Relation to the manuscript comparison

This rerun used a 90% enrollment target. Its patient-level records describe that experiment, and the median effective premiums in the heatmap use payments after vouchers. The [Table 3 comparison](../results/table_3_regulation_comparison.pdf) uses the manuscript's reported coverage and mean accepted premiums.

## Reproduce

Copy the full `regulation_comparison/` folder into the original FL-IMDR checkout. These scripts share the comparison runner in the parent folder.

```sh
python -m pip install -r regulation_comparison/requirements.txt
MPLBACKEND=Agg python regulation_comparison/premium_heatmap/run_premium_experiment.py --output /tmp/flimdr-patient-premiums --workers 4
python regulation_comparison/premium_heatmap/plot_premium_heatmap.py --results /tmp/flimdr-patient-premiums
```

Use a fresh output directory to record a new run. Pass `--original-code /path/to/original/FL-IMDR` to the run script to use the original simulator from a separate checkout. Omit `--results` from the plot command to regenerate the figure from the included data. Plotting reads the recorded premiums.
