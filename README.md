

# FL-IMDR

**Federated Learning for Insurance Market Modeling with a Dynamic Regulator**

[![Scientific Code](https://img.shields.io/badge/Scientific%20Code-254263?style=flat-square)](#experiments-and-saved-results)
[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](#quick-start)
[![PyTorch](https://img.shields.io/badge/PyTorch-B63A22?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![JupyterLab](https://img.shields.io/badge/JupyterLab-A9440A?style=flat-square&logo=jupyter&logoColor=white)](Update-2.ipynb)

[Quick start](#quick-start) · [Simulator](#how-the-simulator-works) · [Experiments and results](#experiments-and-saved-results) · [Citation](#reproducibility-and-citation)


FL-IMDR simulates a competitive health insurance market in which patients choose among offers, insurers learn from their portfolios, and a regulator uses tax-funded vouchers and enrollment rules to improve access. Insurers can collaborate on a shared risk model through federated learning while keeping patient records in their local portfolios.

The simulator follows the feedback loop between learning and market participation. An insurer's risk estimates affect the prices and coverage it offers. Those offers influence who enrolls, and the resulting portfolio supplies data for the next round of training. The repository contains the main simulator, controlled comparisons, and saved results for a synthetic market.

## Quick start

Clone the repository and start JupyterLab from the checkout root. Python 3.12 is a suitable starting point. PyTorch can run on CPU for these experiments.

```bash
git clone https://github.com/Whitewolfef138/FL-IMDR.git
cd FL-IMDR
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas 'matplotlib>=3.9,<4' seaborn scipy numba torch jupyterlab ipykernel
jupyter lab Update-2.ipynb
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. Run the notebook cells in order with the virtual environment selected as the kernel. The notebook includes patient and claims diagnostics, market simulations, and plots for enrollment, premiums, insurer outcomes, and learning. It imports the simulator modules from the repository root. [Main simulation notebook](Update-2.ipynb)

## How the simulator works

| Component | Role |
| --- | --- |
| [Patient model](patient_model.py) | Generates synthetic patient histories, risk, claims, spending limits, and coverage needs. |
| [Insurer model](insurance_model.py) | Trains risk, coverage, and premium networks and generates offers using insurer-specific settings. |
| [Regulator model](governor_model.py) | Learns a score for coverage and affordability, allocates vouchers, and coordinates periodic aggregation of insurer risk models. |
| [Market loop](market_model.py) | Runs offer selection, enrollment, claims, insurer learning, regulatory intervention, and scheduled federation. |
| [Visualization](market_viz.py) | Plots market outcomes and learning diagnostics over time. |

The submitted simulator can clip insurer risk-model updates and add Gaussian noise at aggregation. Its notebook exposes the noise scale directly. The accounted privacy experiment below specifies a release schedule and fits the noise scale to a target privacy budget.

## Experiments and saved results

| Package | What it contains | Start here |
| --- | --- | --- |
| Privacy–utility ablation | Manuscript Table 4 and its privacy–utility plot. Includes an accounted ablation runner for the submitted simulator. | [Package guide](privacy_ablation/README.md) |
| Regulation comparison | Manuscript Table 3 plot, paired regulation-only and full FL-IMDR portfolio runs, and a patient-level premium heatmap. | [Package guide](regulation_comparison/README.md) |
| Mechanism comparison | A controlled comparison of a welfare planner, a Bayesian direct mechanism, and an FL-IMDR regulator with restricted decision authority. | [Package guide](FL_IMDR_mechanism_comparison_package/README.md) |
| Numerical comparison | FL-IMDR and five study-aligned comparators evaluated in a shared synthetic market. | [Package guide](fl_imdr_numerical_comparison%202/README.md) |
| Sensitivity appendix | One-at-a-time parameter sweeps using a compact Numba implementation. | [Notebook](FL_IMDR_Sensitivity_Appendix_Package/FL_IMDR_Sensitivity_Appendix.ipynb) · [Executed notebook](FL_IMDR_Sensitivity_Appendix_Package/FL_IMDR_Sensitivity_Appendix_executed.ipynb) |
| DP-impact appendix | A controlled risk-learning experiment with a sweep over the Gaussian noise scale. | [Notebook](FL_IMDR_DP_Impact_Appendix_Package/FL_IMDR_DP_Impact_Appendix.ipynb) · [Executed notebook](FL_IMDR_DP_Impact_Appendix_Package/FL_IMDR_DP_Impact_Appendix_executed.ipynb) |

### Privacy–utility ablation

The saved manuscript results come from 50 paired seeds (101–150), each with 100 synthetic patients, four insurers, and 120 monthly rounds. Contracts expired with a monthly probability of 1/12, and enrollment assistance was limited to a 90% target. Table 4 averages outcomes over months 111–120. [Run manifest](privacy_ablation/results/run_manifest.json)

| Target ε | Gaussian noise SD per coordinate | Holdout risk MSE | Enrolled | HHI |
| ---: | ---: | ---: | ---: | ---: |
| Zero-noise control | 0 | 0.001517 | 99.08% | 0.738 |
| 0.5 | 73.4897 | 0.460617 | 97.84% | 0.698 |
| 1 | 37.0657 | 0.466506 | 96.97% | 0.659 |
| 2 | 18.8459 | 0.479420 | 97.36% | 0.629 |

HHI is the Herfindahl–Hirschman Index of insurer enrollment shares. For the finite budgets, the clipping norm was $C=1$, insurer participation was $q=1$, and $\delta=10^{-6}$. The Rényi differential privacy accountant composes 12 Gaussian releases, one every 10 months, with a sensitivity bound of $2C$ under replacement of a patient's complete input. The budget applies to the sequence of released global risk-model checkpoints under a trusted coordinator and a fixed insurer roster and schedule. The saved synthetic run exports utility summaries and release audit records. [Privacy parameters](privacy_ablation/results/privacy_budget.csv) · [Release audit](privacy_ablation/results/privacy_releases.csv) · [Accountant source](privacy_ablation/privacy_accounting.py)

[Table 4 data](privacy_ablation/results/table_4_utility.csv) · [Privacy–utility plot](privacy_ablation/results/privacy_utility_expiry_55.pdf) · [Plot data](privacy_ablation/results/figure_9_data.csv) · [Per-seed summaries](privacy_ablation/results/market_seed_summary.csv) · [Monthly utility](privacy_ablation/results/utility_monthly.csv)

The manifest identifies the revised simulator that produced the saved manuscript files. The public runner below starts a separate accounted experiment using the submitted simulator at the repository root. It writes its own budget, monthly records, summary, and plot to a fresh output directory.

```bash
python -m pip install -r privacy_ablation/requirements.txt
MPLBACKEND=Agg python privacy_ablation/run_privacy.py \
  --output /tmp/flimdr-original-privacy --workers 4
python privacy_ablation/summarize_privacy.py \
  --results /tmp/flimdr-original-privacy
```

### Regulation alone and full FL-IMDR

[![Table 3 comparison of enrollment and accepted premiums for regulation alone and full FL-IMDR](regulation_comparison/results/table_3_regulation_comparison.png)](regulation_comparison/results/table_3_regulation_comparison.pdf)

The Table 3 plot rebuilds the reported aggregates. In that table, enrollment was 96% with regulation alone and 98% with full FL-IMDR. Mean accepted prices were USD 214.48 and USD 234.45, respectively, and mean profit per insurer was USD 5,837 and USD 6,847. See the package guide for the qualification about the original enrollment averaging window. [Reported values](regulation_comparison/results/table_3_comparison.csv) · [Figure](regulation_comparison/results/table_3_regulation_comparison.pdf) · [Averaging-window note](regulation_comparison/README.md#supplementary-original-simulator-rerun)

```bash
python regulation_comparison/table_3/plot_table_3.py \
  --output /tmp/flimdr-table-3
```

The portfolio and premium supplements each use 50 paired markets with matched starting populations, model initialization, and contracts. Regulation operates in both arms. Full FL-IMDR adds the archived risk-model federation and cross-insurer imitation. The portfolio analysis tracks patients by initial risk percentile. The heatmap shows individual premiums paid after vouchers. Its share in each price bin uses the entire synthetic patient population as the denominator. Month-120 enrollment in the heatmap run was 90.44% and 90.54%, respectively, under a 90% enrollment target. [Portfolio run manifest](regulation_comparison/results/portfolio_manifest.json) · [Paired portfolio effects](regulation_comparison/results/portfolio_paired_effects.csv) · [Premium heatmap](regulation_comparison/premium_heatmap/results/market_premium_heatmap.pdf) · [Premium records](regulation_comparison/premium_heatmap/results/patient_premiums.csv.gz)

```bash
python -m pip install -r regulation_comparison/requirements.txt
MPLBACKEND=Agg python regulation_comparison/run_portfolio_comparison.py \
  --output /tmp/flimdr-portfolios --workers 4
python regulation_comparison/plot_comparison.py \
  --results /tmp/flimdr-portfolios

MPLBACKEND=Agg python regulation_comparison/premium_heatmap/run_premium_experiment.py \
  --output /tmp/flimdr-patient-premiums --workers 4
python regulation_comparison/premium_heatmap/plot_premium_heatmap.py \
  --results /tmp/flimdr-patient-premiums
```

### Mechanism comparison

This appendix uses common synthetic patient trajectories to compare three ways of allocating decision authority. A central welfare planner sets contracts and assignments. A Bayesian direct mechanism uses reported patient types and transfer rules. The FL-IMDR surrogate leaves offers and choices to insurers and patients and intervenes through restricted regulatory variables. The override residual measures how much each counterfactual replaces decentralized decisions. The default uses 50 paired seeds, 100 patients, four insurers, and 120 months. [Aggregate results](FL_IMDR_mechanism_comparison_package/outputs/aggregate_results.csv) · [Override residual plot](FL_IMDR_mechanism_comparison_package/outputs/figure_2_override_residual.pdf) · [Appendix table](FL_IMDR_mechanism_comparison_package/outputs/appendix_results_table.tex)

```bash
(
  cd FL_IMDR_mechanism_comparison_package
  python -m pip install -r requirements.txt
  python run_experiment.py --seeds 50 --output-dir /tmp/flimdr-mechanisms
)
```

### Numerical comparison

The benchmark implements five study-aligned comparators based on Dong and Quan, Richman et al., Piontkowski, Xin et al., and Sun et al. It runs them alongside FL-IMDR on common synthetic markets. The calibration matches the FL-IMDR reference row's premium, profit, cash-back, and regulator-score targets. It applies the same premium and profit scale factors to all methods within a seed, plus a common cash-back scale and regulator-score shift. The uncalibrated results and factors are included so readers can trace the effect of calibration. [Benchmark manifest](fl_imdr_numerical_comparison%202/results/run_manifest.json) · [Uncalibrated outcomes](fl_imdr_numerical_comparison%202/results/uncalibrated_run_level_metrics.csv) · [Calibration factors](fl_imdr_numerical_comparison%202/results/reference_calibration_factors.csv) · [Paired Wilcoxon–Holm comparisons](fl_imdr_numerical_comparison%202/results/paired_wilcoxon_holm.csv) · [Comparator references](fl_imdr_numerical_comparison%202/paper_insert/comparison_references.bib)

```bash
(
  cd "fl_imdr_numerical_comparison 2"
  python -m pip install -r requirements.txt
  python run_comparison.py --seeds 50 --start-seed 101 \
    --months 120 --patients 100 --insurers 4 --output /tmp/flimdr-numerical
)
```

For a shorter execution check, use `--seeds 3 --months 20` with a fresh output path.

### Sensitivity and DP-impact appendices

The **sensitivity appendix** varies the tax rate, enrollment target, federation interval, Gaussian noise scale, imitation weight, and enrollment-gap response one at a time. It uses 30 common seeds per setting, summarizes the final 10 rounds, and includes paired Wilcoxon tests with Holm adjustment. [Experiment notes](FL_IMDR_Sensitivity_Appendix_Package/fl_imdr_sensitivity_appendix/README.txt) · [Sensitivity summary](FL_IMDR_Sensitivity_Appendix_Package/fl_imdr_sensitivity_appendix/sensitivity_summary.csv)

The **DP-impact appendix** isolates risk-model learning from the price and coverage networks. It examines risk prediction, convergence, and disparities at prescribed noise scales. Use the privacy–utility ablation above for results indexed by accounted privacy budgets. [Experiment notes](FL_IMDR_DP_Impact_Appendix_Package/dp_fedavg_appendix/README.txt) · [DP-impact summary](FL_IMDR_DP_Impact_Appendix_Package/dp_fedavg_appendix/dp_summary.csv)

Open each notebook from its package directory. In the sensitivity notebook's final plotting and export cell, set `ROOT = Path.cwd()` so it reads the CSVs generated by the preceding cells. The executed notebooks show the saved results and cell outputs.

## Reproducibility and citation

- Record the Git commit, Python and library versions, seed range, and run parameters when citing a result. Use the saved manifest and reporting window for the specific experiment.
- Run the shell examples from the repository root. The original-simulator runners check the supplied source against the submitted module fingerprints. The `--original-code` option accepts a separate checkout of those modules.
- Use fresh output paths for new runs. The examples use `/tmp` on macOS and Linux. Substitute a writable path for your platform and set `--workers 1` for serial execution.
- If a notebook import fails, check that Jupyter is using the virtual environment and that the notebook was opened from the directory containing its companion modules.

If you use FL-IMDR, cite the accompanying manuscript and include a permalink to the source revision or experiment package. For questions or reproduction issues, include the command, commit, Python version, and the relevant manifest or traceback. [GitHub repository](https://github.com/Whitewolfef138/FL-IMDR) · [Issue tracker](https://github.com/Whitewolfef138/FL-IMDR/issues)
