
# Replay the Algorithm

**Quantifying the Amplification of Random Early Advantage in Recommender Systems**

Bachelor's thesis — University of Helsinki, 2026

## Overview

This project investigates how recommender-system feedback loops amplify
stochastic early differences into persistent differences in item popularity.

Using the MovieLens 1M dataset, six recommendation conditions are compared
across 50 parallel simulation worlds with a fixed estimated preference
environment. Controlled two-item experiments examine the effects of
initial popularity advantages and feedback strength.

## Final Results (V2)

### Main Experiment

Mean results across 50 parallel worlds.

| Recommendation condition | CTR | Exposure Gini | Coverage | Spearman | Top-20 overlap | Popularity Gini |
|---|---:|---:|---:|---:|---:|---:|
| Random | 0.388 | 0.078 | 100% | 0.420 | 0.214 | 0.166 |
| Proportional popularity | 0.414 | 0.345 | 99.95% | 0.383 | 0.281 | 0.433 |
| Greedy popularity | 0.439 | 0.943 | 10.47% | 0.075 | 0.119 | 0.943 |
| CF (ε = 0) | 0.500 | 0.890 | 48.65% | 0.229 | 0.494 | 0.905 |
| CF (ε = 0.10) | 0.493 | 0.818 | 99.64% | 0.225 | 0.508 | 0.861 |
| CF (ε = 0.20) | 0.483 | 0.739 | 100% | 0.260 | 0.492 | 0.806 |

![Mean pairwise Spearman correlations for six recommendation conditions, with jackknife 95% confidence intervals](docs/figures/rank_reproducibility.png)

![Mean simulated CTR versus exposure Gini for six recommendation conditions, with 95% confidence intervals on both axes](docs/figures/ctr_vs_exposure_gini.png)

### Exposure Diversity

| Recommendation condition | Normalised entropy | Effective catalogue size |
|---|---:|---:|
| Random | 0.998 | 495.2 |
| Proportional popularity | 0.969 | 411.6 |
| Greedy popularity | 0.565 | 33.5 |
| CF (ε = 0) | 0.691 | 73.2 |
| CF (ε = 0.10) | 0.745 | 102.6 |
| CF (ε = 0.20) | 0.789 | 134.5 |

![Mean effective catalogue size for six recommendation conditions, with 95% confidence intervals](docs/figures/effective_catalogue_size.png)

### Controlled Early-Advantage Experiment

Tie-adjusted win probabilities under proportional popularity,
across 1,000 worlds per condition, as reported in the thesis.

| Initial advantage | Win probability |
|---:|---:|
| 0% | 47.7% |
| 1% | 50.75% |
| 5% | 62.05% |
| 10% | 73.85% |
| 20% | 89.9% |

### Feedback-Strength Experiment

Tie-adjusted win probabilities across 500 worlds per condition.

| Initial advantage | α = 0 | α = 0.5 | α = 1 | α = 1.5 | α = 2 |
|---:|---:|---:|---:|---:|---:|
| 0% | 0.488 | 0.477 | 0.456 | 0.452 | 0.450 |
| 1% | 0.488 | 0.487 | 0.490 | 0.490 | 0.508 |
| 5% | 0.488 | 0.553 | 0.601 | 0.646 | 0.678 |
| 10% | 0.488 | 0.613 | 0.719 | 0.798 | 0.852 |
| 20% | 0.488 | 0.714 | 0.892 | 0.968 | 0.988 |

Tied outcomes contribute half a win. Historical popularity counts
are excluded from the outcome measure.

## Key Findings

- Recommendation feedback can reinforce initial popularity advantages,
  even when items have identical response probabilities.
- The extent of reinforcement depends on the initial advantage
  and recommendation strategy.
- Introducing 10% exploration increases catalogue coverage from
  approximately 49% to 99.6%, with a CTR reduction of approximately
  0.75 percentage points.
- Greater exposure diversity does not necessarily improve
  ranking reproducibility.

## Detailed Results

The final experimental outputs are included in the repository.
No simulation execution is required to inspect these results.

### Main Experiment

- [All V2 results](results/final_comparison_v2/)
- [Experimental configuration](results/final_comparison_v2/config.json)
- [Summary metrics](results/final_comparison_v2/summary.csv)
- [World-level metrics](results/final_comparison_v2/world_metrics.csv)
- [Pairwise metrics](results/final_comparison_v2/pairwise_metrics.csv)
- [Paired comparisons](results/final_comparison_v2/paired_comparisons.csv)
- [Reproducibility confidence intervals](results/final_comparison_v2/reproducibility_ci.csv)
- [Analysis report](results/final_comparison_v2/analysis_report.txt)
- [Figures](results/final_comparison_v2/figures/)

### Exposure Diversity

- [Summary](results/final_comparison_v2/exposure_diversity/summary.csv)
- [World-level diversity metrics](results/final_comparison_v2/exposure_diversity/world_diversity_metrics.csv)
- [Paired differences](results/final_comparison_v2/exposure_diversity/paired_cf_differences.csv)
- [Analysis report](results/final_comparison_v2/exposure_diversity/analysis_report.txt)
- [Figures](results/final_comparison_v2/exposure_diversity/figures/)

### Controlled Experiments

- [Feedback-strength results](results/controlled_experiments/feedback_strength_results_parallel.csv)
- [Early-advantage experiment script](src/simulation/early_advantage_experiment.py)
- [Feedback-strength experiment script](src/simulation/feedback_strength_experiment.py)
- [Parallel verification script](verify_feedback_strength_parallel.py)

### Impression-Cap Robustness

- [All robustness results](results/impression_cap_robustness/)
- [Experimental configuration](results/impression_cap_robustness/config.json)
- [Summary](results/impression_cap_robustness/summary.csv)
- [Analysis summary](results/impression_cap_robustness/analysis_summary.csv)
- [Paired cap differences](results/impression_cap_robustness/paired_cap_differences.csv)
- [Analysis report](results/impression_cap_robustness/analysis_report.txt)
- [Figures](results/impression_cap_robustness/figures/)

## Repository Structure

```text
replay-algorithm/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── recommenders/
│   └── simulation/
├── results/
│   ├── final_comparison_v2/
│   ├── controlled_experiments/
│   └── impression_cap_robustness/
├── verify_feedback_strength_parallel.py
├── requirements.txt
└── README.md
```

## Reproducing the Experiments

### 1. Environment Setup

The archived project environment uses Python 3.12.5.
Dependency versions are recorded in `requirements.txt`.

```powershell
git clone https://github.com/Nightshade23x/replay-algorithm.git
cd replay-algorithm

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

On Linux or macOS, activate the environment using:

```bash
source .venv/bin/activate
```

### 2. Dataset Preparation

Download the MovieLens 1M dataset from GroupLens:

https://grouplens.org/datasets/movielens/1m/

Extract the dataset into the following directory:

```text
data/raw/ml-1m/
├── ratings.dat
├── movies.dat
└── users.dat
```

The raw dataset is not distributed with this repository.

Validate the dataset and construct the preference environment:

```bash
python -m src.data.load_movielens
python -m src.data.build_movielens_preferences
```

The preference construction script selects 500 users and 500 movies
and constructs a fixed estimated preference matrix using
30-dimensional truncated SVD.

The generated preference matrix is stored at:

`data/processed/movielens_preferences.npz`

### 3. Main Experiment

Optional smoke test:

```bash
python -m src.evaluation.run_final_comparison --smoke
```

Run the full experiment:

```bash
python -m src.evaluation.run_final_comparison
python -m src.evaluation.analyze_final_results
python -m src.evaluation.analyze_exposure_diversity
```

Results are written to `results/final_comparison_v2/`.

### 4. Controlled Experiments

Early-advantage experiment:

```bash
python -m src.simulation.early_advantage_experiment
```

Feedback-strength experiment:

```bash
python -m src.simulation.feedback_strength_experiment
```

Alternatively, the parallel verification script reproduces
the feedback-strength experiment and exports a CSV file:

```bash
python verify_feedback_strength_parallel.py
```

### 5. Impression-Cap Robustness

```bash
python -m src.evaluation.run_impression_cap_robustness
python -m src.evaluation.analyze_impression_cap_robustness
```

Results are written to `results/impression_cap_robustness/`.

The full simulations may be computationally demanding.
Rerunning experiments may overwrite the corresponding
archived result files.

## Experimental Configuration

| Parameter | Value |
|---|---:|
| Users | 500 |
| Movies | 500 |
| Main experiment worlds | 50 |
| Base random seed | 2026 |
| Warm-up interactions | 5,000 |
| Evaluation interactions | 25,000 |
| Candidate pool size | 50 |
| Maximum impressions per user–item pair | 3 |
| CF latent dimensions | 16 |
| CF learning rate | 0.04 |
| CF regularisation | 0.002 |
| Exploration rates | 0, 0.10, 0.20 |

Additional settings are available in the experimental
configuration files.

## Reproducibility Notes

The thesis results are archived at commit [`7472356`](https://github.com/Nightshade23x/replay-algorithm/commit/7472356a0d19e353ec4b4f3a81ed1cb4232698d0). README figures are presentation-only exports of the archived CSVs. Regenerate them with `python generate_readme_figures.py`; the original result files are unchanged.

The simulations use predefined random seeds, fixed estimated
preferences and matched stochastic inputs where applicable.

The archived result files correspond to the final thesis
experiments. Numerical reproduction may depend on the Python
environment, dependency versions and numerical libraries used.
The requirements file records the environment available at
the time of repository finalisation.


## Controlled-Experiment Uncertainty and Theoretical Analysis

The original controlled experiments were replayed using
the same simulation functions, parameters and random seeds
to recover world-level outcomes. All five reported
early-advantage estimates and all 25 archived feedback-strength
conditions were reproduced.

### Early-Advantage Uncertainty

Tie-adjusted win probabilities under proportional popularity
across 1,000 worlds per condition.

| Initial advantage | Win probability | Approximate 95% CI |
|---:|---:|---:|
| 0% | 0.4770 | [0.4460, 0.5080] |
| 1% | 0.5075 | [0.4765, 0.5385] |
| 5% | 0.6205 | [0.5904, 0.6506] |
| 10% | 0.7385 | [0.7112, 0.7658] |
| 20% | 0.8990 | [0.8803, 0.9177] |

All four paired confidence intervals comparing positive
initial advantages with the zero-advantage condition
exclude zero.

For a 1% initial advantage, the paired increase is 0.0305
with a 95% confidence interval of [0.0201, 0.0409].
However, the individual confidence interval for win
probability includes 0.5.

### Feedback-Strength Uncertainty

For a 20% initial advantage, increasing the feedback
exponent from 0 to 2 increases the tie-adjusted win
probability from 0.488 to 0.988.

The paired difference is 0.500, with an approximate
95% confidence interval of [0.4559, 0.5441].

Confidence intervals are calculated using Student's
t-distribution applied to world-level win scores or
matched differences. They are approximate, pointwise
intervals without adjustment for multiple comparisons.

The linear-reinforcement conditions in the feedback-strength
experiment reuse the first 500 corresponding worlds of
the early-advantage experiment. They are therefore not
independent replications.

### Theoretical Popularity Difference

Under linear reinforcement, the prior-adjusted relative
popularity share is a martingale. Nevertheless, the expected
signed popularity difference can increase.

For an initial prior-adjusted share s0 and T future
interactions, the expected future positive-response
difference is:

    E[F_A - F_B] = (T / 2) * (2 * s0 - 1)

The theoretical expectations are compared with the
observed means across 1,000 simulation worlds.

| Initial advantage | Theoretical difference | Observed difference | Observed 95% CI |
|---:|---:|---:|---:|
| 0% | 0.00 | -9.44 | [-20.70, 1.82] |
| 1% | 12.32 | 3.20 | [-8.05, 14.45] |
| 5% | 60.39 | 51.91 | [40.79, 63.04] |
| 10% | 117.92 | 110.44 | [99.49, 121.39] |
| 20% | 225.23 | 219.93 | [209.20, 230.67] |

All five theoretical expectations lie within their
corresponding pointwise confidence intervals. The
conditions share random seeds and should not be treated
as independent validation experiments.

### Archived Analysis Files

- [Early-advantage world outcomes](results/controlled_experiments/uncertainty/early_advantage_worlds.csv)
- [Early-advantage confidence intervals](results/controlled_experiments/uncertainty/early_advantage_uncertainty.csv)
- [Early-advantage paired comparisons](results/controlled_experiments/uncertainty/early_advantage_paired.csv)
- [Feedback-strength world outcomes](results/controlled_experiments/uncertainty/feedback_strength_worlds.csv)
- [Feedback-strength confidence intervals](results/controlled_experiments/uncertainty/feedback_strength_uncertainty.csv)
- [Feedback-strength paired comparisons](results/controlled_experiments/uncertainty/feedback_strength_paired.csv)
- [Theoretical and observed popularity differences](results/controlled_experiments/uncertainty/absolute_popularity_analysis.csv)

### Reproducing the Additional Analyses

Run a smoke test:

```bash
python analyze_controlled_uncertainty.py --smoke
```

Replay the controlled experiments and calculate uncertainty:

```bash
python analyze_controlled_uncertainty.py --workers 8
```

Compare theoretical and observed popularity differences:

```bash
python analyze_absolute_popularity.py
```

The theoretical analysis reads the archived world-level
outcomes and does not execute additional simulations.

Results are written to:

    results/controlled_experiments/uncertainty/

Temporary checkpoints are used to support interrupted
executions. These checkpoints are not required to inspect
the archived final results.

Rerunning the analysis may overwrite its corresponding
output files.
