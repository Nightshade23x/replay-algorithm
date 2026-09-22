from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import t


# ---------------------------------------------------------
# TERMINAL ENCODING
# ---------------------------------------------------------

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(
        encoding="utf-8",
        errors="replace",
    )


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "final_comparison_v2"
)

ITEM_PATH = (
    RESULTS_DIR
    / "item_outcomes.npz"
)

OUTPUT_DIR = (
    RESULTS_DIR
    / "exposure_diversity"
)

FIGURE_DIR = (
    OUTPUT_DIR
    / "figures"
)


# ---------------------------------------------------------
# DISPLAY ORDER
# ---------------------------------------------------------

ALGORITHM_ORDER = [
    "random",
    "proportional_popularity",
    "greedy_popularity",
    "cf_e00",
    "cf_e10",
    "cf_e20",
]

DISPLAY_NAMES = {
    "random":
        "Random",

    "proportional_popularity":
        "Proportional popularity",

    "greedy_popularity":
        "Greedy popularity",

    "cf_e00":
        "CF (eps=0)",

    "cf_e10":
        "CF (eps=0.10)",

    "cf_e20":
        "CF (eps=0.20)",
}


# ---------------------------------------------------------
# ENTROPY METRICS
# ---------------------------------------------------------

def diversity_metrics(
    counts,
    catalogue_size,
):
    """
    Calculate Shannon entropy-based diversity metrics.

    counts:
        Exposure counts for one algorithm in one world.

    catalogue_size:
        Total number of items in the simulated catalogue.

    Normalized entropy is divided by log(catalogue_size),
    so zero-exposure items remain part of the reference
    catalogue.

    Effective catalogue size = exp(H), also known as the
    Hill number of order 1.
    """

    counts = np.asarray(
        counts,
        dtype=float,
    )

    total = counts.sum()

    if total <= 0:

        return {
            "entropy":
                np.nan,

            "normalized_entropy":
                np.nan,

            "effective_catalogue_size":
                np.nan,

            "effective_catalogue_fraction":
                np.nan,

            "observed_coverage":
                0.0,
        }

    probabilities = (
        counts
        / total
    )

    positive = (
        probabilities[
            probabilities > 0
        ]
    )

    entropy = -np.sum(
        positive
        * np.log(
            positive
        )
    )

    maximum_entropy = np.log(
        catalogue_size
    )

    normalized_entropy = (
        entropy
        / maximum_entropy
    )

    effective_catalogue_size = (
        np.exp(
            entropy
        )
    )

    effective_catalogue_fraction = (
        effective_catalogue_size
        / catalogue_size
    )

    observed_coverage = (
        np.count_nonzero(
            counts
        )
        / catalogue_size
    )

    return {
        "entropy":
            entropy,

        "normalized_entropy":
            normalized_entropy,

        "effective_catalogue_size":
            effective_catalogue_size,

        "effective_catalogue_fraction":
            effective_catalogue_fraction,

        "observed_coverage":
            observed_coverage,
    }


# ---------------------------------------------------------
# CONFIDENCE INTERVAL
# ---------------------------------------------------------

def mean_ci(
    values,
):

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        ~np.isnan(
            values
        )
    ]

    n = len(
        values
    )

    if n == 0:

        return {
            "n":
                0,

            "mean":
                np.nan,

            "std":
                np.nan,

            "ci_low":
                np.nan,

            "ci_high":
                np.nan,
        }

    mean = (
        values.mean()
    )

    if n == 1:

        return {
            "n":
                1,

            "mean":
                mean,

            "std":
                0.0,

            "ci_low":
                mean,

            "ci_high":
                mean,
        }

    std = values.std(
        ddof=1
    )

    standard_error = (
        std
        / np.sqrt(
            n
        )
    )

    critical = t.ppf(
        0.975,
        df=n - 1,
    )

    margin = (
        critical
        * standard_error
    )

    return {
        "n":
            n,

        "mean":
            mean,

        "std":
            std,

        "ci_low":
            mean - margin,

        "ci_high":
            mean + margin,
    }


# ---------------------------------------------------------
# PAIRED DIFFERENCE
# ---------------------------------------------------------

def paired_difference(
    metrics_df,
    baseline,
    comparison,
    metric,
):

    baseline_df = (
        metrics_df[
            metrics_df[
                "algorithm"
            ]
            == baseline
        ][
            [
                "world",
                metric,
            ]
        ]
        .rename(
            columns={
                metric:
                    "baseline_value"
            }
        )
    )

    comparison_df = (
        metrics_df[
            metrics_df[
                "algorithm"
            ]
            == comparison
        ][
            [
                "world",
                metric,
            ]
        ]
        .rename(
            columns={
                metric:
                    "comparison_value"
            }
        )
    )

    merged = baseline_df.merge(
        comparison_df,
        on="world",
        how="inner",
    )

    differences = (
        merged[
            "comparison_value"
        ]
        -
        merged[
            "baseline_value"
        ]
    ).to_numpy()

    n = len(
        differences
    )

    mean_difference = (
        differences.mean()
    )

    std_difference = (
        differences.std(
            ddof=1
        )
    )

    standard_error = (
        std_difference
        / np.sqrt(
            n
        )
    )

    critical = t.ppf(
        0.975,
        df=n - 1,
    )

    margin = (
        critical
        * standard_error
    )

    return {
        "baseline":
            baseline,

        "comparison":
            comparison,

        "metric":
            metric,

        "num_worlds":
            n,

        "mean_difference":
            mean_difference,

        "std_difference":
            std_difference,

        "ci_low":
            mean_difference
            - margin,

        "ci_high":
            mean_difference
            + margin,
    }


# ---------------------------------------------------------
# BUILD PER-WORLD TABLE
# ---------------------------------------------------------

def build_world_metrics(
    algorithm_names,
    exposure_counts,
):

    num_algorithms = (
        exposure_counts.shape[0]
    )

    num_worlds = (
        exposure_counts.shape[1]
    )

    catalogue_size = (
        exposure_counts.shape[2]
    )

    rows = []

    for algorithm_index in range(
        num_algorithms
    ):

        algorithm = str(
            algorithm_names[
                algorithm_index
            ]
        )

        for world in range(
            num_worlds
        ):

            metrics = (
                diversity_metrics(
                    exposure_counts[
                        algorithm_index,
                        world,
                    ],
                    catalogue_size,
                )
            )

            rows.append(
                {
                    "algorithm":
                        algorithm,

                    "display_name":
                        DISPLAY_NAMES.get(
                            algorithm,
                            algorithm,
                        ),

                    "world":
                        world,

                    "catalogue_size":
                        catalogue_size,

                    **metrics,
                }
            )

    return pd.DataFrame(
        rows
    )


# ---------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------

def build_summary(
    metrics_df,
):

    metric_columns = [
        "entropy",
        "normalized_entropy",
        "effective_catalogue_size",
        "effective_catalogue_fraction",
        "observed_coverage",
    ]

    rows = []

    for algorithm in (
        ALGORITHM_ORDER
    ):

        condition = metrics_df[
            metrics_df[
                "algorithm"
            ]
            == algorithm
        ]

        row = {
            "algorithm":
                algorithm,

            "display_name":
                DISPLAY_NAMES[
                    algorithm
                ],

            "num_worlds":
                len(
                    condition
                ),
        }

        for metric in (
            metric_columns
        ):

            stats = mean_ci(
                condition[
                    metric
                ].to_numpy()
            )

            row[
                f"{metric}_mean"
            ] = stats[
                "mean"
            ]

            row[
                f"{metric}_std"
            ] = stats[
                "std"
            ]

            row[
                f"{metric}_ci_low"
            ] = stats[
                "ci_low"
            ]

            row[
                f"{metric}_ci_high"
            ] = stats[
                "ci_high"
            ]

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


# ---------------------------------------------------------
# PAIRED CF COMPARISONS
# ---------------------------------------------------------

def build_paired_comparisons(
    metrics_df,
):

    comparisons = [
        (
            "cf_e00",
            "cf_e10",
        ),
        (
            "cf_e00",
            "cf_e20",
        ),
        (
            "cf_e10",
            "cf_e20",
        ),
    ]

    metrics = [
        "normalized_entropy",
        "effective_catalogue_size",
        "effective_catalogue_fraction",
    ]

    rows = []

    for baseline, comparison in (
        comparisons
    ):

        for metric in metrics:

            rows.append(
                paired_difference(
                    metrics_df=(
                        metrics_df
                    ),
                    baseline=(
                        baseline
                    ),
                    comparison=(
                        comparison
                    ),
                    metric=(
                        metric
                    ),
                )
            )

    return pd.DataFrame(
        rows
    )


# ---------------------------------------------------------
# BAR PLOT
# ---------------------------------------------------------

def plot_metric(
    summary_df,
    metric,
    xlabel,
    title,
    filename,
):

    condition = (
        summary_df.copy()
    )

    condition[
        "algorithm"
    ] = pd.Categorical(
        condition[
            "algorithm"
        ],
        categories=(
            ALGORITHM_ORDER
        ),
        ordered=True,
    )

    condition = (
        condition
        .sort_values(
            "algorithm"
        )
        .reset_index(
            drop=True
        )
    )

    labels = (
        condition[
            "display_name"
        ].to_numpy()
    )

    means = (
        condition[
            f"{metric}_mean"
        ].to_numpy()
    )

    low = (
        condition[
            f"{metric}_ci_low"
        ].to_numpy()
    )

    high = (
        condition[
            f"{metric}_ci_high"
        ].to_numpy()
    )

    positions = np.arange(
        len(
            labels
        )
    )

    fig, ax = plt.subplots(
        figsize=(
            9,
            5.5,
        )
    )

    ax.barh(
        positions,
        means,
        xerr=[
            np.maximum(
                0.0,
                means - low,
            ),
            np.maximum(
                0.0,
                high - means,
            ),
        ],
        capsize=4,
    )

    ax.set_yticks(
        positions
    )

    ax.set_yticklabels(
        labels
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        xlabel
    )

    ax.set_title(
        title
    )

    ax.grid(
        axis="x",
        alpha=0.25,
    )

    fig.tight_layout()

    output_path = (
        FIGURE_DIR
        / filename
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )

    print(
        f"Saved: "
        f"{output_path}"
    )


# ---------------------------------------------------------
# REPORT
# ---------------------------------------------------------

def build_report(
    summary_df,
    paired_df,
):

    display = (
        summary_df[
            [
                "display_name",
                "normalized_entropy_mean",
                "effective_catalogue_size_mean",
                "effective_catalogue_fraction_mean",
                "observed_coverage_mean",
            ]
        ]
        .copy()
    )

    lines = []

    lines.append(
        "V2 EXPOSURE DIVERSITY ANALYSIS"
    )

    lines.append(
        "=" * 72
    )

    lines.append(
        ""
    )

    lines.append(
        "SUMMARY"
    )

    lines.append(
        "-" * 72
    )

    lines.append(
        display.to_string(
            index=False
        )
    )

    lines.append(
        ""
    )

    lines.append(
        "PAIRED CF DIFFERENCES"
    )

    lines.append(
        "Positive difference means comparison - baseline."
    )

    lines.append(
        "-" * 72
    )

    lines.append(
        paired_df.to_string(
            index=False
        )
    )

    return "\n".join(
        lines
    )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------
    # LOAD SAVED V2 ITEM OUTCOMES
    # -----------------------------------------------------

    data = np.load(
        ITEM_PATH,
        allow_pickle=False,
    )

    algorithm_names = (
        data[
            "algorithm_names"
        ]
    )

    exposure_counts = (
        data[
            "exposure_counts"
        ]
    )

    print(
        "============================================================"
    )

    print(
        "V2 EXPOSURE DIVERSITY ANALYSIS"
    )

    print(
        "============================================================"
    )

    print(
        f"Algorithms: "
        f"{exposure_counts.shape[0]}"
    )

    print(
        f"Worlds: "
        f"{exposure_counts.shape[1]}"
    )

    print(
        f"Catalogue items: "
        f"{exposure_counts.shape[2]}"
    )

    print()

    # -----------------------------------------------------
    # ANALYSIS
    # -----------------------------------------------------

    metrics_df = (
        build_world_metrics(
            algorithm_names=(
                algorithm_names
            ),
            exposure_counts=(
                exposure_counts
            ),
        )
    )

    summary_df = (
        build_summary(
            metrics_df
        )
    )

    paired_df = (
        build_paired_comparisons(
            metrics_df
        )
    )

    # -----------------------------------------------------
    # SAVE TABLES
    # -----------------------------------------------------

    metrics_path = (
        OUTPUT_DIR
        / "world_diversity_metrics.csv"
    )

    summary_path = (
        OUTPUT_DIR
        / "summary.csv"
    )

    paired_path = (
        OUTPUT_DIR
        / "paired_cf_differences.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    paired_df.to_csv(
        paired_path,
        index=False,
    )

    # -----------------------------------------------------
    # FIGURES
    # -----------------------------------------------------

    plot_metric(
        summary_df=(
            summary_df
        ),
        metric=(
            "normalized_entropy"
        ),
        xlabel=(
            "Normalized exposure entropy"
        ),
        title=(
            "Exposure Diversity by Algorithm"
        ),
        filename=(
            "01_normalized_exposure_entropy.png"
        ),
    )

    plot_metric(
        summary_df=(
            summary_df
        ),
        metric=(
            "effective_catalogue_size"
        ),
        xlabel=(
            "Effective number of exposed items"
        ),
        title=(
            "Effective Catalogue Size by Algorithm"
        ),
        filename=(
            "02_effective_catalogue_size.png"
        ),
    )

    plot_metric(
        summary_df=(
            summary_df
        ),
        metric=(
            "effective_catalogue_fraction"
        ),
        xlabel=(
            "Effective fraction of 500-item catalogue"
        ),
        title=(
            "Effective Catalogue Fraction by Algorithm"
        ),
        filename=(
            "03_effective_catalogue_fraction.png"
        ),
    )

    # -----------------------------------------------------
    # REPORT
    # -----------------------------------------------------

    report = build_report(
        summary_df=(
            summary_df
        ),
        paired_df=(
            paired_df
        ),
    )

    report_path = (
        OUTPUT_DIR
        / "analysis_report.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8",
    )

    print(
        report
    )

    print()

    print(
        "Saved:"
    )

    print(
        metrics_path
    )

    print(
        summary_path
    )

    print(
        paired_path
    )

    print(
        report_path
    )

    print()

    print(
        "Figures:"
    )

    print(
        FIGURE_DIR
    )

    print(
        "============================================================"
    )


if __name__ == "__main__":
    main()