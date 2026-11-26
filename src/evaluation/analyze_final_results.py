from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import t
import sys
# Ensure Unicode output works when piping through PowerShell.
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

FIGURE_DIR = (
    RESULTS_DIR
    / "figures"
)

WORLD_PATH = (
    RESULTS_DIR
    / "world_metrics.csv"
)

PAIRWISE_PATH = (
    RESULTS_DIR
    / "pairwise_metrics.csv"
)

SUMMARY_PATH = (
    RESULTS_DIR
    / "summary.csv"
)


# ---------------------------------------------------------
# ALGORITHM DISPLAY ORDER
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
        "CF (ε=0)",

    "cf_e10":
        "CF (ε=0.10)",

    "cf_e20":
        "CF (ε=0.20)",
}


# ---------------------------------------------------------
# PAIRED CONFIDENCE INTERVAL
# ---------------------------------------------------------

def paired_difference(
    world_df,
    baseline,
    comparison,
    metric,
):
    """
    Calculate comparison - baseline using matched worlds.

    Since every algorithm was run on the same parallel
    worlds, a paired comparison is more appropriate than
    treating the runs as independent samples.
    """

    baseline_df = (
        world_df[
            world_df["algorithm"]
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
        world_df[
            world_df["algorithm"]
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
        - merged[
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

    critical_value = t.ppf(
        0.975,
        df=n - 1,
    )

    margin = (
        critical_value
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
# JACKKNIFE CI FOR PAIRWISE REPRODUCIBILITY
# ---------------------------------------------------------

def jackknife_pairwise_ci(
    condition,
    metric,
):
    """
    Pairwise world comparisons are not independent because
    every world appears in many pairs.

    We therefore estimate uncertainty by deleting one
    entire world at a time.
    """

    condition = (
        condition
        .dropna(
            subset=[
                metric
            ]
        )
        .copy()
    )

    full_mean = (
        condition[
            metric
        ].mean()
    )

    worlds = np.unique(
        np.concatenate(
            [
                condition[
                    "world_a"
                ].to_numpy(),

                condition[
                    "world_b"
                ].to_numpy(),
            ]
        )
    )

    leave_one_out = []

    for world in worlds:

        remaining = condition[
            (
                condition[
                    "world_a"
                ]
                != world
            )
            &
            (
                condition[
                    "world_b"
                ]
                != world
            )
        ]

        leave_one_out.append(
            remaining[
                metric
            ].mean()
        )

    leave_one_out = np.asarray(
        leave_one_out,
        dtype=float,
    )

    n = len(
        leave_one_out
    )

    jackknife_mean = (
        leave_one_out.mean()
    )

    standard_error = np.sqrt(
        (
            (n - 1)
            / n
        )
        * np.sum(
            (
                leave_one_out
                - jackknife_mean
            )
            ** 2
        )
    )

    critical_value = t.ppf(
        0.975,
        df=n - 1,
    )

    margin = (
        critical_value
        * standard_error
    )

    ci_low = (
        full_mean
        - margin
    )

    ci_high = (
        full_mean
        + margin
    )

    if metric == "rank_correlation":

        ci_low = max(
            -1.0,
            ci_low,
        )

        ci_high = min(
            1.0,
            ci_high,
        )

    if metric == "top_k_overlap":

        ci_low = max(
            0.0,
            ci_low,
        )

        ci_high = min(
            1.0,
            ci_high,
        )

    return {
        "mean":
            full_mean,

        "ci_low":
            ci_low,

        "ci_high":
            ci_high,

        "standard_error":
            standard_error,
    }


# ---------------------------------------------------------
# BUILD REPRODUCIBILITY TABLE
# ---------------------------------------------------------

def build_reproducibility_table(
    pairwise_df,
):

    rows = []

    for algorithm in (
        ALGORITHM_ORDER
    ):

        condition = pairwise_df[
            pairwise_df[
                "algorithm"
            ]
            == algorithm
        ]

        rank = (
            jackknife_pairwise_ci(
                condition,
                "rank_correlation",
            )
        )

        top20 = (
            jackknife_pairwise_ci(
                condition,
                "top_k_overlap",
            )
        )

        rows.append(
            {
                "algorithm":
                    algorithm,

                "rank_correlation_mean":
                    rank[
                        "mean"
                    ],

                "rank_correlation_ci_low":
                    rank[
                        "ci_low"
                    ],

                "rank_correlation_ci_high":
                    rank[
                        "ci_high"
                    ],

                "top20_overlap_mean":
                    top20[
                        "mean"
                    ],

                "top20_overlap_ci_low":
                    top20[
                        "ci_low"
                    ],

                "top20_overlap_ci_high":
                    top20[
                        "ci_high"
                    ],
            }
        )

    return pd.DataFrame(
        rows
    )


# ---------------------------------------------------------
# PAIRED COMPARISONS
# ---------------------------------------------------------

def build_paired_comparisons(
    world_df,
):

    comparisons = [
        (
            "random",
            "proportional_popularity",
        ),
        (
            "random",
            "greedy_popularity",
        ),
        (
            "random",
            "cf_e00",
        ),
        (
            "cf_e00",
            "cf_e10",
        ),
        (
            "cf_e00",
            "cf_e20",
        ),
    ]

    metrics = [
        "ctr",
        "shown_relevance",
        "popularity_gini",
        "exposure_gini",
        "catalogue_coverage",
        "relevance_correlation",
        "top_k_relevance_recall",
    ]

    rows = []

    for baseline, comparison in (
        comparisons
    ):

        for metric in metrics:

            rows.append(
                paired_difference(
                    world_df,
                    baseline,
                    comparison,
                    metric,
                )
            )

    return pd.DataFrame(
        rows
    )


# ---------------------------------------------------------
# PREPARE SUMMARY
# ---------------------------------------------------------

def ordered_summary(
    summary_df,
):

    summary_df = (
        summary_df.copy()
    )

    summary_df[
        "algorithm"
    ] = pd.Categorical(
        summary_df[
            "algorithm"
        ],
        categories=(
            ALGORITHM_ORDER
        ),
        ordered=True,
    )

    summary_df = (
        summary_df
        .sort_values(
            "algorithm"
        )
        .reset_index(
            drop=True
        )
    )

    summary_df[
        "display_name"
    ] = (
        summary_df[
            "algorithm"
        ]
        .astype(str)
        .map(
            DISPLAY_NAMES
        )
    )

    return summary_df


# ---------------------------------------------------------
# BAR PLOT
# ---------------------------------------------------------

def plot_bar_metric(
    summary_df,
    mean_column,
    low_column,
    high_column,
    xlabel,
    title,
    filename,
):

    labels = (
        summary_df[
            "display_name"
        ].to_numpy()
    )

    means = (
        summary_df[
            mean_column
        ].to_numpy()
    )

    low = (
        summary_df[
            low_column
        ].to_numpy()
    )

    high = (
        summary_df[
            high_column
        ].to_numpy()
    )

    lower_error = np.maximum(
        0.0,
        means - low,
    )

    upper_error = np.maximum(
        0.0,
        high - means,
    )

    positions = np.arange(
        len(labels)
    )

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    ax.barh(
        positions,
        means,
        xerr=[
            lower_error,
            upper_error,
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
# REPRODUCIBILITY PLOT
# ---------------------------------------------------------

def plot_reproducibility(
    reproducibility_df,
    mean_column,
    low_column,
    high_column,
    xlabel,
    title,
    filename,
):

    df = (
        reproducibility_df
        .copy()
    )

    df[
        "algorithm"
    ] = pd.Categorical(
        df[
            "algorithm"
        ],
        categories=(
            ALGORITHM_ORDER
        ),
        ordered=True,
    )

    df = (
        df
        .sort_values(
            "algorithm"
        )
        .reset_index(
            drop=True
        )
    )

    labels = [
        DISPLAY_NAMES[
            algorithm
        ]
        for algorithm
        in df[
            "algorithm"
        ].astype(str)
    ]

    means = (
        df[
            mean_column
        ].to_numpy()
    )

    low = (
        df[
            low_column
        ].to_numpy()
    )

    high = (
        df[
            high_column
        ].to_numpy()
    )

    positions = np.arange(
        len(labels)
    )

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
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
# TRADE-OFF PLOT
# ---------------------------------------------------------

def plot_tradeoff(
    summary_df,
):

    x = (
        summary_df[
            "exposure_gini_mean"
        ].to_numpy()
    )

    y = (
        summary_df[
            "ctr_mean"
        ].to_numpy()
    )

    x_low = (
        summary_df[
            "exposure_gini_ci_low"
        ].to_numpy()
    )

    x_high = (
        summary_df[
            "exposure_gini_ci_high"
        ].to_numpy()
    )

    y_low = (
        summary_df[
            "ctr_ci_low"
        ].to_numpy()
    )

    y_high = (
        summary_df[
            "ctr_ci_high"
        ].to_numpy()
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.errorbar(
        x,
        y,
        xerr=[
            np.maximum(
                0.0,
                x - x_low,
            ),
            np.maximum(
                0.0,
                x_high - x,
            ),
        ],
        yerr=[
            np.maximum(
                0.0,
                y - y_low,
            ),
            np.maximum(
                0.0,
                y_high - y,
            ),
        ],
        fmt="o",
        capsize=3,
    )

    for (
        exposure_gini,
        ctr,
        label,
    ) in zip(
        x,
        y,
        summary_df[
            "display_name"
        ],
    ):

        ax.annotate(
            label,
            (
                exposure_gini,
                ctr,
            ),
            xytext=(
                6,
                6,
            ),
            textcoords=(
                "offset points"
            ),
        )

    ax.set_xlabel(
        "Exposure Gini coefficient"
    )

    ax.set_ylabel(
        "Simulated click-through rate"
    )

    ax.set_title(
        "Trade-off Between Engagement and Exposure Inequality"
    )

    ax.grid(
        alpha=0.25
    )

    fig.tight_layout()

    output_path = (
        FIGURE_DIR
        / "08_ctr_vs_exposure_gini.png"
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
# TEXT REPORT
# ---------------------------------------------------------

def build_text_report(
    summary_df,
    reproducibility_df,
    paired_df,
):

    display_summary = summary_df[
        [
            "display_name",
            "rank_correlation_mean",
            "top_k_overlap_mean",
            "ctr_mean",
            "popularity_gini_mean",
            "exposure_gini_mean",
            "catalogue_coverage_mean",
            "relevance_correlation_mean",
            "top_k_relevance_recall_mean",
        ]
    ].copy()

    lines = []

    lines.append(
        "FINAL STANDARDIZED SIMULATION ANALYSIS"
    )

    lines.append(
        "=" * 70
    )

    lines.append(
        ""
    )

    lines.append(
        "SUMMARY"
    )

    lines.append(
        "-" * 70
    )

    lines.append(
        display_summary.to_string(
            index=False
        )
    )

    lines.append(
        ""
    )

    lines.append(
        "REPRODUCIBILITY WITH WORLD-LEVEL JACKKNIFE 95% CI"
    )

    lines.append(
        "-" * 70
    )

    lines.append(
        reproducibility_df.to_string(
            index=False
        )
    )

    lines.append(
        ""
    )

    lines.append(
        "PAIRED WORLD-BY-WORLD DIFFERENCES"
    )

    lines.append(
        "Positive difference means comparison - baseline."
    )

    lines.append(
        "-" * 70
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

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    world_df = pd.read_csv(
        WORLD_PATH
    )

    pairwise_df = pd.read_csv(
        PAIRWISE_PATH
    )

    summary_df = pd.read_csv(
        SUMMARY_PATH
    )

    summary_df = ordered_summary(
        summary_df
    )

    print(
        "============================================================"
    )

    print(
        "FINAL RESULTS ANALYSIS"
    )

    print(
        "============================================================"
    )

    print(
        f"Per-world rows: "
        f"{len(world_df):,}"
    )

    print(
        f"Pairwise rows: "
        f"{len(pairwise_df):,}"
    )

    print()

    reproducibility_df = (
        build_reproducibility_table(
            pairwise_df
        )
    )

    paired_df = (
        build_paired_comparisons(
            world_df
        )
    )

    reproducibility_path = (
        RESULTS_DIR
        / "reproducibility_ci.csv"
    )

    paired_path = (
        RESULTS_DIR
        / "paired_comparisons.csv"
    )

    reproducibility_df.to_csv(
        reproducibility_path,
        index=False,
    )

    paired_df.to_csv(
        paired_path,
        index=False,
    )

    # -----------------------------------------------------
    # FIGURES
    # -----------------------------------------------------

    plot_bar_metric(
        summary_df,
        "ctr_mean",
        "ctr_ci_low",
        "ctr_ci_high",
        "Simulated click-through rate",
        "Recommendation Performance by Algorithm",
        "01_ctr_by_algorithm.png",
    )

    plot_bar_metric(
        summary_df,
        "exposure_gini_mean",
        "exposure_gini_ci_low",
        "exposure_gini_ci_high",
        "Exposure Gini coefficient",
        "Exposure Inequality by Algorithm",
        "02_exposure_gini_by_algorithm.png",
    )

    plot_bar_metric(
        summary_df,
        "popularity_gini_mean",
        "popularity_gini_ci_low",
        "popularity_gini_ci_high",
        "Popularity Gini coefficient",
        "Popularity Inequality by Algorithm",
        "03_popularity_gini_by_algorithm.png",
    )

    plot_bar_metric(
        summary_df,
        "catalogue_coverage_mean",
        "catalogue_coverage_ci_low",
        "catalogue_coverage_ci_high",
        "Fraction of catalogue exposed",
        "Catalogue Coverage by Algorithm",
        "04_catalogue_coverage_by_algorithm.png",
    )

    plot_reproducibility(
        reproducibility_df,
        "rank_correlation_mean",
        "rank_correlation_ci_low",
        "rank_correlation_ci_high",
        "Mean Spearman rank correlation",
        "Outcome Reproducibility Across Parallel Worlds",
        "05_rank_reproducibility.png",
    )

    plot_reproducibility(
        reproducibility_df,
        "top20_overlap_mean",
        "top20_overlap_ci_low",
        "top20_overlap_ci_high",
        "Mean top-20 overlap",
        "Top-20 Reproducibility Across Parallel Worlds",
        "06_top20_reproducibility.png",
    )

    plot_bar_metric(
        summary_df,
        "relevance_correlation_mean",
        "relevance_correlation_ci_low",
        "relevance_correlation_ci_high",
        "Spearman correlation with underlying relevance",
        "Alignment of Popularity with Underlying Relevance",
        "07_relevance_alignment.png",
    )

    plot_tradeoff(
        summary_df
    )

    # -----------------------------------------------------
    # REPORT
    # -----------------------------------------------------

    report = build_text_report(
        summary_df,
        reproducibility_df,
        paired_df,
    )

    report_path = (
        RESULTS_DIR
        / "analysis_report.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8",
    )

    print()

    print(
        report
    )

    print()

    print(
        "Saved analysis:"
    )

    print(
        reproducibility_path
    )

    print(
        paired_path
    )

    print(
        report_path
    )

    print()

    print(
        "Figures saved to:"
    )

    print(
        FIGURE_DIR
    )

    print(
        "============================================================"
    )


if __name__ == "__main__":
    main()