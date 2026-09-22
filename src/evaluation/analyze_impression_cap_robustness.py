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
    / "impression_cap_robustness"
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


# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

CAP_ORDER = [
    1,
    3,
    5,
]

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
# STANDARD MEAN + 95% CI
# ---------------------------------------------------------

def mean_std_ci(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        ~np.isnan(values)
    ]

    n = len(values)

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

    se = (
        std
        / np.sqrt(n)
    )

    critical = t.ppf(
        0.975,
        df=n - 1,
    )

    margin = (
        critical
        * se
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
# WORLD-LEVEL SUMMARY
# ---------------------------------------------------------

def build_world_summary(
    world_df,
):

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

    for cap in CAP_ORDER:

        for algorithm in (
            ALGORITHM_ORDER
        ):

            condition = world_df[
                (
                    world_df[
                        "max_impressions"
                    ]
                    == cap
                )
                &
                (
                    world_df[
                        "algorithm"
                    ]
                    == algorithm
                )
            ]

            row = {
                "max_impressions":
                    cap,

                "algorithm":
                    algorithm,

                "display_name":
                    DISPLAY_NAMES[
                        algorithm
                    ],

                "num_worlds":
                    len(condition),
            }

            for metric in metrics:

                stats = mean_std_ci(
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
# WORLD-LEVEL JACKKNIFE FOR PAIRWISE METRICS
# ---------------------------------------------------------

def jackknife_pairwise_ci(
    condition,
    metric,
):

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

    critical = t.ppf(
        0.975,
        df=n - 1,
    )

    margin = (
        critical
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

    elif metric == "top_k_overlap":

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

        "standard_error":
            standard_error,

        "ci_low":
            ci_low,

        "ci_high":
            ci_high,
    }


# ---------------------------------------------------------
# REPRODUCIBILITY SUMMARY
# ---------------------------------------------------------

def build_reproducibility_summary(
    pairwise_df,
):

    rows = []

    for cap in CAP_ORDER:

        for algorithm in (
            ALGORITHM_ORDER
        ):

            condition = pairwise_df[
                (
                    pairwise_df[
                        "max_impressions"
                    ]
                    == cap
                )
                &
                (
                    pairwise_df[
                        "algorithm"
                    ]
                    == algorithm
                )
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
                    "max_impressions":
                        cap,

                    "algorithm":
                        algorithm,

                    "display_name":
                        DISPLAY_NAMES[
                            algorithm
                        ],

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
# PAIRED CAP COMPARISONS
# ---------------------------------------------------------

def paired_cap_difference(
    world_df,
    algorithm,
    metric,
    baseline_cap,
    comparison_cap,
):

    baseline = (
        world_df[
            (
                world_df[
                    "algorithm"
                ]
                == algorithm
            )
            &
            (
                world_df[
                    "max_impressions"
                ]
                == baseline_cap
            )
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

    comparison = (
        world_df[
            (
                world_df[
                    "algorithm"
                ]
                == algorithm
            )
            &
            (
                world_df[
                    "max_impressions"
                ]
                == comparison_cap
            )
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

    merged = baseline.merge(
        comparison,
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
        / np.sqrt(n)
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
        "algorithm":
            algorithm,

        "display_name":
            DISPLAY_NAMES[
                algorithm
            ],

        "baseline_cap":
            baseline_cap,

        "comparison_cap":
            comparison_cap,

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


def build_paired_cap_comparisons(
    world_df,
):

    cap_comparisons = [
        (
            1,
            3,
        ),
        (
            3,
            5,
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

    for algorithm in (
        ALGORITHM_ORDER
    ):

        for (
            baseline_cap,
            comparison_cap,
        ) in cap_comparisons:

            for metric in metrics:

                rows.append(
                    paired_cap_difference(
                        world_df=(
                            world_df
                        ),
                        algorithm=(
                            algorithm
                        ),
                        metric=(
                            metric
                        ),
                        baseline_cap=(
                            baseline_cap
                        ),
                        comparison_cap=(
                            comparison_cap
                        ),
                    )
                )

    return pd.DataFrame(
        rows
    )


# ---------------------------------------------------------
# PLOT WORLD-LEVEL METRIC
# ---------------------------------------------------------

def plot_world_metric(
    summary_df,
    metric,
    ylabel,
    title,
    filename,
):

    fig, ax = plt.subplots(
        figsize=(
            9,
            6,
        )
    )

    for algorithm in (
        ALGORITHM_ORDER
    ):

        condition = (
            summary_df[
                summary_df[
                    "algorithm"
                ]
                == algorithm
            ]
            .sort_values(
                "max_impressions"
            )
        )

        x = (
            condition[
                "max_impressions"
            ].to_numpy()
        )

        y = (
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

        lower_error = np.maximum(
            0.0,
            y - low,
        )

        upper_error = np.maximum(
            0.0,
            high - y,
        )

        ax.errorbar(
            x,
            y,
            yerr=[
                lower_error,
                upper_error,
            ],
            marker="o",
            capsize=3,
            label=(
                DISPLAY_NAMES[
                    algorithm
                ]
            ),
        )

    ax.set_xticks(
        CAP_ORDER
    )

    ax.set_xlabel(
        "Maximum impressions per user-item pair"
    )

    ax.set_ylabel(
        ylabel
    )

    ax.set_title(
        title
    )

    ax.grid(
        alpha=0.25
    )

    ax.legend(
        bbox_to_anchor=(
            1.02,
            1,
        ),
        loc="upper left",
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
# PLOT REPRODUCIBILITY
# ---------------------------------------------------------

def plot_rank_reproducibility(
    reproducibility_df,
):

    fig, ax = plt.subplots(
        figsize=(
            9,
            6,
        )
    )

    for algorithm in (
        ALGORITHM_ORDER
    ):

        condition = (
            reproducibility_df[
                reproducibility_df[
                    "algorithm"
                ]
                == algorithm
            ]
            .sort_values(
                "max_impressions"
            )
        )

        x = (
            condition[
                "max_impressions"
            ].to_numpy()
        )

        y = (
            condition[
                "rank_correlation_mean"
            ].to_numpy()
        )

        low = (
            condition[
                "rank_correlation_ci_low"
            ].to_numpy()
        )

        high = (
            condition[
                "rank_correlation_ci_high"
            ].to_numpy()
        )

        ax.errorbar(
            x,
            y,
            yerr=[
                np.maximum(
                    0.0,
                    y - low,
                ),
                np.maximum(
                    0.0,
                    high - y,
                ),
            ],
            marker="o",
            capsize=3,
            label=(
                DISPLAY_NAMES[
                    algorithm
                ]
            ),
        )

    ax.set_xticks(
        CAP_ORDER
    )

    ax.set_xlabel(
        "Maximum impressions per user-item pair"
    )

    ax.set_ylabel(
        "Mean Spearman rank correlation"
    )

    ax.set_title(
        "Ranking Reproducibility Across Impression Caps"
    )

    ax.grid(
        alpha=0.25
    )

    ax.legend(
        bbox_to_anchor=(
            1.02,
            1,
        ),
        loc="upper left",
    )

    fig.tight_layout()

    output_path = (
        FIGURE_DIR
        / "04_rank_reproducibility_vs_cap.png"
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

def build_report(
    summary_df,
    reproducibility_df,
    paired_df,
):

    summary_display = (
        summary_df[
            [
                "max_impressions",
                "display_name",
                "ctr_mean",
                "exposure_gini_mean",
                "catalogue_coverage_mean",
                "relevance_correlation_mean",
            ]
        ]
        .copy()
    )

    reproducibility_display = (
        reproducibility_df[
            [
                "max_impressions",
                "display_name",
                "rank_correlation_mean",
                "rank_correlation_ci_low",
                "rank_correlation_ci_high",
                "top20_overlap_mean",
                "top20_overlap_ci_low",
                "top20_overlap_ci_high",
            ]
        ]
        .copy()
    )

    lines = []

    lines.append(
        "IMPRESSION CAP ROBUSTNESS ANALYSIS"
    )

    lines.append(
        "=" * 72
    )

    lines.append(
        ""
    )

    lines.append(
        "WORLD-LEVEL SUMMARY"
    )

    lines.append(
        "-" * 72
    )

    lines.append(
        summary_display.to_string(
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
        "-" * 72
    )

    lines.append(
        reproducibility_display.to_string(
            index=False
        )
    )

    lines.append(
        ""
    )

    lines.append(
        "PAIRED IMPRESSION-CAP DIFFERENCES"
    )

    lines.append(
        "Positive difference means comparison cap - baseline cap."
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

    print(
        "============================================================"
    )

    print(
        "IMPRESSION CAP ROBUSTNESS ANALYSIS"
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

    # -----------------------------------------------------
    # ANALYSES
    # -----------------------------------------------------

    summary_df = (
        build_world_summary(
            world_df
        )
    )

    reproducibility_df = (
        build_reproducibility_summary(
            pairwise_df
        )
    )

    paired_df = (
        build_paired_cap_comparisons(
            world_df
        )
    )

    # -----------------------------------------------------
    # SAVE TABLES
    # -----------------------------------------------------

    summary_path = (
        RESULTS_DIR
        / "analysis_summary.csv"
    )

    reproducibility_path = (
        RESULTS_DIR
        / "reproducibility_ci.csv"
    )

    paired_path = (
        RESULTS_DIR
        / "paired_cap_differences.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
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

    plot_world_metric(
        summary_df=(
            summary_df
        ),
        metric="ctr",
        ylabel="Simulated click-through rate",
        title=(
            "CTR Sensitivity to Maximum "
            "Repeated Impressions"
        ),
        filename=(
            "01_ctr_vs_cap.png"
        ),
    )

    plot_world_metric(
        summary_df=(
            summary_df
        ),
        metric="exposure_gini",
        ylabel="Exposure Gini coefficient",
        title=(
            "Exposure Concentration Sensitivity "
            "to Maximum Repeated Impressions"
        ),
        filename=(
            "02_exposure_gini_vs_cap.png"
        ),
    )

    plot_world_metric(
        summary_df=(
            summary_df
        ),
        metric="catalogue_coverage",
        ylabel="Fraction of catalogue exposed",
        title=(
            "Catalogue Coverage Sensitivity "
            "to Maximum Repeated Impressions"
        ),
        filename=(
            "03_catalogue_coverage_vs_cap.png"
        ),
    )

    plot_rank_reproducibility(
        reproducibility_df
    )

    # -----------------------------------------------------
    # TEXT REPORT
    # -----------------------------------------------------

    report = build_report(
        summary_df=(
            summary_df
        ),
        reproducibility_df=(
            reproducibility_df
        ),
        paired_df=(
            paired_df
        ),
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
        summary_path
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