"""Compare linear-reinforcement theory with archived early-advantage worlds.

Reads existing world outcomes only; does not execute or modify simulations.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
DEFAULT_DIR = ROOT / "results" / "controlled_experiments" / "uncertainty"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_DIR / "early_advantage_worlds.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_DIR / "absolute_popularity_analysis.csv")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Input and output must be different files.")
    df = pd.read_csv(args.input)
    if len(df) != 10000 or df.duplicated(["recommender", "advantage", "world_seed"]).any():
        raise ValueError("Unexpected world count or duplicated condition/seed.")
    cols = ["future_clicks_a", "future_clicks_b", "future_exposures_a", "future_exposures_b"]
    if df[cols].isna().any().any() or (df[cols] < 0).any().any():
        raise ValueError("Missing or negative counts.")
    if not (df.future_exposures_a + df.future_exposures_b).eq(5000).all():
        raise ValueError("Expected 5,000 interactions per world.")
    if (df.future_clicks_a > df.future_exposures_a).any() or (df.future_clicks_b > df.future_exposures_b).any():
        raise ValueError("Positive responses exceed exposures.")
    pop = df[df.recommender.eq("popularity")]
    if set(pop.advantage) != {0., .01, .05, .1, .2}:
        raise ValueError("Unexpected initial-advantage levels.")
    rows = []
    for advantage, g in pop.groupby("advantage", sort=True):
        n = len(g)
        if n != 1000 or set(g.world_seed) != set(range(2026, 3026)):
            raise ValueError(f"Unexpected world seeds at advantage {advantage}.")
        d = (g.future_clicks_a - g.future_clicks_b).to_numpy(dtype=float)
        a, b = round(100 * (1 + advantage)), 100
        s0 = (a + 1) / (a + b + 2)
        expected = 2500 * (2 * s0 - 1)
        mean = float(d.mean())
        se = float(d.std(ddof=1) / np.sqrt(n))
        margin = float(t.ppf(.975, n - 1) * se)
        lo, hi = mean - margin, mean + margin
        rows.append(dict(advantage=advantage, n_worlds=n, initial_count_a=a,
                         initial_count_b=b, initial_prior_adjusted_share=s0,
                         theoretical_future_difference=expected,
                         observed_future_difference=mean, se=se,
                         ci95_low=lo, ci95_high=hi,
                         theory_within_ci=lo <= expected <= hi,
                         theoretical_final_difference=a-b+expected,
                         observed_final_difference=a-b+mean))
    results = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(results[["advantage", "theoretical_future_difference", "observed_future_difference",
                   "ci95_low", "ci95_high", "theory_within_ci"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
