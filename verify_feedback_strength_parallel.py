from concurrent.futures import ProcessPoolExecutor
import csv
import os

import numpy as np

from src.simulation.feedback_strength_experiment import (
    ADVANTAGE_LEVELS,
    ALPHA_LEVELS,
    NUM_WORLDS,
    BASE_RANDOM_SEED,
    simulate_world,
)

OUTPUT_FILE = os.path.join(
    "results",
    "controlled_experiments",
    "feedback_strength_results_parallel.csv",
)



def run_one_world(args):
    advantage, alpha, world = args

    world_seed = BASE_RANDOM_SEED + world

    future_clicks, future_exposures = simulate_world(
        advantage,
        alpha,
        world_seed,
    )

    clicks_a = int(future_clicks[0])
    clicks_b = int(future_clicks[1])

    if clicks_a > clicks_b:
        win_score = 1.0
    elif clicks_a < clicks_b:
        win_score = 0.0
    else:
        win_score = 0.5

    exposure_share = (
        future_exposures[0]
        / future_exposures.sum()
    )

    click_share = (
        clicks_a
        / future_clicks.sum()
    )

    return (
        win_score,
        exposure_share,
        click_share,
    )


def main():
    rows = []

    max_workers = max(
        1,
        min(os.cpu_count() or 1, 8),
    )

    print("FEEDBACK-STRENGTH PARALLEL VERIFICATION")
    print(f"Workers: {max_workers}")
    print(f"Worlds per condition: {NUM_WORLDS}")
    print()

    with ProcessPoolExecutor(
        max_workers=max_workers
    ) as executor:

        for alpha in ALPHA_LEVELS:

            print(f"ALPHA = {alpha:.1f}")

            for advantage in ADVANTAGE_LEVELS:

                tasks = [
                    (
                        advantage,
                        alpha,
                        world,
                    )
                    for world in range(NUM_WORLDS)
                ]

                results = list(
                    executor.map(
                        run_one_world,
                        tasks,
                        chunksize=10,
                    )
                )

                win_scores = np.array(
                    [r[0] for r in results]
                )

                exposure_shares = np.array(
                    [r[1] for r in results]
                )

                click_shares = np.array(
                    [r[2] for r in results]
                )

                win_probability = float(
                    win_scores.mean()
                )

                exposure_share = float(
                    exposure_shares.mean()
                )

                click_share = float(
                    click_shares.mean()
                )

                rows.append(
                    {
                        "alpha": alpha,
                        "advantage": advantage,
                        "win_probability": win_probability,
                        "exposure_share": exposure_share,
                        "click_share": click_share,
                    }
                )

                print(
                    f"  advantage {advantage:>5.0%}"
                    f" | win {win_probability:.3f}"
                    f" | exposure {exposure_share:.3f}"
                    f" | clicks {click_share:.3f}"
                )

            print()
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "alpha",
                "advantage",
                "win_probability",
                "exposure_share",
                "click_share",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()