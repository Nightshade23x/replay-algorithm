"""Recover controlled-experiment world scores without altering original code/results.
Run from repository root with its original Python environment.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import t
from src.simulation import early_advantage_experiment as early
from src.simulation import feedback_strength_experiment as feedback

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "controlled_experiments" / "uncertainty"
ARCHIVE = OUT.parent / "feedback_strength_results_parallel.csv"
EARLY_EXPECTED = dict(zip(early.ADVANTAGE_LEVELS, [0.477, 0.507, 0.621, 0.739, 0.899]))
FIELDS = ["world_seed", "future_clicks_a", "future_clicks_b", "future_exposures_a", "future_exposures_b", "win_score"]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run_world(task):
    kind, advantage, alpha, seed = task
    if kind == "early":
        result = early.simulate_world("random" if alpha is None else "popularity", advantage, seed)
        clicks, exposures = result["future_clicks"], result["future_exposures"]
    else:
        clicks, exposures = feedback.simulate_world(advantage, alpha, seed)
    a, b = map(int, clicks)
    ea, eb = map(int, exposures)
    return dict(zip(FIELDS, (seed, a, b, ea, eb, 1.0 if a > b else 0.5 if a == b else 0.0)))


def write_csv(path, rows):
    require(bool(rows), f"Empty output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def load_worlds(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return [{key: float(value) if key == "win_score" else int(value) for key, value in row.items()} for row in csv.DictReader(handle)]


def check_rows(rows, seeds):
    require([r["world_seed"] for r in rows] == list(seeds), "Checkpoint seed mismatch")
    for r in rows:
        a, b = r["future_clicks_a"], r["future_clicks_b"]
        ea, eb = r["future_exposures_a"], r["future_exposures_b"]
        require(ea + eb == early.FUTURE_INTERACTIONS and 0 <= a <= ea and 0 <= b <= eb, "Invalid counts")
        require(r["win_score"] == (1.0 if a > b else 0.5 if a == b else 0.0), "Invalid win score")


def replay(executor, kind, advantage, alpha, seeds, name):
    path = OUT / "checkpoints" / (name + ".csv")
    if path.exists():
        rows = load_worlds(path)
        check_rows(rows, seeds)
        print(f"Loaded {name}", flush=True)
        return rows
    tasks = [(kind, advantage, alpha, seed) for seed in seeds]
    print(f"Replaying {name}: {len(tasks)} worlds", flush=True)
    rows = list(executor.map(run_world, tasks, chunksize=10))
    check_rows(rows, seeds)
    write_csv(path, rows)
    print(f"Saved {name}", flush=True)
    return rows


def scores(rows):
    return np.array([r["win_score"] for r in rows], dtype=float)


def interval(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    se = sd / np.sqrt(n)
    half = float(t.ppf(0.975, n - 1) * se)
    return {"n_worlds": n, "estimate": mean, "sd": sd, "se": float(se), "ci95_low": mean - half, "ci95_high": mean + half}


def summary(rows):
    s = scores(rows)
    ci = interval(s)
    ci["win_probability"] = ci.pop("estimate")
    return {**ci, "wins": int((s == 1).sum()), "ties": int((s == 0.5).sum()), "losses": int((s == 0).sum()),
            "mean_future_click_difference": float(np.mean([r["future_clicks_a"] - r["future_clicks_b"] for r in rows])),
            "exposure_share": float(np.mean([r["future_exposures_a"] / (r["future_exposures_a"] + r["future_exposures_b"]) for r in rows])),
            "click_share": float(np.mean([r["future_clicks_a"] / (r["future_clicks_a"] + r["future_clicks_b"]) for r in rows if r["future_clicks_a"] + r["future_clicks_b"] > 0]))}


def paired(rows, baseline):
    require([r["world_seed"] for r in rows] == [r["world_seed"] for r in baseline], "Paired seed mismatch")
    return interval(scores(rows) - scores(baseline))


def check_configuration():
    require(early.NUM_WORLDS == 1000 and feedback.NUM_WORLDS == 500, "World count changed")
    require(early.FUTURE_INTERACTIONS == feedback.FUTURE_INTERACTIONS == 5000, "Interaction count changed")
    require(early.BASE_RANDOM_SEED == feedback.BASE_RANDOM_SEED == 2026, "Seed changed")
    require(early.BASE_SEED_CLICKS == feedback.BASE_SEED_CLICKS == 100, "Initial counts changed")
    require(early.CLICK_PROBABILITY == feedback.CLICK_PROBABILITY == 0.5, "Response probability changed")
    require(early.POPULARITY_ALPHA == 1.0, "Early alpha changed")
    require(list(early.ADVANTAGE_LEVELS) == list(feedback.ADVANTAGE_LEVELS) == [0, .01, .05, .1, .2], "Advantage levels changed")
    require(list(feedback.ALPHA_LEVELS) == [0, .5, 1, 1.5, 2], "Feedback levels changed")


def check_reuse():
    # The source algorithms are identical for early popularity and feedback alpha=1.
    # Verify representative complete trajectories before reusing the overlapping seeds.
    for adv in early.ADVANTAGE_LEVELS:
        for seed in (2026, 2525):
            require(run_world(("early", adv, 1.0, seed)) == run_world(("feedback", adv, 1.0, seed)), "Alpha=1 reuse check failed")
            require(run_world(("early", adv, None, seed)) == run_world(("early", 0.0, None, seed)), "Random reuse check failed")
    print("Reuse checks passed (original simulation functions)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument("--smoke", action="store_true", help="Check original functions and analysis without writing final outputs")
    args = parser.parse_args()
    require(args.workers > 0, "Workers must be positive")
    check_configuration()
    check_reuse()
    if args.smoke:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            rows = list(executor.map(run_world, [("feedback", .2, 2.0, seed) for seed in range(2026, 2034)]))
        check_rows(rows, range(2026, 2034))
        print("Smoke summary (not thesis results):", summary(rows))
        print("Smoke test passed; no results written.")
        return
    with ARCHIVE.open(encoding="utf-8-sig", newline="") as handle:
        archive = {(float(r["alpha"]), float(r["advantage"])): r for r in csv.DictReader(handle)}
    require(len(archive) == 25, "Archived feedback CSV is incomplete")
    early_seeds = range(2026, 3026)
    feedback_seeds = range(2026, 2526)
    early_rows, feedback_rows = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        # Random ignores popularity, so all five advantages have identical outcomes at each seed.
        random_rows = replay(executor, "early", 0.0, None, early_seeds, "early_random")
        for adv in early.ADVANTAGE_LEVELS:
            early_rows[("random", adv)] = random_rows
            pop_rows = replay(executor, "early", adv, 1.0, early_seeds, f"early_popularity_{adv:.2f}")
            require(f"{scores(pop_rows).mean():.3f}" == f"{EARLY_EXPECTED[adv]:.3f}", f"Early result mismatch: {adv}")
            early_rows[("popularity", adv)] = pop_rows
        write_csv(OUT / "early_advantage_worlds.csv", [{"recommender": kind, "advantage": adv, **r} for (kind, adv), rows in early_rows.items() for r in rows])
        early_summary = [{"recommender": kind, "advantage": adv, **summary(rows)} for (kind, adv), rows in early_rows.items()]
        write_csv(OUT / "early_advantage_uncertainty.csv", early_summary)
        early_paired = [{"recommender": "popularity", "advantage": adv, "baseline_advantage": 0.0, **paired(early_rows[("popularity", adv)], early_rows[("popularity", 0.0)])} for adv in early.ADVANTAGE_LEVELS if adv != 0]
        write_csv(OUT / "early_advantage_paired.csv", early_paired)
        print("Early-advantage outputs saved; all five thesis estimates reproduced.", flush=True)
        for alpha in feedback.ALPHA_LEVELS:
            for adv in feedback.ADVANTAGE_LEVELS:
                if alpha == 1.0:
                    rows = early_rows[("popularity", adv)][:feedback.NUM_WORLDS]
                elif alpha == 0.0 and adv != 0.0:
                    # Uniform selection is independent of historical counts for alpha=0.
                    rows = feedback_rows[(0.0, 0.0)]
                else:
                    rows = replay(executor, "feedback", adv, alpha, feedback_seeds, f"feedback_{alpha:.1f}_{adv:.2f}")
                check_rows(rows, feedback_seeds)
                actual = summary(rows)
                expected = archive[(alpha, adv)]
                for key in ("win_probability", "exposure_share", "click_share"):
                    require(np.isclose(actual[key], float(expected[key]), atol=1e-12, rtol=0), f"Archived feedback mismatch: alpha={alpha}, advantage={adv}, {key}")
                feedback_rows[(alpha, adv)] = rows
        write_csv(OUT / "feedback_strength_worlds.csv", [{"alpha": alpha, "advantage": adv, **r} for (alpha, adv), rows in feedback_rows.items() for r in rows])
        feedback_summary = [{"alpha": alpha, "advantage": adv, **summary(rows)} for (alpha, adv), rows in feedback_rows.items()]
        write_csv(OUT / "feedback_strength_uncertainty.csv", feedback_summary)
        feedback_paired = [{"alpha": alpha, "advantage": adv, "baseline_alpha": 0.0, **paired(rows, feedback_rows[(0.0, adv)])} for (alpha, adv), rows in feedback_rows.items() if alpha != 0]
        write_csv(OUT / "feedback_strength_paired.csv", feedback_paired)
    print("All 25 archived feedback conditions reproduced (win, exposure and click shares).")
    for name, table in [("EARLY ADVANTAGE", early_summary), ("FEEDBACK STRENGTH", feedback_summary)]:
        print(f"\n{name}")
        for row in table:
            label = row.get("recommender", f"alpha={row.get('alpha')}")
            print(f"{label:>12} advantage={row['advantage']:>5.0%} | win={row['win_probability']:.3f} | 95% CI [{row['ci95_low']:.4f}, {row['ci95_high']:.4f}] | W/T/L={row['wins']}/{row['ties']}/{row['losses']}")
    print(f"\nFinished. Outputs: {OUT}")


if __name__ == "__main__":
    main()
