import json
import time

from pathlib import Path

import numpy as np
import pandas as pd

from environment import SOCEnvironment

from generate_dataset import (
    FEATURES,
    generate_dataset
)

from policies import BASELINE_POLICIES

from evaluation import evaluate_policy

from evolutionary import (
    run_evolution,
    run_random_search,
    evolutionary_policy,
    decode_chromosome
)


OUTPUT_DIR = Path("results/experiments")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SEEDS = [42, 43, 44, 45, 46]

LAMBDA_FN = 50
LAMBDA_FP = 5


def load_environments():

    development = pd.read_csv(
        "../data/development.csv"
    )

    validation = pd.read_csv(
        "../data/validation.csv"
    )

    test = pd.read_csv(
        "../data/test.csv"
    )

    return {

        "development": SOCEnvironment(
            development,
            seed=101
        ),

        "validation": SOCEnvironment(
            validation,
            seed=202
        ),

        "test": SOCEnvironment(
            test,
            seed=303
        )
    }


def evaluate_chromosome(
    individual,
    env,
    lambda_fn=50,
    lambda_fp=5
):

    actions = evolutionary_policy(
        env.X,
        individual
    )

    return evaluate_policy(
        env,
        actions,
        lambda_fn=lambda_fn,
        lambda_fp=lambda_fp
    )


# Experiment 1: Evolutionary Reproducibility
def run_repeated_experiments(
    development_env,
    validation_env
):

    records = []

    candidates = []

    convergence_records = []

    for seed in SEEDS:

        print(f"\nRunning GA with seed {seed}")

        start = time.perf_counter()

        result = run_evolution(
            development_env,
            population_size=40,
            generations=50,
            seed=seed,
            lambda_fn=LAMBDA_FN,
            lambda_fp=LAMBDA_FP,
            verbose=False
        )

        runtime = time.perf_counter() - start

        individual = result["best_individual"]

        development_metrics = evaluate_chromosome(
            individual,
            development_env
        )

        validation_metrics = evaluate_chromosome(
            individual,
            validation_env
        )

        records.append({

            "method": "Genetic Algorithm",

            "seed": seed,

            "development_loss":
                development_metrics["operational_loss"],

            "validation_loss":
                validation_metrics["operational_loss"],

            "validation_recall":
                validation_metrics["recall"],

            "validation_cost":
                validation_metrics["average_cost"],

            "execution_time": runtime,

            "fitness_evaluations":
                result["total_evaluations"]
        })

        candidates.append({

            "method": "Genetic Algorithm",

            "seed": seed,

            "chromosome": individual,

            "validation_loss":
                validation_metrics["operational_loss"],

            "fitness_evaluations":
                result["total_evaluations"]
        })

        history = result["history"].copy()

        history["seed"] = seed

        history["cumulative_evaluations"] = (
            history["evaluations"].cumsum()
)
        convergence_records.append(history)

    return (
        pd.DataFrame(records),
        candidates,
        pd.concat(
            convergence_records,
            ignore_index=True
        )
    )


def summarize_runs(results):

    columns = [
        "development_loss",
        "validation_loss",
        "validation_recall",
        "validation_cost",
        "execution_time",
        "fitness_evaluations"
    ]

    return results.groupby("method")[
        columns
    ].agg(["mean", "std", "min", "max"])


# Experiment 2 — Random Search Comparison
def run_random_search_experiments(
    development_env,
    validation_env,
    ga_candidates
):

    records = []

    candidates = []

    convergence_records = []

    for ga_candidate in ga_candidates:

        seed = ga_candidate["seed"]

        budget = ga_candidate[
            "fitness_evaluations"
        ]

        print(
            f"Random search: seed={seed}, "
            f"budget={budget}"
        )

        start = time.perf_counter()

        result = run_random_search(
            development_env,
            evaluation_budget=budget,
            seed=seed,
            lambda_fn=LAMBDA_FN,
            lambda_fp=LAMBDA_FP
        )

        runtime = time.perf_counter() - start

        individual = result["best_individual"]

        development_metrics = evaluate_chromosome(
            individual,
            development_env
        )

        validation_metrics = evaluate_chromosome(
            individual,
            validation_env
        )

        records.append({

            "method": "Random Search",

            "seed": seed,

            "development_loss":
                development_metrics["operational_loss"],

            "validation_loss":
                validation_metrics["operational_loss"],

            "validation_recall":
                validation_metrics["recall"],

            "validation_cost":
                validation_metrics["average_cost"],

            "execution_time": runtime,

            "fitness_evaluations": budget
        })

        candidates.append({

            "method": "Random Search",

            "seed": seed,

            "chromosome": individual,

            "validation_loss":
                validation_metrics["operational_loss"],

            "fitness_evaluations": budget
        })

        history = result["history"].copy()

        history["seed"] = seed

        convergence_records.append(history)

    return (
        pd.DataFrame(records),
        candidates,
        pd.concat(
            convergence_records,
            ignore_index=True
        )
    )


def compare_optimization_methods(
    ga_results,
    random_results
):

    comparison = ga_results.merge(
        random_results,
        on="seed",
        suffixes=("_ga", "_rs")
    )

    for dataset in [
        "development",
        "validation"
    ]:

        ga_column = f"{dataset}_loss_ga"

        rs_column = f"{dataset}_loss_rs"

        comparison[
            f"{dataset}_improvement_pct"
        ] = (

            (
                comparison[rs_column]
                - comparison[ga_column]
            )

            / comparison[rs_column]

            * 100
        )

    return comparison


# Experiment 3 — Independent Baseline Comparison
def select_best_candidate(candidates):

    return min(
        candidates,
        key=lambda candidate:
            candidate["validation_loss"]
    )


def run_final_comparison(
    test_env,
    best_ga,
    best_random_search
):

    records = []

    for name, policy in BASELINE_POLICIES.items():

        actions = policy(test_env.X)

        metrics = evaluate_policy(
            test_env,
            actions,
            lambda_fn=LAMBDA_FN,
            lambda_fp=LAMBDA_FP
        )

        records.append({

            "policy": name,

            **metrics
        })

    optimized_candidates = [

        best_ga,

        best_random_search
    ]

    for candidate in optimized_candidates:

        metrics = evaluate_chromosome(
            candidate["chromosome"],
            test_env
        )

        records.append({

            "policy": candidate["method"],

            **metrics
        })

    return pd.DataFrame(
        records
    ).sort_values(
        "operational_loss"
    )


# Experiment 4 — Cost Sensitivity Analysis
def run_sensitivity_analysis(
    development_env,
    validation_env,
    balanced_candidates
):

    selected_candidates = []

    records = []

    for lambda_fn in [10, 50, 100]:

        print(
            f"\nSensitivity analysis: "
            f"lambda_fn={lambda_fn}"
        )

        candidates = []

        if lambda_fn == 50:

            candidates = balanced_candidates

        else:

            for seed in SEEDS:

                result = run_evolution(
                    development_env,
                    seed=seed,
                    lambda_fn=lambda_fn,
                    lambda_fp=5,
                    verbose=False
                )

                individual = result[
                    "best_individual"
                ]

                metrics = evaluate_chromosome(
                    individual,
                    validation_env,
                    lambda_fn=lambda_fn,
                    lambda_fp=5
                )

                candidates.append({

                    "seed": seed,

                    "chromosome": individual,

                    "validation_loss":
                        metrics["operational_loss"]
                })

        best = select_best_candidate(
            candidates
        )

        selected_candidates.append({

            "lambda_fn": lambda_fn,

            **best
        })

        metrics = evaluate_chromosome(
            best["chromosome"],
            validation_env,
            lambda_fn=lambda_fn,
            lambda_fp=5
        )

        weights, thresholds = decode_chromosome(
            best["chromosome"]
        )

        records.append({

            "lambda_fn": lambda_fn,

            "seed": best["seed"],

            **metrics,

            "t1": thresholds[0],

            "t2": thresholds[1],

            "t3": thresholds[2],

            **{
                f"weight_{feature}": weight

                for feature, weight in zip(
                    FEATURES,
                    weights
                )
            }
        })

    return (
        pd.DataFrame(records),
        selected_candidates
    )


def evaluate_sensitivity(
    test_env,
    candidates
):

    records = []

    for candidate in candidates:

        lambda_fn = candidate["lambda_fn"]

        individual = candidate["chromosome"]

        metrics = evaluate_chromosome(
            individual,
            test_env,
            lambda_fn=lambda_fn,
            lambda_fp=5
        )

        weights, thresholds = decode_chromosome(
            individual
        )

        records.append({

            "lambda_fn": lambda_fn,

            **metrics,

            "t1": thresholds[0],

            "t2": thresholds[1],

            "t3": thresholds[2]
        })

    return pd.DataFrame(records)


# Experiment 5 — Alert Profile Analysis
def analyze_alert_profiles(
    env,
    individual
):

    actions = evolutionary_policy(
        env.X,
        individual
    )

    results = env.execute(actions)

    df = env.dataset.copy()

    df["action"] = results["actions"]

    df["prediction"] = results["predictions"]

    df["cost"] = results["costs"]

    records = []

    for profile, group in df.groupby("profile"):

        malicious = group["label"] == 1

        benign = group["label"] == 0

        recall = (

            group.loc[
                malicious,
                "prediction"
            ].mean()

            if malicious.any()

            else np.nan
        )

        false_positive_rate = (

            group.loc[
                benign,
                "prediction"
            ].mean()

            if benign.any()

            else np.nan
        )

        records.append({

            "profile": profile,

            "n_alerts": len(group),

            "recall": recall,

            "false_positive_rate":
                false_positive_rate,

            "average_cost":
                group["cost"].mean(),

            "dismiss_rate":
                (group["action"] == 0).mean(),

            "lightweight_rate":
                (group["action"] == 1).mean(),

            "deep_rate":
                (group["action"] == 2).mean(),

            "human_review_rate":
                (group["action"] == 3).mean()
        })

    return pd.DataFrame(records)


# Experiment 6 — Distribution Shift
def run_distribution_shift(
    best_ga,
    best_random_search
):

    scenarios = [
        ("Control", 0.15, 0.05),
        ("Increased Threat Activity", 0.30, 0.05),
        ("Noisy Telemetry", 0.15, 0.15),
        ("Combined Shift", 0.30, 0.15)
    ]

    records = []

    for name, malicious_rate, noise_std in scenarios:

        dataset = generate_dataset(
            n_alerts=1000,
            malicious_rate=malicious_rate,
            noise_std=noise_std,
            seed=404
        )

        env = SOCEnvironment(
            dataset,
            seed=505
        )

        policies = {

            "Genetic Algorithm":

                lambda X: evolutionary_policy(
                    X,
                    best_ga["chromosome"]
                ),

            "Random Search":

                lambda X: evolutionary_policy(
                    X,
                    best_random_search["chromosome"]
                ),

            "Severity-Based":
                BASELINE_POLICIES["Severity-Based"],

            "Equal-Weight":
                BASELINE_POLICIES["Equal-Weight"]
        }

        for policy_name, policy in policies.items():

            actions = policy(env.X)

            metrics = evaluate_policy(
                env,
                actions,
                lambda_fn=50,
                lambda_fp=5
            )

            records.append({

                "scenario": name,

                "policy": policy_name,

                "malicious_rate": malicious_rate,

                "noise_std": noise_std,

                **metrics
            })

    return pd.DataFrame(records)


def main():

    environments = load_environments()

    development = environments["development"]

    validation = environments["validation"]

    test = environments["test"]

    # ---------------------------------
    # Experiment 1: Repeated GA runs
    # ---------------------------------

    ga_results, ga_candidates, ga_history = (
        run_repeated_experiments(
            development,
            validation
        )
    )

    ga_results.to_csv(
        OUTPUT_DIR / "ga_runs.csv",
        index=False
    )

    ga_history.to_csv(
        OUTPUT_DIR / "ga_convergence.csv",
        index=False
    )

    # ---------------------------------
    # Experiment 2: Random search
    # ---------------------------------

    rs_results, rs_candidates, rs_history = (
        run_random_search_experiments(
            development,
            validation,
            ga_candidates
        )
    )

    # matched evaluation budgets
    assert len(ga_results) == len(SEEDS)

    assert len(rs_results) == len(SEEDS)

    assert np.array_equal(
        ga_results["fitness_evaluations"].to_numpy(),
        rs_results["fitness_evaluations"].to_numpy()
    )

    print("Evaluation budget validation passed.")

    rs_results.to_csv(
        OUTPUT_DIR / "random_search_runs.csv",
        index=False
    )

    rs_history.to_csv(
        OUTPUT_DIR / "random_search_convergence.csv",
        index=False
    )

    comparison = compare_optimization_methods(
        ga_results,
        rs_results
    )

    comparison.to_csv(
        OUTPUT_DIR / "optimization_comparison.csv",
        index=False
    )

    all_runs = pd.concat(
        [ga_results, rs_results],
        ignore_index=True
    )

    summarize_runs(all_runs).to_csv(
        OUTPUT_DIR / "run_summary.csv"
    )

    # ---------------------------------
    # Select final policies
    # ---------------------------------

    best_ga = select_best_candidate(
        ga_candidates
    )

    best_rs = select_best_candidate(
        rs_candidates
    )

    # Correct policy selection
    assert np.isclose(
        best_ga["validation_loss"],
        ga_results["validation_loss"].min()
    )

    assert np.isclose(
        best_rs["validation_loss"],
        rs_results["validation_loss"].min()
    )

    print("Policy selection validation passed.")

    # ---------------------------------
    # Select sensitivity policies
    # ---------------------------------

    sensitivity_validation, sensitivity_candidates = (
        run_sensitivity_analysis(
            development,
            validation,
            ga_candidates
        )
    )

    sensitivity_validation.to_csv(
        OUTPUT_DIR / "sensitivity_validation.csv",
        index=False
    )

    # Save policies before test evaluation

    with open(
        OUTPUT_DIR / "selected_policies.json",
        "w"
    ) as file:

        json.dump({

            "genetic_algorithm": best_ga,

            "random_search": best_rs,

            "sensitivity": sensitivity_candidates

        }, file, indent=4)

    # ---------------------------------
    # Independent test evaluation
    # ---------------------------------

    final_results = run_final_comparison(
        test,
        best_ga,
        best_rs
    )

    # correct text results
    assert (
        final_results["TP"]
        + final_results["TN"]
        + final_results["FP"]
        + final_results["FN"]
        == test.n_alerts
    ).all()

    action_columns = [
        "dismiss_rate",
        "lightweight_rate",
        "deep_rate",
        "human_review_rate"
    ]

    assert np.allclose(
        final_results[action_columns].sum(axis=1),
        1.0
    )

    print("Test results validation passed.")

    final_results.to_csv(
        OUTPUT_DIR / "final_comparison.csv",
        index=False
    )

    # ---------------------------------
    # Cost sensitivity test evaluation
    # ---------------------------------

    sensitivity_results = evaluate_sensitivity(
        test,
        sensitivity_candidates
    )

    sensitivity_results.to_csv(
        OUTPUT_DIR / "sensitivity_test.csv",
        index=False
    )

    # ---------------------------------
    # Alert profile analysis
    # ---------------------------------

    profile_results = analyze_alert_profiles(
        test,
        best_ga["chromosome"]
    )

    profile_results.to_csv(
        OUTPUT_DIR / "profile_analysis.csv",
        index=False
    )

    # shift experiment
    shift_results = run_distribution_shift(
        best_ga,
        best_rs
    )

    shift_results.to_csv(
        OUTPUT_DIR / "distribution_shift.csv",
        index=False
    )

    # ---------------------------------
    # Print final results
    # ---------------------------------

    columns = [

        "policy",

        "precision",

        "recall",

        "f1",

        "average_cost",

        "human_review_rate",

        "operational_loss"
    ]

    print("\nFINAL TEST RESULTS")

    print(
        final_results[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nEXPERIMENTS COMPLETED")


if __name__ == "__main__":

    main()