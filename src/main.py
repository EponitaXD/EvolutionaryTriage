"""
output:
All evaluation checks passed.
            policy  precision  recall     f1  average_cost  human_review_rate  operational_loss
      Equal-Weight     0.7046  0.7422 0.7229        1.5127             0.0047            3.6793
    Severity-Based     0.8053  0.6800 0.7373        2.6653             0.1373            5.1887
            Random     0.7796  0.6289 0.6962        4.0137             0.2547            6.9303
       Dismiss All     0.0000  0.0000 0.0000        0.0000             0.0000            7.5000
Full Investigation     0.9778  0.9800 0.9789       10.0000             1.0000           10.1667
Generation 001 | Best: 3.4640 | Average: 3.9972
Generation 010 | Best: 2.8397 | Average: 3.0793
Generation 020 | Best: 2.7297 | Average: 2.7845
Generation 030 | Best: 2.7123 | Average: 2.7453
Generation 040 | Best: 2.7083 | Average: 2.7374
Generation 050 | Best: 2.7080 | Average: 2.7708
            policy  precision  recall     f1  average_cost  human_review_rate  operational_loss
      Evolutionary     0.8735  0.8133 0.8423        1.2197             0.0000            2.7080
      Equal-Weight     0.7046  0.7422 0.7229        1.5127             0.0047            3.6793
    Severity-Based     0.8053  0.6800 0.7373        2.6653             0.1373            5.1887
            Random     0.7796  0.6289 0.6962        4.0137             0.2547            6.9303
       Dismiss All     0.0000  0.0000 0.0000        0.0000             0.0000            7.5000
Full Investigation     0.9778  0.9800 0.9789       10.0000             1.0000           10.1667

"""

from pathlib import Path

import pandas as pd

import numpy as np

from environment import SOCEnvironment

from policies import BASELINE_POLICIES

from evaluation import evaluate_policy

import json
import time

from evolutionary import (
    run_evolution,
    evolutionary_policy,
    decode_chromosome,
    run_random_search,
)

from generate_dataset import FEATURES

def run_baselines(env):

    records = []

    for name, policy in BASELINE_POLICIES.items():

        actions = policy(env.X)

        metrics = evaluate_policy(
            env,
            actions,
            lambda_fn=50,
            lambda_fp=5
        )

        records.append({
            "policy": name,
            **metrics
        })

    return pd.DataFrame(records)


# first experiment
def run_evolutionary_experiment(env):

    start_time = time.perf_counter()

    result = run_evolution(
        env,
        population_size=40,
        generations=50,
        seed=42,
        lambda_fn=50,
        lambda_fp=5
    )

    execution_time = (
        time.perf_counter() - start_time
    )

    best_individual = result[
        "best_individual"
    ]

    actions = evolutionary_policy(
        env.X,
        best_individual
    )

    metrics = evaluate_policy(
        env,
        actions,
        lambda_fn=50,
        lambda_fp=5
    )

    metrics["execution_time"] = execution_time

    metrics["fitness_evaluations"] = result[
        "total_evaluations"
    ]

    return result, metrics


def run_validation(best_individual, evolution_result, evolution_metrics):
    # validate the best chromosome
    weights, thresholds = decode_chromosome(
        best_individual
    )

    assert len(best_individual) == 9

    assert np.all(weights >= 0)

    assert np.isclose(
        weights.sum(),
        1
    )

    assert np.all(thresholds >= 0)

    assert np.all(thresholds <= 1)

    assert np.all(
        np.diff(thresholds) >= 0
    )

    print("Chromosome validation passed.")

    # verify elitism
    history = evolution_result["history"]

    assert np.all(
        np.diff(history["best_loss"]) <= 1e-10
    )

    print("Elitism validation passed.")

    # Verify fitness consistency
    assert np.isclose(
        evolution_result["best_fitness"],
        evolution_metrics["operational_loss"]
    )

    print("Fitness consistency passed.")

    # verify improvement over initialization
    initial_loss = history.iloc[0]["best_loss"]

    final_loss = history.iloc[-1]["best_loss"]

    improvement = (
        (initial_loss - final_loss)
        / initial_loss
        * 100
    )

    print(
        f"Initial best loss: {initial_loss:.4f}"
    )

    print(
        f"Final best loss: {final_loss:.4f}"
    )

    print(
        f"Improvement: {improvement:.2f}%"
    )




def main():

    development = pd.read_csv(
        "data/development.csv"
    )

    env = SOCEnvironment(
        development,
        seed=101
    )

    results = run_baselines(env)

    assert (
        results["TP"]
        + results["TN"]
        + results["FP"]
        + results["FN"]
        == env.n_alerts
    ).all()

    assert results["recall"].between(0, 1).all()

    assert results["precision"].between(0, 1).all()

    assert results["average_cost"].between(
        0, 10
    ).all()

    action_columns = [
        "dismiss_rate",
        "lightweight_rate",
        "deep_rate",
        "human_review_rate"
    ]

    assert (
        results[action_columns]
        .sum(axis=1)
        .sub(1)
        .abs()
        < 1e-8
    ).all()

    print("All evaluation checks passed.")

    results = results.sort_values(
        "operational_loss"
    )

    columns = [
        "policy",
        "precision",
        "recall",
        "f1",
        "average_cost",
        "human_review_rate",
        "operational_loss"
    ]

    print(
        results[columns]
        .round(4)
        .to_string(index=False)
    )

    output_dir = Path("results")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        output_dir / "baseline_development.csv",
        index=False
    )

    # run experiement
    evolution_result, evolution_metrics = (
        run_evolutionary_experiment(env)
    )

    # Random search
    random_search_result = run_random_search(
        env,
        evaluation_budget=evolution_result[
            "total_evaluations"
        ],
        seed=42,
        lambda_fn=50,
        lambda_fp=5
    )

    print(
        "Genetic algorithm loss:",
        evolution_result["best_fitness"]
    )

    print(
        "Random search loss:",
        random_search_result["best_fitness"]
    )

    random_search_actions = evolutionary_policy(
        env.X,
        random_search_result["best_individual"]
    )

    random_search_metrics = evaluate_policy(
        env,
        random_search_actions,
        lambda_fn=50,
        lambda_fp=5
    )

    random_search_row = pd.DataFrame([
        {
            "policy": "Random Search",
            **random_search_metrics
        }
    ])

    evolution_row = pd.DataFrame([
        {
            "policy": "Evolutionary",
            **evolution_metrics
        }
    ])

    results = pd.concat(
        [results, evolution_row, random_search_row],
        ignore_index=True
    )

    results = results.sort_values(
        "operational_loss"
    )

    print(
        results[columns]
        .round(4)
        .to_string(index=False)
    )

    print("BEST CHROMOSOME")
    best_individual = evolution_result[
        "best_individual"
    ]

    weights, thresholds = decode_chromosome(
        best_individual
    )

    print("\nEvolved feature weights:")

    for feature, weight in zip(
        FEATURES,
        weights
    ):

        print(
            f"{feature:20s}: {weight:.4f}"
        )

    print("\nEvolved thresholds:")

    print(f"Lightweight: {thresholds[0]:.4f}")
    print(f"Deep:        {thresholds[1]:.4f}")
    print(f"Human:       {thresholds[2]:.4f}")

    policy_data = {

        "chromosome": best_individual,

        "weights": {
            feature: float(weight)
            for feature, weight in zip(
                FEATURES,
                weights
            )
        },

        "thresholds": {
            "lightweight": float(thresholds[0]),
            "deep": float(thresholds[1]),
            "human_review": float(thresholds[2])
        },

        "development_loss": float(
            evolution_result["best_fitness"]
        ),

        "lambda_fn": 50,

        "lambda_fp": 5,

        "seed": 42
    }

    with open(
        "results/best_policy.json",
        "w"
    ) as file:

        json.dump(
            policy_data,
            file,
            indent=4
        )

    # save convergence history
    evolution_result["history"].to_csv(
        "results/convergence.csv",
        index=False
    )

    # save policy comparison
    results.to_csv(
        "results/policy_comparison_development.csv",
        index=False
    )

    run_validation(best_individual, evolution_result, evolution_metrics)
    

if __name__ == "__main__":
    main()