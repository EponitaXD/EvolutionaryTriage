"""
output:
            policy  precision  recall     f1  average_cost  human_review_rate  operational_loss
      Equal-Weight     0.7046  0.7422 0.7229        1.5127             0.0047            3.6793
    Severity-Based     0.8053  0.6800 0.7373        2.6653             0.1373            5.1887
            Random     0.7796  0.6289 0.6962        4.0137             0.2547            6.9303
       Dismiss All     0.0000  0.0000 0.0000        0.0000             0.0000            7.5000
Full Investigation     0.9778  0.9800 0.9789       10.0000             1.0000           10.1667
"""

from pathlib import Path

import pandas as pd

from environment import SOCEnvironment

from policies import BASELINE_POLICIES

from evaluation import evaluate_policy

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


if __name__ == "__main__":
    main()