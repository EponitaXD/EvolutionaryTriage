import numpy as np

from environment import Action

# division operation
def safe_divide(a, b):
    return a / b if b != 0 else 0.0


def calculate_confusion_matrix(y, predictions):

    tp = np.sum(
        (y == 1) & (predictions == 1)
    )

    tn = np.sum(
        (y == 0) & (predictions == 0)
    )

    fp = np.sum(
        (y == 0) & (predictions == 1)
    )

    fn = np.sum(
        (y == 1) & (predictions == 0)
    )

    return tp, tn, fp, fn


# L(pi) = (C_investigation + lamda_FN*FN + lamda_FP*FP) / N
def operational_loss(
    total_cost,
    fn,
    fp,
    n_alerts,
    lambda_fn=50,
    lambda_fp=5
):

    return (
        total_cost
        + lambda_fn * fn
        + lambda_fp * fp
    ) / n_alerts


# run metrics
# The function returns everything needed for the 
# final experimental results and visualizations
def evaluate_policy(
    env,
    actions,
    lambda_fn=50,
    lambda_fp=5
):

    results = env.execute(actions)

    predictions = results["predictions"]
    costs = results["costs"]
    actions = results["actions"]

    tp, tn, fp, fn = calculate_confusion_matrix(
        env.y,
        predictions
    )

    precision = safe_divide(tp, tp + fp)

    recall = safe_divide(tp, tp + fn)

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall
    )

    accuracy = safe_divide(
        tp + tn,
        env.n_alerts
    )

    fnr = safe_divide(fn, fn + tp)

    fpr = safe_divide(fp, fp + tn)

    total_cost = costs.sum()

    average_cost = costs.mean()

    loss = operational_loss(
        total_cost,
        fn,
        fp,
        env.n_alerts,
        lambda_fn,
        lambda_fp
    )

    return {

        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),

        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,

        "false_negative_rate": fnr,
        "false_positive_rate": fpr,

        "total_cost": total_cost,
        "average_cost": average_cost,

        "dismiss_rate": np.mean(
            actions == Action.DISMISS
        ),

        "lightweight_rate": np.mean(
            actions == Action.LIGHTWEIGHT
        ),

        "deep_rate": np.mean(
            actions == Action.DEEP
        ),

        "human_review_rate": np.mean(
            actions == Action.HUMAN_REVIEW
        ),

        "operational_loss": loss
    }