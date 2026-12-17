import numpy as np

from generate_dataset import FEATURES

from environment import Action

# random policy selects investigation action with equal
# probability 25%
def random_policy(X, seed=42):

    rng = np.random.default_rng(seed)

    return rng.integers(
        low=0,
        high=4,
        size=len(X)
    )


"""
Both the baseline policies and the evolutionary 
policy will use thresholds to select investigation 
actions.
"""
def scores_to_actions(scores, thresholds):

    return np.digitize(
        scores,
        bins=thresholds
    )


"""
policy exclusively based on severity
"""
def severity_policy(
    X,
    thresholds=(0.25, 0.50, 0.75)
):

    severity_index = FEATURES.index(
        "severity"
    )

    scores = X[:, severity_index]

    return scores_to_actions(
        scores,
        thresholds
    )

# equal weight policy
# r(x) = 1/6 * sigma(xi)
def equal_weight_policy(
    X,
    thresholds=(0.25, 0.50, 0.75)
):

    scores = np.mean(
        X,
        axis=1
    )

    return scores_to_actions(
        scores,
        thresholds
    )


#full investigatio policy
def full_investigation_policy(X):

    return np.full(
        len(X),
        Action.HUMAN_REVIEW,
        dtype=int
    )


# oposite to full investigation
def dismiss_all_policy(X):

    return np.full(
        len(X),
        Action.DISMISS,
        dtype=int
    )


BASELINE_POLICIES = {

    "Random": random_policy,

    "Severity-Based": severity_policy,

    "Equal-Weight": equal_weight_policy,

    "Full Investigation": full_investigation_policy,

    "Dismiss All": dismiss_all_policy
}