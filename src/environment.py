"""
In our evolutionary optimization of SOC alert triage project, we need to simulate how a Security Operations Center (SOC) investigates incoming security alerts without having to implement an actual investigation system.

Instead of implementing multiple investigation agents, connecting security tools, or running LLMs, we simulate the effectiveness and resource consumption of different investigation strategies using probabilities and costs.

The evolutionary algorithm will eventually learn which investigation action to assign to an alert based on its features, while balancing detection accuracy and resource consumption.
"""

import numpy as np
import pandas as pd

from enum import IntEnum

from generate_dataset import FEATURES


class Action(IntEnum):

    DISMISS = 0
    LIGHTWEIGHT = 1
    DEEP = 2
    HUMAN_REVIEW = 3


ACTION_NAMES = [
    "Dismiss",
    "Lightweight",
    "Deep",
    "Human Review"
]

ACTION_COSTS = np.array([
    0.0,
    1.0,
    5.0,
    10.0
])

DETECTION_PROBABILITIES = np.array([
    0.00,
    0.65,
    0.90,
    0.98
])

FALSE_POSITIVE_PROBABILITIES = np.array([
    0.00,
    0.10,
    0.03,
    0.01
])

# Initialize and the environement
class SOCEnvironment:

    def __init__(self, dataset, seed=42):

        self.dataset = dataset.reset_index(
            drop=True
        ).copy()

        self.X = self.dataset[FEATURES].to_numpy(
            dtype=float
        )

        self.y = self.dataset["label"].to_numpy(
            dtype=int
        )

        self.n_alerts = len(self.dataset)

        rng = np.random.default_rng(seed)

        self.random_values = rng.random(
            self.n_alerts
        )

        self.outcomes = self._generate_outcomes()

    def _generate_outcomes(self):

        probabilities = np.where(
            self.y[:, None] == 1,
            DETECTION_PROBABILITIES[None, :],
            FALSE_POSITIVE_PROBABILITIES[None, :]
        )

        outcomes = (
            self.random_values[:, None]
            < probabilities
        ).astype(int)

        return outcomes

    def execute(self, actions):

        actions = np.asarray(actions)

        if actions.shape != (self.n_alerts,):
            raise ValueError(
                "One action is required per alert."
            )

        if not np.issubdtype(
            actions.dtype, np.integer
        ):
            raise ValueError(
                "Actions must be integers."
            )

        if np.any((actions < 0) | (actions > 3)):
            raise ValueError(
                "Invalid investigation action."
            )

        predictions = self.outcomes[
            np.arange(self.n_alerts),
            actions
        ]

        costs = ACTION_COSTS[actions]

        return {
            "actions": actions,
            "predictions": predictions,
            "costs": costs
        }