"""
output:
Predictions: [1 0 1 0 0 0 0 0 0 0]
Costs: [10. 10. 10. 10. 10. 10. 10. 10. 10. 10.]
Total cost: 30000.0
Environment checks passed.
"""

import pandas as pd
import numpy as np

from environment import SOCEnvironment

df = pd.read_csv("data/development.csv")

# test all alerts receive human reviews
env = SOCEnvironment(df, seed=42)

actions = np.full(
    env.n_alerts,
    3,
    dtype=int
)

results = env.execute(actions)

print("Predictions:", results["predictions"][:10])
print("Costs:", results["costs"][:10])
print("Total cost:", results["costs"].sum())

# test will all dismiss
dismiss = np.zeros(
    env.n_alerts,
    dtype=int
)

results = env.execute(dismiss)

assert results["costs"].sum() == 0

assert results["predictions"].sum() == 0

assert env.outcomes.shape == (3000, 4)

print("Environment checks passed.")