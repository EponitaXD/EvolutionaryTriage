import pandas as pd

from generate_dataset import FEATURES

df = pd.read_csv("data/alerts.csv")

assert len(df) == 5000

assert df.isnull().sum().sum() == 0

assert df["alert_id"].is_unique

assert df[FEATURES].ge(0).all().all()

assert df[FEATURES].le(1).all().all()

assert set(df["label"].unique()) == {0, 1}

assert df["label"].sum() == 750


# Examine feature statistics
print("All integrity checks passed.")

print(df.groupby("label")[FEATURES].mean())

print(df.groupby("profile")[FEATURES].mean())

print(df[FEATURES].describe())

# verify that the partitions do not overlap
development = pd.read_csv("data/development.csv")
validation = pd.read_csv("data/validation.csv")
test = pd.read_csv("data/test.csv")

dev_ids = set(development["alert_id"])
val_ids = set(validation["alert_id"])
test_ids = set(test["alert_id"])

assert dev_ids.isdisjoint(val_ids)
assert dev_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

print("No dataset overlap detected.")