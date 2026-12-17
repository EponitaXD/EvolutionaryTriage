"""
output:
--- Dataset generation completed. ---

Class distribution:
label
0    4250
1     750
Name: count, dtype: int64

Profile distribution:
profile
routine             2566
false_alarm         1025
high_risk_benign     659
obvious_attack       333
stealthy_attack      274
emerging_threat      143
Name: count, dtype: int64

Dataset sizes:
Development: 3000
Validation: 1000
Test: 1000
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

# Constants
SEED = 42
N_ALERTS = 5000
MALICIOUS_RATE = 0.15

# Dataset features
FEATURES = [
    "severity",
    "confidence",
    "asset_criticality",
    "threat_intel",
    "alert_frequency",
    "historical_risk"
]

# define the Beta distribution parameters
PROFILES = {
    "routine": {
        "severity": (2, 8),
        "confidence": (3, 7),
        "asset_criticality": (3, 3),
        "threat_intel": (1, 9),
        "alert_frequency": (2, 8),
        "historical_risk": (2, 8)
    },

    "false_alarm": {
        "severity": (7, 3),
        "confidence": (6, 4),
        "asset_criticality": (3, 3),
        "threat_intel": (2, 8),
        "alert_frequency": (5, 5),
        "historical_risk": (2, 8)
    },

    "high_risk_benign": {
        "severity": (4, 4),
        "confidence": (4, 4),
        "asset_criticality": (8, 2),
        "threat_intel": (2, 8),
        "alert_frequency": (4, 4),
        "historical_risk": (5, 5)
    },

    "obvious_attack": {
        "severity": (8, 2),
        "confidence": (8, 2),
        "asset_criticality": (3, 3),
        "threat_intel": (7, 3),
        "alert_frequency": (7, 3),
        "historical_risk": (6, 4)
    },

    "stealthy_attack": {
        "severity": (3, 7),
        "confidence": (4, 6),
        "asset_criticality": (3, 3),
        "threat_intel": (2, 8),
        "alert_frequency": (4, 6),
        "historical_risk": (5, 5)
    },

    "emerging_threat": {
        "severity": (5, 5),
        "confidence": (5, 5),
        "asset_criticality": (3, 3),
        "threat_intel": (1, 9),
        "alert_frequency": (7, 3),
        "historical_risk": (5, 5)
    }
}


"""
Takes the number of alerts to label
"""
def generate_labels(n_alerts, malicious_rate, rng):

    # Calculate malicious vs benign split
    n_malicious = int(n_alerts * malicious_rate)
    n_benign = n_alerts - n_malicious

    # Create an array wiht the apropiate numbe of each
    labels = np.concatenate([
        np.zeros(n_benign, dtype=int),
        np.ones(n_malicious, dtype=int)
    ])

    # Shuffle labels
    rng.shuffle(labels)

    return labels


def select_profile(label, rng):
    # if bening
    if label == 0:
        # choose profile
        return rng.choice(
            [
                "routine",
                "false_alarm",
                "high_risk_benign"
            ],
            p=[0.60, 0.25, 0.15]
        )
    # else choose malicious profile
    return rng.choice(
        [
            "obvious_attack",
            "stealthy_attack",
            "emerging_threat"
        ],
        p=[0.45, 0.35, 0.20]
    )



def generate_features(profile, rng):
    # store features 
    features = {}

    # loop through features
    for feature in FEATURES:
        # Get profile
        alpha, beta = PROFILES[profile][feature]

        # random generation
        value = rng.beta(alpha, beta)

        # append
        features[feature] = value

    return features


# adds Gaussian noise
def add_noise(features, rng, noise_std=0.05):

    noisy_features = {}

    for feature, value in features.items():

        noise = rng.normal(0, noise_std)

        noisy_features[feature] = np.clip(
            value + noise,
            0,
            1
        )

    return noisy_features


def generate_dataset(
    n_alerts=5000,
    malicious_rate=0.15,
    noise_std=0.05,
    seed=42
):

    rng = np.random.default_rng(seed)

    print("Generate dataset: creating label...")

    labels = generate_labels(
        n_alerts,
        malicious_rate,
        rng
    )

    records = []

    for alert_id, label in enumerate(labels):
        print("Selecting profile...")
        profile = select_profile(label, rng)

        print("generating features...")
        features = generate_features(profile, rng)

        print("adding noise...")
        features = add_noise(
            features,
            rng,
            noise_std
        )

        record = {
            "alert_id": alert_id,
            **features,
            "label": label,
            "profile": profile
        }

        records.append(record)

    return pd.DataFrame(records)


def split_dataset(df, seed=42):

    development, remaining = train_test_split(
        df,
        test_size=0.40,
        random_state=seed,
        stratify=df["label"]
    )

    validation, test = train_test_split(
        remaining,
        test_size=0.50,
        random_state=seed,
        stratify=remaining["label"]
    )

    return development, validation, test


def main():

    df = generate_dataset(
        n_alerts=N_ALERTS,
        malicious_rate=MALICIOUS_RATE,
        seed=SEED
    )

    development, validation, test = split_dataset(
        df,
        seed=SEED
    )

    output_dir = (
        Path(__file__).resolve().parents[1] / "data"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        output_dir / "alerts.csv",
        index=False
    )

    development.to_csv(
        output_dir / "development.csv",
        index=False
    )

    validation.to_csv(
        output_dir / "validation.csv",
        index=False
    )

    test.to_csv(
        output_dir / "test.csv",
        index=False
    )

    print("--- Dataset generation completed. ---")

    print("\nClass distribution:")
    print(df["label"].value_counts())

    print("\nProfile distribution:")
    print(df["profile"].value_counts())

    print("\nDataset sizes:")
    print("Development:", len(development))
    print("Validation:", len(validation))
    print("Test:", len(test))


if __name__ == "__main__":
    main()

