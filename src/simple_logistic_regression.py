"""
--- LOGISTIC REGRESSION RESULTS ---

Accuracy:
0.862

Classification report:
              precision    recall  f1-score   support

           0       0.97      0.86      0.91       850
           1       0.52      0.87      0.65       150

    accuracy                           0.86      1000
   macro avg       0.75      0.86      0.78      1000
weighted avg       0.91      0.86      0.87      1000


Confusion matrix:
[[732 118]
 [ 20 130]]

ROC-AUC:
0.9337960784313726

Feature coefficients:
historical_risk      1.698227
alert_frequency      0.972266
threat_intel         0.761933
confidence           0.050037
severity            -0.350953
asset_criticality   -0.818092
dtype: float64
"""

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score
)

# 1. Load dataset
df = pd.read_csv("data/alerts.csv")

# 2. Inspect dataset
print("\nDataset shape:", df.shape)

print("\nLabel distribution:")
print(df["label"].value_counts(normalize=True))

print("\nMissing values:")
print(df.isnull().sum())

# 3. Select numerical features
FEATURES = [
    col for col in df.select_dtypes(include="number").columns
    if col not in ["label", "alert_id"]
]

X = df[FEATURES]
y = df["label"]

print("\nSelected features:")
print(FEATURES)

# 4. Split dataset (60/20/20)
development, remaining = train_test_split(
    df,
    test_size=0.4,
    random_state=42,
    stratify=y
)

validation, test = train_test_split(
    remaining,
    test_size=0.5,
    random_state=42,
    stratify=remaining["label"]
)

# 5. Initialize logistic regression
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        class_weight="balanced",
        random_state=42,
        max_iter=1000
    )
)

# 6. Train model
model.fit(
    development[FEATURES],
    development["label"]
)

# 7. Generate predictions
predictions = model.predict(
    validation[FEATURES]
)

probabilities = model.predict_proba(
    validation[FEATURES]
)[:, 1]

# 8. Evaluate model
print("\n--- LOGISTIC REGRESSION RESULTS ---")

print("\nAccuracy:")
print(accuracy_score(validation["label"], predictions))

print("\nClassification report:")
print(classification_report(
    validation["label"],
    predictions
))

print("\nConfusion matrix:")
print(confusion_matrix(
    validation["label"],
    predictions
))

print("\nROC-AUC:")
print(roc_auc_score(
    validation["label"],
    probabilities
))

# 9. Inspect feature coefficients
coefficients = pd.Series(
    model.named_steps["logisticregression"].coef_[0],
    index=FEATURES
)

print("\nFeature coefficients:")
print(coefficients.sort_values(ascending=False))