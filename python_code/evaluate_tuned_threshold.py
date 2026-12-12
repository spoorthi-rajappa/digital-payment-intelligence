
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

# PROJECT PATH
project_root = Path(__file__).resolve().parents[1]

dataset_path = project_root / "Dataset" / "creditcard.csv" / "creditcard.csv"
model_path = project_root / "fraud_detection_model.pkl"

# LOAD DATA
df = pd.read_csv(dataset_path)

df["Time"] = pd.to_numeric(df["Time"], errors="coerce")
df = df.dropna(subset=["Time"])
df = df.dropna()

X = df.drop("Class", axis=1)
y = df["Class"]

# SAME ORIGINAL TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# LOAD ORIGINAL SAVED MODEL
rf_model = joblib.load(model_path)

# GET FRAUD PROBABILITIES
probabilities = rf_model.predict_proba(X_test)[:, 1]

# APPLY SELECTED THRESHOLD
threshold = 0.4
predictions = (probabilities >= threshold).astype(int)

# EVALUATE
print("\nTUNED THRESHOLD TEST RESULTS")
print("Threshold:", threshold)

print("\nAccuracy:", accuracy_score(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))
