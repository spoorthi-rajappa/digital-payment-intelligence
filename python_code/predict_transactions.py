
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Find the main project folder
project_root = Path(__file__).resolve().parents[1]

# Load the original dataset
dataset_path = (
    project_root
    / "Dataset"
    / "creditcard.csv"
    / "creditcard.csv"
)

df = pd.read_csv(dataset_path)

print("Original dataset shape:", df.shape)

# DATA CLEANING
df["Time"] = pd.to_numeric(df["Time"], errors="coerce")
df = df.dropna(subset=["Time"])
df = df.dropna()

print("Cleaned dataset shape:", df.shape)

# Separate input features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Recreate the original train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# LOAD THE SAVED RANDOM FOREST MODEL
model_path = project_root / "fraud_detection_model.pkl"
rf_model = joblib.load(model_path)

print("\nRandom Forest model loaded successfully!")

# PREDICT ONLY ON UNSEEN TEST DATA

# APPLY SELECTED FRAUD DETECTION THRESHOLD
threshold = 0.4

fraud_probabilities = rf_model.predict_proba(X_test)[:, 1]

y_pred = (fraud_probabilities >= threshold).astype(int)
# CHECK FRAUD PROBABILITY OF MISSED CASES

results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred,
    "Fraud_Probability": fraud_probabilities
}, index=X_test.index)

missed_cases = results[
    (results["Actual"] == 1) &
    (results["Predicted"] == 0)
]

print("\nPROBABILITY OF MISSED FRAUD CASES:")
print(missed_cases.sort_values(
    by="Fraud_Probability",
    ascending=False
).to_string())
# IDENTIFY MISSED FRAUD TRANSACTIONS

missed_fraud = X_test[
    (y_test == 1) & (y_pred == 0)
]

print("\nMISSED FRAUD TRANSACTIONS:")
print(missed_fraud.head(10))

print("\nTotal Missed Fraud Transactions:")
print(len(missed_fraud))


# EVALUATION
print("\nINDEPENDENT TEST EVALUATION")

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nIndependent testing completed!")
