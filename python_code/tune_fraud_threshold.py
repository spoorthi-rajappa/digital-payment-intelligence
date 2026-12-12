
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

# PROJECT PATH
project_root = Path(__file__).resolve().parents[1]

dataset_path = project_root / "Dataset" / "creditcard.csv" / "creditcard.csv"

# LOAD AND CLEAN DATA
df = pd.read_csv(dataset_path)

df["Time"] = pd.to_numeric(df["Time"], errors="coerce")
df = df.dropna(subset=["Time"])
df = df.dropna()

X = df.drop("Class", axis=1)
y = df["Class"]

# ORIGINAL 80% TRAINING AND 20% TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# CREATE A VALIDATION SET FROM TRAINING DATA
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.25,
    random_state=42,
    stratify=y_train
)

# TRAIN A TEMPORARY RANDOM FOREST MODEL
rf_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_subtrain, y_subtrain)

# GET FRAUD PROBABILITIES FOR VALIDATION DATA
probabilities = rf_model.predict_proba(X_val)[:, 1]

# TEST DIFFERENT THRESHOLDS
thresholds = [0.5, 0.4, 0.3, 0.2, 0.1]

print("\nVALIDATION RESULTS")
print("------------------")

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    print(f"\nThreshold: {threshold}")
    print(f"True Positives: {tp}")
    print(f"Missed Frauds: {fn}")
    print(f"False Alarms: {fp}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1 Score: {f1:.3f}")
