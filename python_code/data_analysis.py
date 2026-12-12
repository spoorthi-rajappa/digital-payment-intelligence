
import pandas as pd

# Load the transaction dataset
df = pd.read_csv(r"C:\Users\Spoorthi\OneDrive\Documents\Digital Payment Intelligence\Dataset\creditcard.csv\creditcard.csv")

# Display first five transactions
print("First five transactions:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Display number of rows and columns
print("\nDataset Shape:")
print(df.shape)

# Count normal and fraudulent transactions
print("\nTransaction Classification:")
print(df["Class"].value_counts())
import matplotlib.pyplot as plt
import seaborn as sns

# Count normal and fraudulent transactions
counts = df["Class"].value_counts()

# Create bar chart
plt.figure(figsize=(7, 5))
sns.barplot(x=counts.index,
 y=counts.values)

plt.title("Normal vs Fraudulent Transactions")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")
plt.xticks([0, 1], ["Normal", "Fraud"])

plt.show()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check data types
print("\nData Types:")
print(df.dtypes)

# Display rows containing missing values
print("\nRows with Missing Values:")
print(df[df.isnull().any(axis=1)])

# Check unusual Time values
print("\nTime column sample:")

print(df["Time"].tail(10))
print("\nRows with Missing Values:")
print(df[df.isnull().any(axis=1)].to_string())

print("\nLast 10 rows:")
print(df.tail(10).to_string())
import matplotlib.pyplot as plt

# Count normal and fraud transactions
class_counts = df["Class"].value_counts()

# Create bar graph
plt.figure(figsize=(8, 5))

class_counts = df["Class"].value_counts()
class_counts.plot(kind="bar")

plt.title("Normal vs Fraud Transactions")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    r"C:\Users\Spoorthi\OneDrive\Documents\Digital Payment Intelligence\transaction_graph.png"
)

print("Graph saved successfully!")

plt.show()
# DATA CLEANING
print("\nMissing Values:")
print(df.isnull().sum())
# CONVERT TIME TO NUMERIC

df["Time"] = pd.to_numeric(df["Time"], errors="coerce")

df = df.dropna(subset=["Time"])

print("\nTime Data Type:")
print(df["Time"].dtype)

print("\nTransaction Time Statistics:")
print(df["Time"].describe())

# Remove rows with missing values
df = df.dropna()
df.to_csv(
    "Dataset/cleaned_creditcard.csv",
    index=False
)

print("\nDataset after cleaning:")
print(df.shape)
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# TRANSACTION AMOUNT ANALYSIS

print("\nTransaction Amount Statistics:")
print(df["Amount"].describe())
# TRANSACTION AMOUNT DISTRIBUTION

plt.figure(figsize=(8, 5))

plt.hist(df["Amount"], bins=50)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Number of Transactions")

plt.tight_layout()
plt.savefig("amount_distribution.png")
plt.show()
# COMPARE NORMAL AND FRAUD TRANSACTION AMOUNTS

print("\nAmount Statistics by Transaction Class:")

print(df.groupby("Class")["Amount"].describe())
# NORMAL VS FRAUD AMOUNT COMPARISON

plt.figure(figsize=(8, 5))

df.boxplot(column="Amount", by="Class")

plt.title("Transaction Amount: Normal vs Fraud")
plt.suptitle("")
plt.xlabel("Class (0 = Normal, 1 = Fraud)")
plt.ylabel("Transaction Amount")

plt.tight_layout()
plt.savefig("amount_comparison.png")
plt.show()
# TRANSACTION TIME ANALYSIS

print("\nTransaction Time Statistics:")

print(df["Time"].describe())
# TRANSACTION TIME DISTRIBUTION

plt.figure(figsize=(8, 5))

plt.hist(df["Time"], bins=50)

plt.title("Transaction Time Distribution")
plt.xlabel("Time (Seconds)")
plt.ylabel("Number of Transactions")

plt.tight_layout()
plt.savefig("time_distribution.png")
plt.show()
# FRAUD VS NORMAL TRANSACTIONS OVER TIME

plt.figure(figsize=(10, 5))

for class_value in [0, 1]:
    subset = df[df["Class"] == class_value]

    plt.hist(
        subset["Time"],
        bins=50,
        alpha=0.5,
        label="Normal" if class_value == 0 else "Fraud"
    )

plt.title("Normal vs Fraud Transactions Over Time")
plt.xlabel("Time (Seconds)")
plt.ylabel("Number of Transactions")
plt.legend()

plt.tight_layout()
plt.savefig("fraud_vs_normal_time.png")
plt.show()
# MACHINE LEARNING DATA PREPARATION

from sklearn.model_selection import train_test_split

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

print("\nTraining Class Distribution:")
print(y_train.value_counts())
# FEATURE SCALING

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("\nScaled Training Data Shape:")
print(X_train_scaled.shape)

print("\nScaled Testing Data Shape:")
print(X_test_scaled.shape)
# LOGISTIC REGRESSION MODEL

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

model = LogisticRegression(max_iter=1000, class_weight="balanced")

model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
# RANDOM FOREST MODEL

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("\nRandom Forest Confusion Matrix:")
print(confusion_matrix(y_test, rf_pred))

print("\nRandom Forest Classification Report:")
print(classification_report(y_test, rf_pred))
# SAVE TRAINED MODEL

import joblib

joblib.dump(rf_model, "fraud_detection_model.pkl")

print("\nRandom Forest model saved successfully!")