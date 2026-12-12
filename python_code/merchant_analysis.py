
import pandas as pd
from pathlib import Path

# Find the project folder
project_root = Path(__file__).resolve().parents[1]

# Load merchant dataset
file_path = project_root / "Dataset" / "merchant_profiles.csv"

df = pd.read_csv(file_path)

# Display merchant information
print("Merchant Dataset:")
print(df)

# Display dataset details
print("\nDataset Shape:")
print(df.shape)

print("\nRisk Level Count:")
print(df["Risk_Level"].value_counts())

print("\nMerchant Status Count:")
print(df["Status"].value_counts())
