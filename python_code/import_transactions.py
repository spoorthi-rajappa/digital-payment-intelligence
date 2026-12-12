
import pandas as pd
import mysql.connector
from getpass import getpass

# 1. Read the CSV dataset
file_path = (
    r"C:\Users\Spoorthi\OneDrive\Documents"
    r"\Digital Payment Intelligence\Dataset"
    r"\creditcard.csv\creditcard.csv"
)

df = pd.read_csv(file_path, low_memory=False)

# 2. Clean the dataset
df["Time"] = pd.to_numeric(df["Time"], errors="coerce")

df = df.dropna(subset=["Time"]).reset_index(drop=True)

print("CSV loaded and cleaned!")
print("Valid dataset shape:", df.shape)


print("Remaining rows to import:", len(df))

# 4. Connect to MySQL
password = getpass("Enter MySQL root password: ")

connection = mysql.connector.connect(
    host="localhost",
    user="root",
    password=password,
    database="digital_payment_intelligence",
    port=3306
)

cursor = connection.cursor()

# 5. Insert records in batches
columns = list(df.columns)

column_names = ", ".join(f"`{col}`" for col in columns)
placeholders = ", ".join(["%s"] * len(columns))

sql = f"""
INSERT INTO transactions ({column_names})
VALUES ({placeholders})
"""

batch_size = 1000

for start in range(0, len(df), batch_size):
    batch = df.iloc[start:start + batch_size]

    values = [
        tuple(
            None if pd.isna(value) else
            int(value) if col in ("Time", "Class") else float(value)
            for col, value in zip(columns, row)
        )
        for row in batch.itertuples(index=False, name=None)
    ]

    cursor.executemany(sql, values)
    connection.commit()

    print(f"Imported {min(start + batch_size, len(df))} / {len(df)}")

cursor.close()
connection.close()

print("Transaction import completed!")

