
import pandas as pd
import mysql.connector
from getpass import getpass

# Load analyzed complaint data
df = pd.read_csv("Dataset/complaints_clustered.csv")

# Connect to MySQL
username = input("Enter MySQL username: ")
password = getpass("Enter MySQL password: ")

connection = mysql.connector.connect(
    host="localhost",
    user=username,
    password=password,
    database="digital_payment_intelligence",
    port=3306
)

cursor = connection.cursor()

# Insert complaints into MySQL
query = """
INSERT INTO customer_complaints
(Complaint_ID, Complaint, Category, Urgency, Sentiment, Cluster)
VALUES (%s, %s, %s, %s, %s, %s)
"""

for _, row in df.iterrows():
    cursor.execute(query, (
        int(row["Complaint_ID"]),
        row["Complaint"],
        row["Category"],
        row["Urgency"],
        row["Sentiment"],
        int(row["Cluster"])
    ))

connection.commit()

print("Customer complaints imported successfully!")

cursor.close()
connection.close()
