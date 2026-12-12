
import mysql.connector
import pandas as pd
from getpass import getpass

# Connect to MySQL
connection = mysql.connector.connect(
    host="localhost",
    user="root",
    password=getpass("Enter MySQL password: "),
    database="digital_payment_intelligence"
)

print("MySQL connection successful!")

# Fetch transactions from MySQL
query = "SELECT * FROM transactions LIMIT 10"

df = pd.read_sql(query, connection)

print("\nFirst 10 transactions:")
print(df)

print("\nDataset shape:")
print(df.shape)

connection.close()
print("\nConnection closed!")
