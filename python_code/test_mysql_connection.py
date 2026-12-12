
import mysql.connector
from getpass import getpass

username = input("Enter MySQL username: ")
password = getpass("Enter MySQL password: ")

try:
    connection = mysql.connector.connect(
        host="localhost",
        user=username,
        password=password,
        database="digital_payment_intelligence",
        port=3306
    )

    if connection.is_connected():
        print("MySQL connection successful!")

    connection.close()

except mysql.connector.Error as error:
    print("Connection failed:", error)
