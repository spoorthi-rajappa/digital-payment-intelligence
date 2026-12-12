
import pandas as pd

# CUSTOMER COMPLAINT DATASET

data = {
    "Complaint_ID": list(range(1, 21)),

    "Complaint": [
        "Money deducted but payment failed",
        "I did not make this transaction",
        "Refund not received after cancellation",
        "Payment was deducted twice",
        "My transaction is still pending",
        "Unauthorized payment from my account",
        "Merchant did not deliver my product",
        "Refund is taking too long",
        "Wrong amount was charged",
        "UPI payment failed but money was deducted",
        "I received my refund successfully",
        "My account was charged without permission",
        "Payment is stuck and not completed",
        "Duplicate transaction occurred",
        "I cannot access my payment history",
        "Money transferred to the wrong account",
        "Merchant is not responding to my complaint",
        "Transaction completed successfully",
        "I was charged an extra amount",
        "My refund has not been credited"
    ]
}

# CREATE DATAFRAME
df = pd.DataFrame(data)

# DISPLAY DATASET
print("Customer Complaint Dataset:")
print(df)

# SAVE DATASET AS CSV
df.to_csv("Dataset/customer_complaints.csv", index=False)

print("\nCustomer complaint dataset saved successfully!")
print("Dataset Shape:", df.shape)
