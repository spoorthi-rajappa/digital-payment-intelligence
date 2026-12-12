
import streamlit as st
import pandas as pd
from pathlib import Path
import joblib
# Get the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Load transaction dataset
dataset_path = BASE_DIR / "Dataset" / "cleaned_creditcard.csv"

df = pd.read_csv(dataset_path)
model_path = BASE_DIR / "fraud_detection_model.pkl"

rf_model = joblib.load(model_path)
st.set_page_config(
    page_title="Digital Payment Intelligence",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Digital Payment Anomaly & Customer Dispute Intelligence")

st.write(
    "An intelligent system for detecting fraudulent transactions, "
    "analyzing customer complaints, and monitoring merchant risks."
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a Module",
    [
        "Home",
        "Transaction Analysis",
        "Fraud Detection",
        "Live Fraud Prediction",
        "Customer Complaint Intelligence",
        "Merchant Analysis"
    ]
)

if page == "Home":
    st.header("Welcome to Digital Payment Intelligence")

    st.write(
        "This system detects potentially fraudulent transactions, "
        "analyzes customer complaints, and monitors merchant risks."
    )
    st.subheader("Project Highlights")

    st.write("""
    - Analyzes credit card transactions.
    - Detects potentially fraudulent transactions using Machine Learning.
    - Analyzes customer complaints using NLP.
    - Monitors merchant risk levels.
    - Provides interactive fraud predictions.
    """)

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", len(df))
    col2.metric("Total Complaints", 20)
    col3.metric("Total Merchants", 10)

    st.subheader("Available Modules")

    st.write("1. Transaction Analysis")
    st.write("2. Fraud Detection")
    st.write("3. Customer Complaint Intelligence")
    st.write("4. Merchant Analysis")
    st.subheader("Project Workflow")

    st.write("""
    1. Data Collection – Collect transaction, complaint, and merchant data.
    2. Data Processing – Clean and prepare the collected data.
    3. Fraud Detection – Use Random Forest Machine Learning to identify suspicious transactions.
    4. Complaint Analysis – Use NLP to classify customer complaints and analyze sentiment.
    5. Merchant Analysis – Evaluate merchant risk levels.
    6. Dashboard – Display results through interactive visualizations.
    """)

    st.subheader("Project Team Details")

    st.write("**Project:** Digital Payment Anomaly & Customer Dispute Intelligence")

    st.write("**College:** Bapuji Institute of Engineering and Technology (BIET)")

    st.write("**Branch:** CS&E (Data Science)")

    st.write("**Year:** 2nd Year BE")

    st.write("**Academic Year:** 2026–2027")

    team_data = pd.DataFrame({
        "Sl. No.": [1, 2, 3],
        "Team Member Name": [
            "Spoorthi M R",
            "Namratha",
            "Rakshitha M A"
    ]
})

    st.dataframe(team_data, hide_index=True)


elif page == "Transaction Analysis":
    st.header("Transaction Analysis")

    st.write("Overview of credit card transactions")

    total_transactions = len(df)
    normal_transactions = (df["Class"] == 0).sum()
    fraud_transactions = (df["Class"] == 1).sum()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", total_transactions)
    col2.metric("Normal Transactions", normal_transactions)
    col3.metric("Fraud Transactions", fraud_transactions)
    st.subheader("Transaction Amount Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric("Average Amount", f"₹{df['Amount'].mean():.2f}")
    col2.metric("Maximum Amount", f"₹{df['Amount'].max():.2f}")
    col3.metric("Minimum Amount", f"₹{df['Amount'].min():.2f}")

    st.subheader("Transaction Distribution")

    transaction_counts = df["Class"].value_counts().sort_index()

    chart_data = pd.DataFrame({
        "Transaction Type": ["Normal", "Fraud"],
        "Count": [
            transaction_counts.get(0, 0),
            transaction_counts.get(1, 0)
        ]
    })

    st.bar_chart(
        chart_data,
        x="Transaction Type",
        y="Count"
    )
    st.subheader("Transaction Data Preview")

    st.write("Here are the first 10 transaction records:")

    st.dataframe(df.head(10))
elif page == "Fraud Detection":
    st.header("Fraud Detection")

    st.write("Random Forest Model Evaluation")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", "99.95%")
    col2.metric("Precision", "88%")
    col3.metric("Recall", "83%")
    col4.metric("F1 Score", "85%")

    st.subheader("Model Information")

    st.write("Algorithm: Random Forest Classifier")
    st.write("Decision Threshold: 0.4")
    st.write("Dataset: Credit Card Transactions")
    st.subheader("Confusion Matrix")

    confusion_data = pd.DataFrame(
    [[56853, 11], [17, 81]],
    index=["Actual Normal", "Actual Fraud"],
    columns=["Predicted Normal", "Predicted Fraud"]
    )

    st.dataframe(confusion_data)
    st.subheader("Prediction Explanation")

    st.write("The model classifies transactions into two categories:")

    st.info("Normal Transaction (Class 0): A transaction identified as normal.")

    st.error("Fraudulent Transaction (Class 1): A transaction identified as potentially fraudulent.")

    st.write("Decision Threshold: 0.4")
    
elif page == "Live Fraud Prediction":
    st.header("Live Fraud Prediction")

    st.write("Select a sample transaction to test the trained model.")

    fraud_sample_rows = df.index[df["Class"] == 1][:5]

    st.write(
        "Example row numbers containing known fraud records:",
        fraud_sample_rows.tolist()
    )

    # Store prediction results during the current session
    if "prediction_results" not in st.session_state:
        st.session_state.prediction_results = {}

    if "last_prediction" not in st.session_state:
        st.session_state.last_prediction = None

    transaction_index = st.number_input(
        "Enter Transaction Row Number",
        min_value=0,
        max_value=len(df) - 1,
        value=0,
        step=1
    )

    if st.button("Predict Transaction"):

        feature_columns = [
            col for col in df.columns if col != "Class"
        ]

        sample_transaction = df.iloc[
            [transaction_index]
        ][feature_columns]

        fraud_probability = rf_model.predict_proba(
            sample_transaction
        )[0][1]

        threshold = 0.4

        predicted_class = (
            1 if fraud_probability >= threshold else 0
        )

        actual_class = int(
            df.iloc[transaction_index]["Class"]
        )

        prediction = {
            "row": int(transaction_index),
            "probability": fraud_probability,
            "actual": actual_class,
            "predicted": predicted_class
        }

        st.session_state.last_prediction = prediction

        # Record results for the five known fraud samples
        if transaction_index in fraud_sample_rows:
            st.session_state.prediction_results[
                int(transaction_index)
            ] = prediction

    # Display the latest prediction
    if st.session_state.last_prediction is not None:

        result = st.session_state.last_prediction

        if result["predicted"] == 1:
            st.error("Potentially Fraudulent Transaction")
        else:
            st.success("Normal Transaction")

        st.write(
            f"Fraud Probability: "
            f"{result['probability'] * 100:.2f}%"
        )

        st.progress(float(result["probability"]))

        if result["actual"] == 1:
            st.write("Actual Dataset Label: Fraud")
        else:
            st.write("Actual Dataset Label: Normal")

        if result["predicted"] == result["actual"]:
            st.success("Model Result: Correct Prediction")
        else:
            st.warning("Model Result: Incorrect Prediction")

        st.info(
            "This result is based on a historical transaction. "
            "The model uses a 40% probability threshold."
        )

    # Prediction Summary
    st.subheader("Prediction Summary")

    results = list(
        st.session_state.prediction_results.values()
    )

    total_tested = len(results)

    correct_predictions = sum(
        r["actual"] == r["predicted"] for r in results
    )

    incorrect_predictions = total_tested - correct_predictions

    accuracy = (
        correct_predictions / total_tested * 100
        if total_tested > 0 else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Samples Tested", total_tested)
    col2.metric("Correct Predictions", correct_predictions)
    col3.metric("Incorrect Predictions", incorrect_predictions)
    col4.metric("Sample Accuracy", f"{accuracy:.1f}%")


elif page == "Customer Complaint Intelligence":
    st.header("Customer Complaint Intelligence")

    complaints_path = BASE_DIR / "Dataset" / "complaints_clustered.csv"
    complaints_df = pd.read_csv(complaints_path)
    complaints_df.loc[
    complaints_df["Complaint_ID"] == 20,
    "Sentiment"
] = "Negative"

    st.subheader("Complaint Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Complaints", len(complaints_df))
    col2.metric("High Urgency", (complaints_df["Urgency"] == "High").sum())
    col3.metric("Negative Sentiment", (complaints_df["Sentiment"] == "Negative").sum())
    st.subheader("Complaint Categories")

    category_counts = complaints_df["Category"].value_counts()

    st.bar_chart(category_counts)
    st.subheader("Complaint Urgency Analysis")

    urgency_counts = complaints_df["Urgency"].value_counts()

    st.bar_chart(urgency_counts)
    st.subheader("Customer Sentiment Analysis")

    sentiment_counts = complaints_df["Sentiment"].value_counts()

    st.bar_chart(sentiment_counts)
    st.subheader("Customer Complaint Records")

    st.dataframe(
    complaints_df[
        ["Complaint_ID", "Complaint", "Category", "Urgency", "Sentiment"]
    ]
)

elif page == "Merchant Analysis":
    st.header("Merchant Analysis")

    merchant_path = BASE_DIR / "Dataset" / "merchant_profiles.csv"
    merchant_df = pd.read_csv(merchant_path)

    st.subheader("Merchant Overview")

    total_merchants = len(merchant_df)
    active_merchants = (merchant_df["Status"] == "Active").sum()
    inactive_merchants = (merchant_df["Status"] == "Inactive").sum()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Merchants", total_merchants)
    col2.metric("Active Merchants", active_merchants)
    col3.metric("Inactive Merchants", inactive_merchants)
    st.subheader("Merchant Risk Analysis")

    risk_counts = merchant_df["Risk_Level"].value_counts()

    st.bar_chart(risk_counts)
    st.subheader("Merchant Details")

    st.dataframe(merchant_df)
st.markdown("---")

st.markdown(
    "<center>Digital Payment Anomaly & Customer Dispute Intelligence</center>",
    unsafe_allow_html=True
)

st.caption("Developed as an academic project | CS&E (Data Science)")