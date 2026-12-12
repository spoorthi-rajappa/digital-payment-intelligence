# 💳 Digital Payment Anomaly & Customer Dispute Intelligence

### An Intelligent Approach Using Machine Learning, Data Analytics and Natural Language Processing (NLP)
## 📌 Project Overview

Digital payments have become an essential part of everyday life. However, they may involve fraudulent transactions, payment failures, duplicate charges, refund issues and other customer disputes.

**Digital Payment Anomaly & Customer Dispute Intelligence** is a data-driven project that combines Machine Learning, Data Analytics, Natural Language Processing (NLP), and MySQL to analyze transaction patterns, identify potentially fraudulent transactions and understand customer complaints.

The project provides an interactive Streamlit dashboard to explore transaction insights, fraud predictions, customer complaint patterns and merchant risk profiles.
## ❗ Problem Statement

Digital payment systems generate large amounts of transaction data. Identifying unusual transaction patterns and understanding customer complaints manually can be challenging.

There is a need for an intelligent system that can:
- Detect potentially fraudulent transactions.
- Analyze transaction behaviour and patterns.
- Identify common customer complaint categories.
- Understand complaint sentiment and urgency.
- Evaluate merchant risk profiles.

This project addresses these challenges through Machine Learning, NLP and data analytics.
## 🎯 Project Objectives

- To analyze digital payment transaction data.
- To classify transactions as normal or potentially fraudulent.
- To build and evaluate a Machine Learning fraud detection model.
- To analyze customer complaints using NLP techniques.
- To identify complaint categories, sentiment and urgency.
- To examine merchant profiles and risk levels.
- To develop an interactive dashboard using Streamlit.

## 🛠️ Technologies Used

- 🐍 **Python** – Main programming language
- 🐼 **Pandas** – Data manipulation and analysis
- 🔢 **NumPy** – Numerical operations
- 🤖 **Scikit-learn** – Machine Learning and model evaluation
- 📈 **Matplotlib** – Data visualization
- 🧠 **NLP** – Customer complaint analysis
- 📝 **TF-IDF** – Text feature extraction
- 🔍 **K-Means Clustering** – Grouping similar complaints
- 🗄️ **MySQL** – Database management
- 🌐 **Streamlit** – Interactive dashboard development
- 💾 **Joblib** – Saving and loading the trained model
- 🐙 **Git & GitHub** – Version control and project hosting

### 💻 Programming Languages
- Python
- SQL
  
- ## ✨ Main Features & Modules
### 🏠 1. Home Dashboard
- Provides an overview of the project.
- Displays important transaction statistics and insights.

### 📊 2. Transaction Analysis
- Analyzes transaction data.
- Visualizes transaction amounts and patterns.
- Compares normal and fraudulent transactions.

### 🤖 3. Fraud Detection
- Uses a trained Random Forest Machine Learning model.
- Classifies transactions as normal or potentially fraudulent.
- Displays model prediction results.

### 🔮 4. Live Fraud Prediction
- Allows users to select a transaction row from the available dataset.
- Predicts the probability of fraud using the trained model.

### 💬 5. Customer Complaint Intelligence
- Analyzes customer complaint text using NLP.
- Categorizes complaints.
- Performs sentiment analysis.
- Identifies complaint urgency.
- Uses TF-IDF and K-Means clustering to analyze complaint patterns.

### 🏪 6. Merchant Analysis
- Analyzes merchant profiles.
- Examines merchant categories and risk levels.
- Displays merchant-related insights.

  ## 🧠 Machine Learning Model

This project uses a **Random Forest Classifier** to identify potentially fraudulent transactions.

### Model Details
- 🤖 Algorithm: Random Forest Classifier
- ⚖️ Class balancing: `class_weight='balanced'`
- 🎯 Decision threshold: 0.4 (tuned threshold)
- 📊 Input: Transaction features
- 📌 Output: Normal or Fraud prediction

### Model Evaluation

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The trained model is saved as `fraud_detection_model.pkl` and loaded by the dashboard for predictions.

## 📂 Dataset Information

The project uses transaction data, merchant information and customer complaint data.

- 💳 **Credit Card Transactions:** Transaction features and fraud labels.
- 🏪 **Merchant Profiles:** Merchant categories and risk information.
- 💬 **Customer Complaints:** Complaint descriptions, categories, urgency and sentiment.

**Note:** Large transaction CSV files are not included in this public repository because of their file size. Obtain the original dataset from its authorized source before running the complete project.

## 📁 Project Structure

```text
Digital-Payment-Intelligence/
│
├── Dashboard/
│   └── app.py
│
├── Dataset/
│   ├── complaints_analyzed.csv
│   ├── complaints_clustered.csv
│   ├── customer_complaints.csv
│   └── merchant_profiles.csv
│
├── python_code/
│   ├── NLP/
│   │   ├── analyze_complaints.py
│   │   └── create_complaints.py
│   │
│   ├── data_analysis.py
│   ├── merchant_analysis.py
│   ├── predict_transactions.py
│   ├── tune_fraud_threshold.py
│   └── evaluate_tuned_threshold.py
│
├── fraud_detection_model.pkl
├── amount_comparison.png
├── amount_distribution.png
├── fraud_vs_normal_time.png
├── time_distribution.png
├── transaction_graph.png
│
├── .gitignore
├── LICENSE
└── README.md
```

## ▶️ How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/spoorthi-rajappa/digital-payment-intelligence.git
```

### 2. Navigate to the Project Folder

```bash
cd digital-payment-intelligence
```

### 3. Install Required Libraries

```bash
pip install pandas numpy scikit-learn matplotlib streamlit mysql-connector-python joblib
```

### 4. Configure the Dataset and MySQL

- Obtain the transaction dataset from its authorized source.
- Place the required dataset files in the appropriate `Dataset/` folder.
- Configure your local MySQL database.
- Update database settings as required. Do not publish passwords or credentials.

### 5. Run the Dashboard

```bash
cd Dashboard
python -m streamlit run app.py
```

The dashboard will open in your web browser at the local Streamlit address.

## 👩‍💻 Project Team

**Department:** Computer Science & Engineering (Data Science)  
**Programme:** Bachelor of Engineering (BE)  
**Academic Year:** 2026–2027  
**Institution:** Bapuji Institute of Engineering and Technology (BIET), Davangere, Karnataka.

### Team Members
- Spoorthi M R
- Namratha
- Rakshitha M A

  ## 🚀 Future Enhancements

- Deploy the Streamlit dashboard online.
- Integrate real-time transaction data from a secure, authorized source.
- Improve fraud detection using additional machine learning models.
- Expand customer complaint datasets and NLP analysis.
- Add more interactive reports and visualizations.

  ## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## 📸 Project Dashboard Screenshots

Explore the different modules of our Digital Payment Anomaly & Customer Dispute Intelligence system.

### 🏠 Home Dashboard

![Home Dashboard](screenshots/home.png)
### 📊 Transaction Analysis

![Transaction Analysis](screenshots/transaction-analysis.png)
![Transaction Analysis](screenshots/transaction-analysis(2).png)
### 🛡️ Fraud Detection

![Fraud Detection](screenshots/fraud-detection.png)
### 🔍 Live Fraud Prediction

![Live Fraud Prediction](screenshots/live-fraud-detection.png)
### 📝 Customer Complaint Intelligence

![Customer Complaint Intelligence](screenshots/cust-comp-intel.png)
### 🏪 Merchant Analysis

![Merchant Analysis](screenshots/merchant-analysis.png)

