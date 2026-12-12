import re
from collections import Counter

import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

# FIND PROJECT FOLDER
project_root = Path(__file__).resolve().parents[2]

# LOAD CUSTOMER COMPLAINT DATASET
file_path = project_root / "Dataset" / "customer_complaints.csv"
df = pd.read_csv(file_path)

# FUNCTION TO IDENTIFY COMPLAINT CATEGORY

# FUNCTION TO IDENTIFY COMPLAINT CATEGORY
def identify_category(complaint):

    text = complaint.lower()

    if any(word in text for word in [
        "unauthorized", "without permission",
        "did not make", "not make this transaction"
    ]):
        return "Unauthorized Transaction"

    elif any(word in text for word in [
        "wrong account", "wrong recipient",
        "wrong account", "wrong account"
    ]):
        return "Incorrect Transfer"

    elif "wrong" in text and "account" in text:
        return "Incorrect Transfer"

    elif any(word in text for word in [
        "refund", "credited", "cancellation"
    ]):
        return "Refund Issue"

    elif any(word in text for word in [
        "twice", "duplicate", "extra amount",
        "wrong amount", "charged"
    ]):
        return "Incorrect or Duplicate Charge"

    elif any(word in text for word in [
        "merchant", "deliver", "product"
    ]):
        return "Merchant Issue"

    elif any(word in text for word in [
        "history", "access my payment"
    ]):
        return "Account or History Issue"

    elif any(word in text for word in [
        "failed", "pending", "stuck", "deducted"
    ]):
        return "Payment Failure"
    elif any(word in text for word in [
        "completed successfully", "transaction completed"
    ]):
        return "Payment Success"

    else:
        return "Other"


# FUNCTION TO IDENTIFY URGENCY
def identify_urgency(complaint):

    text = complaint.lower()

    if any(word in text for word in [
        "unauthorized", "without permission",
        "did not make", "wrong account",
        "wrong recipient"
    ]):
        return "High"

    elif any(word in text for word in [
        "failed", "refund", "duplicate",
        "deducted", "charged", "pending",
        "stuck", "not responding"
    ]):
        return "Medium"

    else:
        return "Low"


# FUNCTION TO IDENTIFY SENTIMENT

def identify_sentiment(complaint):

    text = complaint.lower()

    positive_words = [
        "successfully",
        "completed successfully",
        "received my refund"
    ]

    negative_words = [
        "failed", "unauthorized", "not received",
        "wrong", "deducted", "stuck",
        "without permission", "duplicate",
        "extra amount", "not responding",
        "too long", "pending", 
        "not completed", "taking too long",
        "not been credited", "not credited","did not make", "not deliver"
    ]

    if any(word in text for word in negative_words):
        return "Negative"

    elif any(word in text for word in positive_words):
        return "Positive"

    else:
        return "Neutral"




# APPLY ALL FUNCTIONS
df["Category"] = df["Complaint"].apply(identify_category)
df["Urgency"] = df["Complaint"].apply(identify_urgency)
df["Sentiment"] = df["Complaint"].apply(identify_sentiment)



# DISPLAY RESULTS
print("Categorized Customer Complaints:")
print(df)

# SAVE RESULTS
output_path = project_root / "Dataset" / "complaints_analyzed.csv"
df.to_csv(output_path, index=False)

print("\nComplaint analysis completed!")
print("Dataset Shape:", df.shape)

import matplotlib.pyplot as plt

# COUNT EACH SENTIMENT
sentiment_counts = df["Sentiment"].value_counts()

print("\nSentiment Summary:")
print(sentiment_counts)

# CREATE BAR CHART
plt.figure(figsize=(7, 5))

sentiment_counts.plot(kind="bar")

plt.title("Customer Complaint Sentiment Analysis")
plt.xlabel("Sentiment")
plt.ylabel("Number of Complaints")

plt.xticks(rotation=0)
plt.tight_layout()

# SAVE GRAPH
graph_path = Path(__file__).resolve().parent / "sentiment_analysis.png"
plt.savefig(graph_path)

plt.show()

# KEYWORD EXTRACTION

# COMBINE ALL CUSTOMER COMPLAINTS
all_complaints = " ".join(df["Complaint"].astype(str)).lower()

# EXTRACT WORDS
words = re.findall(r'\b[a-z]{3,}\b', all_complaints)

# REMOVE COMMON WORDS
stop_words = {
    "the", "and", "was", "but", "not", "this",
    "my", "from", "after", "for", "with", "has",
    "did", "are", "you", "your", "can", "cannot",
    "into", "its", "our", "that", "have"
}

# COUNT IMPORTANT WORDS
filtered_words = [
    word for word in words if word not in stop_words
]

word_counts = Counter(filtered_words)

# DISPLAY TOP 10 KEYWORDS
print("\nTop 10 Customer Complaint Keywords:")

for word, count in word_counts.most_common(10):
    print(word, ":", count)

# CREATE KEYWORD GRAPH
top_words = word_counts.most_common(10)

keyword_df = pd.DataFrame(
    top_words,
    columns=["Keyword", "Frequency"]
)

plt.figure(figsize=(9, 5))

plt.bar(keyword_df["Keyword"], keyword_df["Frequency"])

plt.title("Top 10 Customer Complaint Keywords")
plt.xlabel("Keywords")
plt.ylabel("Frequency")

plt.xticks(rotation=45)
plt.tight_layout()

# SAVE GRAPH
keyword_graph = Path(__file__).resolve().parent / "keyword_frequency.png"
plt.savefig(keyword_graph)

plt.show()

print("\nKeyword extraction completed!")

# CUSTOMER COMPLAINT CLUSTERING

# CONVERT TEXT INTO NUMERICAL FEATURES
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=100
)

X_text = vectorizer.fit_transform(df["Complaint"])

# CREATE K-MEANS MODEL
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

# GROUP SIMILAR COMPLAINTS
df["Cluster"] = kmeans.fit_predict(X_text)

# DISPLAY CLUSTER RESULTS
print("\nComplaint Clustering Results:")

for cluster in sorted(df["Cluster"].unique()):

    print("\nCluster:", cluster)

    complaints = df[df["Cluster"] == cluster]["Complaint"]

    for complaint in complaints:
        print("-", complaint)

# SAVE CLUSTERED DATASET
cluster_path = project_root / "Dataset" / "complaints_clustered.csv"

df.to_csv(cluster_path, index=False)

print("\nComplaint clustering completed!")
print("Dataset Shape:", df.shape)

# CLUSTER DISTRIBUTION GRAPH

# COUNT COMPLAINTS IN EACH CLUSTER
cluster_counts = df["Cluster"].value_counts().sort_index()

print("\nCluster Distribution:")
print(cluster_counts)

# CREATE BAR GRAPH
plt.figure(figsize=(8, 5))

cluster_counts.plot(kind="bar")

plt.title("Customer Complaint Cluster Distribution")
plt.xlabel("Cluster Number")
plt.ylabel("Number of Complaints")

plt.xticks(rotation=0)
plt.tight_layout()

# SAVE GRAPH
cluster_graph = Path(__file__).resolve().parent / "cluster_distribution.png"

plt.savefig(cluster_graph)

plt.show()

print("\nCluster distribution graph saved successfully!")
print(identify_sentiment("My refund has not been credited"))
test_complaint = "My refund has not been credited"

print("Test text:", test_complaint.lower())
print("Phrase found:", "not been credited" in test_complaint.lower())
print("Sentiment:", identify_sentiment(test_complaint))