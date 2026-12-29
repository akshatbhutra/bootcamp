
# ==========================================
# CUSTOMER SEGMENTATION USING K-MEANS
# ==========================================

# 1. Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ==========================================
# 2. Load dataset
# ==========================================

# Replace with your actual CSV file name
df = pd.read_csv("customers.csv")

print("Dataset loaded successfully!")
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:", df.shape)

# ==========================================
# 3. Select features
# ==========================================

cols = [
    "orders_last_year",
    "avg_basket",
    "days_since_last"
]

# Check whether required columns exist
missing_cols = [col for col in cols if col not in df.columns]

if missing_cols:
    raise ValueError(f"Missing columns in dataset: {missing_cols}")

# Convert features to numeric
for col in cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# ==========================================
# 4. Handle missing and invalid values
# ==========================================

df = df.dropna(subset=cols).copy()

# Remove infinite values
df = df[np.isfinite(df[cols]).all(axis=1)].copy()

if len(df) < 7:
    raise ValueError("At least 7 valid customer records are required.")

print("\nCleaned dataset shape:", df.shape)

# ==========================================
# 5. Standardize features
# ==========================================

scaler = StandardScaler()

feats = scaler.fit_transform(df[cols])

# ==========================================
# 6. Find optimal number of clusters
# ==========================================

inertias = []
silhouette_scores = []

print("\nK-Means Evaluation:")
print("-------------------------------")
print("Clusters | Inertia | Silhouette")

max_k = min(6, len(df) - 1)

for k in range(2, max_k + 1):

    km = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=0
    )

    labels = km.fit_predict(feats)

    inertia = km.inertia_
    score = silhouette_score(feats, labels)

    inertias.append(inertia)
    silhouette_scores.append(score)

    print(k, round(inertia), round(score, 3))

# ==========================================
# 7. Visualize Elbow Method
# ==========================================

k_values = range(2, max_k + 1)

plt.figure(figsize=(8, 5))
plt.plot(k_values, inertias, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.grid(True)
plt.show()

# ==========================================
# 8. Visualize Silhouette Scores
# ==========================================

plt.figure(figsize=(8, 5))
plt.plot(k_values, silhouette_scores, marker="o", color="green")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score Analysis")
plt.grid(True)
plt.show()

# ==========================================
# 9. Apply final K-Means model
# ==========================================

# Choose 4 clusters based on your analysis
final_k = 4

if final_k >= len(df):
    raise ValueError("Number of clusters must be smaller than dataset size.")

kmeans = KMeans(
    n_clusters=final_k,
    n_init=10,
    random_state=0
)

df["segment"] = kmeans.fit_predict(feats)

print("\nCustomer segmentation completed!")

# ==========================================
# 10. Analyze customer segments
# ==========================================

segment_summary = df.groupby("segment")[cols].mean().round(1)

print("\nCustomer Segment Summary:")
print(segment_summary)

# Count customers in each segment
print("\nCustomers per Segment:")
print(df["segment"].value_counts().sort_index())

# ==========================================
# 11. Add business-friendly segment names
# ==========================================

# Segment names are assigned based on actual
# customer behavior after examining the summary.

print("\nSegment Profile:")
print(segment_summary)

# ==========================================
# 12. Visualize segment distribution
# ==========================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="segment",
    hue="segment",
    palette="viridis",
    legend=False
)

plt.title("Customer Distribution by Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")
plt.show()

# ==========================================
# 13. Visualize customer segments
# ==========================================

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="orders_last_year",
    y="avg_basket",
    hue="segment",
    palette="viridis",
    s=80
)

plt.title("Customer Segmentation")
plt.xlabel("Orders Last Year")
plt.ylabel("Average Basket Value")
plt.legend(title="Segment")
plt.show()

# ==========================================
# 14. Export segmented dataset
# ==========================================

df.to_csv("customer_segments.csv", index=False)

segment_summary.to_csv("segment_summary.csv")

print("\nFiles exported successfully:")
print("1. customer_segments.csv")
print("2. segment_summary.csv")

print("\nFinal Dataset:")
print(df.head(10))
