import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("/content/Dataset.csv")
df.head()

features = ['Total Spend', 'Items Purchased', 'Days Since Last Purchase', 'Average Rating']
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

inertia = []
K = range(1, 10)
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(K, inertia, 'bo-')
plt.xlabel('Number of clusters')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.show()

optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

centroids = scaler.inverse_transform(kmeans.cluster_centers_)
centroid_df = pd.DataFrame(centroids, columns=features)
print("Cluster Centroids:\n", centroid_df)

plt.figure(figsize=(8,6))
sns.scatterplot(data=df, x='Total Spend', y='Items Purchased', hue='Cluster', palette='Set1', s=100)
plt.title('Customer Segmentation (2D)')
plt.show()

for i in range(optimal_k):
    print(f"\nCluster {i} Summary:")
    print(df[df['Cluster']==i][features].describe())