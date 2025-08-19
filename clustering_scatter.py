import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D

# ==========================
# 1. Charger les données
# ==========================
df = pd.read_csv("Mall_Customers.csv")

# Colonnes utiles pour le clustering
X = df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]

# Normalisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================
# 2. Clustering KMeans (k=4)
# ==========================
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# Créer le dossier results s’il n’existe pas
os.makedirs("results", exist_ok=True)

# ==========================
# 3. Scatter Plot 2D (Age vs Revenu annuel)
# ==========================
plt.figure(figsize=(8,6))
sns.scatterplot(
    x=X_scaled[:,0], y=X_scaled[:,1],
    hue=df["Cluster"], palette="tab10", s=70
)
plt.title("Segmentation des clients (2D, k=4)")
plt.xlabel("Age (normalisé)")
plt.ylabel("Revenu annuel (normalisé)")
plt.legend(title="Cluster")
plt.savefig("results/clusters_2D.png")
plt.show()

# ==========================
# 4. Scatter Plot 3D (Age, Revenu, Spending Score)
# ==========================
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot(111, projection="3d")

scatter = ax.scatter(
    df["Age"],
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"], cmap="tab10", s=70
)

ax.set_title("Segmentation des clients (3D, k=4)")
ax.set_xlabel("Age")
ax.set_ylabel("Revenu annuel (k$)")
ax.set_zlabel("Spending Score")
plt.legend(*scatter.legend_elements(), title="Cluster")
plt.savefig("results/clusters_3D.png")
plt.show()
