# clustering_final.py

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================
# 1. Charger les données
# ==========================
df = pd.read_csv("Mall_Customers.csv")

print("Aperçu des données :")
print(df.head())

# ==========================
# 2. Prétraitement
# ==========================
# On garde uniquement les colonnes utiles pour le clustering
X = df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]

# Normalisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================
# 3. Clustering avec k=4
# ==========================
k = 4
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

print("\nNombre d’éléments par cluster :")
print(df["Cluster"].value_counts())

# ==========================
# 4. Visualisation
# ==========================
plt.figure(figsize=(8,6))
sns.scatterplot(
    x=X_scaled[:,0], y=X_scaled[:,1],
    hue=df["Cluster"], palette="tab10", s=70
)
plt.title("Segmentation des clients (k=4)")
plt.xlabel("Age (normalisé)")
plt.ylabel("Revenu annuel (normalisé)")
plt.legend(title="Cluster")
plt.show()

# ==========================
# 5. Caractéristiques moyennes
# ==========================
print("\nCaractéristiques moyennes par cluster :")
print(df.groupby("Cluster")[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].mean())

