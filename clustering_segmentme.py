# clustering_segmentme.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# 1. Charger le dataset
df = pd.read_csv("Mall_Customers.csv")

# 2. Sélectionner les colonnes utiles
X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]

# 3. Normaliser les données
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Trouver le nombre optimal de clusters (méthode du coude)
inertia = []
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(6,4))
plt.plot(K_range, inertia, marker='o')
plt.xlabel('Nombre de clusters (k)')
plt.ylabel('Inertia')
plt.title('Méthode du coude pour choisir k')
plt.show()

# 5. Appliquer K-Means avec k optimal (par exemple k=4)
k_optimal = 4
kmeans = KMeans(n_clusters=k_optimal, init='k-means++', random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# 6. Visualiser les clusters (revenu vs score de dépense)
plt.figure(figsize=(8,6))
sns.scatterplot(
    data=df,
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    palette='Set1',
    s=100
)
plt.title(f"Segmentation des clients (k={k_optimal})", fontsize=14)
plt.legend(title='Cluster')
plt.show()

# 7. Afficher les centres des clusters
centers = pd.DataFrame(kmeans.cluster_centers_, columns=X.columns)
print("\nCentres des clusters :")
print(centers)

# 8. Sauvegarder les données avec clusters
df.to_csv("Mall_Customers_with_clusters.csv", index=False)
print("✅ Clustering terminé. Résultat sauvegardé dans 'Mall_Customers_with_clusters.csv'")

