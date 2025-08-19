# 🛍️ SegmentMe-Clustering

Ce projet applique le **clustering K-Means** sur le dataset `Mall_Customers.csv` afin de segmenter les clients d’un centre commercial en fonction de leur **Age**, **Revenu Annuel**, et **Spending Score**.

---

## 📂 Contenu du projet
- `eda_segmentme.py` → Analyse exploratoire des données  
- `clustering_segmentme.py` → Application du clustering K-Means  
- `clustering_final.py` → Script pipeline final (nettoyage + clustering)  
- `clustering_scatter.py` → Visualisation 3D des clusters  
- `results/` → Images des clusters sauvegardées  
- `Mall_Customers.csv` → Dataset  

---

## 📊 Résultats
Exemple de visualisation :  

### 2D Clusters
![Clusters 2D](results/clusters.png)

### 3D Clusters
![Clusters 3D](results/clusters_3D.png)

---

## ⚙️ Installation
Clone le projet et installe les dépendances :
```bash
git clone https://github.com/meryemelfatine/SegmentMe-Clustering.git
cd SegmentMe-Clustering
pip install -r requirements.txt
