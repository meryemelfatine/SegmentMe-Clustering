import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Charger le dataset
df = pd.read_csv("Mall_Customers.csv")



# Aperçu du dataset
print("Dimensions du dataset :", df.shape)
print("\nAperçu des 5 premières lignes :")
print(df.head())

print("\nInfos sur le dataset :")
print(df.info())

print("\nStatistiques descriptives :")
print(df.describe())

# Vérifier les valeurs manquantes
print("\nValeurs manquantes par colonne :")
print(df.isnull().sum())

# Distribution des variables numériques
numeric_cols = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']

for col in numeric_cols:
    plt.figure(figsize=(6,4))
    sns.histplot(df[col], kde=True, bins=20)
    plt.title(f"Distribution de {col}")
    plt.show()

# Matrice de corrélation
plt.figure(figsize=(6,5))
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Matrice de corrélation")
plt.show()

# Boxplots pour détecter des valeurs extrêmes
for col in numeric_cols:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot de {col}")
    plt.show()
