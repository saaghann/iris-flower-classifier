 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
   
# Load dataset
df = pd.read_csv("data/iris_dataset.csv")

# 1. Basic information
print("========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("\nFirst 5 records:")
print(df.head())

# 2. Dataset information
print("\n========== DATASET INFORMATION ==========")
df.info()

# 3. Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 4. Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# 5. Species distribution
print("\n========== SPECIES DISTRIBUTION ==========")
print(df["species"].value_counts())

# 6. Average measurements by species
print("\n========== AVERAGE MEASUREMENTS ==========")
print(df.groupby("species").mean(numeric_only=True))

# 7. Correlation analysis
print("\n========== CORRELATION MATRIX ==========")
print(df.select_dtypes(include="number").corr())

# 8. Species distribution chart
plt.figure(figsize=(7, 35))
ax=sns.countplot(data=df, x="species")
ax.set_yticks(range(0, 751, 15))
ax.grid(
    axis="y",
    linestyle="-",
    linewidth=0.5,
    alpha=0.5
)
ax.set_axisbelow(True)
plt.title("Iris Species Distribution")
plt.savefig("species_distribution.png")
plt.show()

# 9. Sepal length comparison
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="species", y="sepal length (cm)")
plt.title("Sepal Length by Species")
plt.savefig("sepal_length_comparison.png")
plt.show()

# 10. Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Feature Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()

print("\nEDA completed successfully!")
