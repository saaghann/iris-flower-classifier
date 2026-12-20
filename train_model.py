
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
  
from sklearn.datasets import load_iris

# ==============================================
# PHASE 1: LOAD IRIS DATASET
# ==============================================

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target

df["species"] = df["species"].map({
    0: "setosa",
    1: "versicolor",
    2: "virginica"
})

print("========== IRIS FLOWER DATASET ==========")

print(df.head())

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== DATASET INFORMATION ==========")
print(df.info())

print("\n========== SPECIES DISTRIBUTION ==========")
print(df["species"].value_counts())

# Generate additional synthetic records
np.random.seed(42)

original_data = df.copy()

additional_records = original_data.sample(
    n=1850,
    replace=True,
    random_state=42
).copy()

# Add small variations to the flower measurements
features = iris.feature_names

for feature in features:
    noise = np.random.normal(
        loc=0,
        scale=original_data[feature].std() * 0.04,
        size=len(additional_records)
    )

    additional_records[feature] += noise

    # Keep values within the original dataset's range
    additional_records[feature] = additional_records[feature].clip(
        lower=original_data[feature].min(),
        upper=original_data[feature].max()
    )

# Combine original and synthetic records
df = pd.concat(
    [original_data, additional_records],
    ignore_index=True
)

# Shuffle the dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save dataset
import os

os.makedirs("data", exist_ok=True)
df.to_csv("data/iris_dataset.csv", index=False)

print("\n========== UPDATED DATASET ==========")
print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("\nSpecies distribution:")
print(df["species"].value_counts())

print("\nDataset saved to data/iris_dataset.csv")
