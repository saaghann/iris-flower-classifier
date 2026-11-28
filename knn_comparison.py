
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# ==========================================
# 1. LOAD ORIGINAL IRIS DATASET
# ==========================================

iris = load_iris(as_frame=True)

X = iris.data
y = iris.target

print("========== IRIS DATASET ==========")
print("Total Records:", len(X))
print("Total Features:", X.shape[1])
print("Target Classes:", iris.target_names)

# ==========================================
# 2. SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLITTING ==========")
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# ==========================================
# 3. CROSS-VALIDATION SETUP
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# ==========================================
# 4. COMPARE DIFFERENT K VALUES
# ==========================================

k_values = range(1, 21)

test_accuracies = []
cv_accuracies = []

print("\n========== K VALUE COMPARISON ==========")

for k in k_values:

    model = KNeighborsClassifier(n_neighbors=k)

    # Train using training data
    model.fit(X_train, y_train)

    # Test accuracy
    predictions = model.predict(X_test)

    test_accuracy = accuracy_score(
        y_test,
        predictions
    )

    # Cross-validation accuracy on training data
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    mean_cv_accuracy = scores.mean()

    test_accuracies.append(test_accuracy)
    cv_accuracies.append(mean_cv_accuracy)

    print(
        f"K = {k:2d} | "
        f"Test Accuracy = {test_accuracy * 100:.2f}% | "
        f"CV Accuracy = {mean_cv_accuracy * 100:.2f}%"
    )

# ==========================================
# 5. FIND BEST K VALUE
# ==========================================

best_index = cv_accuracies.index(max(cv_accuracies))

best_k = list(k_values)[best_index]
best_accuracy = cv_accuracies[best_index]

print("\n========== BEST K VALUE ==========")
print("Best K:", best_k)
print(f"Cross-Validation Accuracy: {best_accuracy * 100:.2f}%")

# ==========================================
# 6. VISUALIZE ACCURACY COMPARISON
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    list(k_values),
    [a * 100 for a in test_accuracies],
    marker="o",
    label="Test Accuracy"
)

plt.plot(
    list(k_values),
    [a * 100 for a in cv_accuracies],
    marker="s",
    label="Cross-Validation Accuracy"
)

plt.xticks(list(k_values))

plt.xlabel("K Value")
plt.ylabel("Accuracy (%)")

plt.title("KNN Accuracy Comparison")

plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig("knn_k_comparison.png", dpi=300)

plt.show()

print("\nKNN comparison completed successfully!")
