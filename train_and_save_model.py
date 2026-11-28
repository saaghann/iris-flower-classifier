
import os
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 1. Load original Iris dataset
iris = load_iris(as_frame=True)

X = iris.data
y = iris.target

# 2. Split data for evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. Set up cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 4. Find the best K value
k_values = range(1, 21)
results = []

print("========== FINDING BEST K VALUE ==========")

for k in k_values:

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k))
    ])

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    mean_accuracy = scores.mean()
    results.append(mean_accuracy)

    print(f"K = {k:2d} | CV Accuracy = {mean_accuracy * 100:.2f}%")

best_k = list(k_values)[results.index(max(results))]

print("\nBest K Value:", best_k)

# 5. Train selected model on training data
final_model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=best_k))
])

final_model.fit(X_train, y_train)

# 6. Evaluate on unseen test data
predictions = final_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL EVALUATION ==========")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# 7. Retrain final model using all original records
final_model.fit(X, y)

# 8. Save model
os.makedirs("models", exist_ok=True)

model_path = "models/iris_knn_model.joblib"

joblib.dump(final_model, model_path)

print("\n========== MODEL SAVED ==========")
print("Location:", model_path)
print("Model saved successfully!")
