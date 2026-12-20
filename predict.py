
import joblib
import pandas as pd

# Load saved model
model = joblib.load("models/iris_knn_model.joblib")
 
species_names = {
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
}
  
print("=" * 45)
print("       IRIS FLOWER SPECIES PREDICTOR")
print("=" * 45)

# Function to accept valid measurements
def get_measurement(label, minimum, maximum):

    while True:
        try:
            value = float(input(f"Enter {label} (cm): "))

            if value <= 0:
                print("Error: Measurement must be greater than zero.")
            elif value < minimum or value > maximum:
                print(f"Error: Enter a value between {minimum} and {maximum}.")
            else:
                return value

        except ValueError:
            print("Error: Please enter a valid number.")


# Collect measurements
sepal_length = get_measurement("Sepal Length", 4.0, 8.0)
sepal_width = get_measurement("Sepal Width", 2.0, 4.5)
petal_length = get_measurement("Petal Length", 1.0, 7.0)
petal_width = get_measurement("Petal Width", 0.1, 2.6)

# Prepare input
flower_data = pd.DataFrame([{
    "sepal length (cm)": sepal_length,
    "sepal width (cm)": sepal_width,
    "petal length (cm)": petal_length,
    "petal width (cm)": petal_width
}])

# Prediction
prediction = model.predict(flower_data)
probabilities = model.predict_proba(flower_data)[0]

predicted_species = species_names[prediction[0]]

# Display result
print("\n" + "=" * 45)
print("          PREDICTION RESULT")
print("=" * 45)

print("Predicted Species:", predicted_species)

print("\nPrediction Probabilities:")

for species_id, probability in enumerate(probabilities):
    print(
        f"{species_names[species_id]}: "
        f"{probability * 100:.2f}%"
    )

print("=" * 45)
print("Prediction completed successfully!")
