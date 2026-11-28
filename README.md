# Iris Flower Classifier 🌸

A beginner-friendly Machine Learning project that predicts Iris flower species using the K-Nearest Neighbors (KNN) classification algorithm.

## Features

- Iris dataset exploration and analysis
- Synthetic dataset generation (2,000 records)
- Exploratory Data Analysis (EDA)
- Species distribution visualization
- Feature correlation heatmap
- KNN classification model
- Comparison of different K values
- 5-Fold Cross-Validation
- Model saving using Joblib
- Flower species prediction
- Input validation and error handling

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Project Structure

```text
iris-flower-classifier/
│
├── data/
│   └── iris_dataset.csv
│
├── models/
│   └── iris_knn_model.joblib
│
├── train_model.py
├── eda.py
├── model_training.py
├── knn_comparison.py
├── train_and_save_model.py
├── predict.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset

The project uses the original Iris dataset containing 150 records and generates 1,850 additional synthetic variations for exploratory analysis.

The synthetic records are not independently collected observations. Model evaluation uses the original 150 records to avoid synthetic near-duplicates crossing the training and testing split.

## Machine Learning Algorithm

K-Nearest Neighbors (KNN) is used to classify flowers into three species:

1. Setosa
2. Versicolor
3. Virginica

The project compares K values from 1 to 20 and uses 5-Fold Cross-Validation to select a suitable value.

## How to Run

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Run Exploratory Data Analysis

```bash
python eda.py
```

### 4. Train and save the model

```bash
python train_and_save_model.py
```

### 5. Predict flower species

```bash
python predict.py
```

## Learning Outcomes

- Understanding classification algorithms
- Working with Pandas and NumPy
- Performing Exploratory Data Analysis
- Understanding training and testing datasets
- Applying cross-validation
- Evaluating classification models
- Saving and loading trained ML models

## Disclaimer

This project is developed for educational purposes. Synthetic data is used for additional analysis, and model performance on the original Iris dataset should not be interpreted as a guarantee of real-world accuracy.

Author

Rupam Banerjee

MCA Student | Aspiring AI & Machine Learning Engineer
