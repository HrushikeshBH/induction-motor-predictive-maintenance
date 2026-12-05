import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
# -----------------------------
# Load Dataset
# -----------------------------

dataset_path = r"D:\Motor_Predictive_Maintenance\dataset\cwru_features.csv"

df = pd.read_csv(dataset_path)

X = df.drop("Label", axis=1)
label_mapping = {
    "Healthy": 0,
    "Ball Fault": 1,
    "Inner Race Fault": 2,
    "Outer Race Fault": 3
}

y = df["Label"].map(label_mapping)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Dataset Loaded Successfully!")
print("Training Samples:", len(X_train))
print("Testing Samples :", len(X_test))
# -----------------------------
# Train SVM Model
# -----------------------------

svm_model = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale",
    random_state=42
)

svm_model.fit(X_train, y_train)

print("\nSVM Model Trained Successfully!")
# -----------------------------
# Model Prediction
# -----------------------------

y_pred = svm_model.predict(X_test)

# -----------------------------
# Accuracy
# -----------------------------

accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.4f}")

# -----------------------------
# Classification Report
# -----------------------------

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -----------------------------
# Confusion Matrix
# -----------------------------

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# -----------------------------
# Save Trained Model
# -----------------------------

model_path = r"D:\Motor_Predictive_Maintenance\models\svm_cwru.pkl"

joblib.dump(svm_model, model_path)

print("\nSVM model saved successfully!")
print(f"Location: {model_path}")