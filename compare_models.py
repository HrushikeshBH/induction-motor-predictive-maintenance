import time
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
# -----------------------------
# Load Dataset
# -----------------------------

dataset_path = r"D:\Motor_Predictive_Maintenance\dataset\cwru_features.csv"

df = pd.read_csv(dataset_path)

X = df.drop("Label", axis=1)
y = df["Label"]

label_mapping = {
    "Healthy": 0,
    "Ball Fault": 1,
    "Inner Race Fault": 2,
    "Outer Race Fault": 3
}

y_numeric = y.map(label_mapping)

X_train, X_test, y_train_num, y_test_num = train_test_split(
    X,
    y_numeric,
    test_size=0.2,
    random_state=42,
    stratify=y_numeric
)

print("Dataset Loaded Successfully!")
print("Training Samples:", len(X_train))
print("Testing Samples :", len(X_test))
# -----------------------------
# Model Definitions
# -----------------------------

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        objective="multi:softmax",
        num_class=4
    ),

    "SVM": SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        random_state=42
    )
}

results = []
# -----------------------------
# Train and Evaluate Models
# -----------------------------

for name, model in models.items():

    print(f"\nTraining {name}...")

    start_train = time.time()

    model.fit(X_train, y_train_num)

    train_time = time.time() - start_train

    start_predict = time.time()

    y_pred = model.predict(X_test)

    predict_time = time.time() - start_predict

    accuracy = accuracy_score(y_test_num, y_pred)

    precision = precision_score(
        y_test_num,
        y_pred,
        average="weighted"
    )

    recall = recall_score(
        y_test_num,
        y_pred,
        average="weighted"
    )

    f1 = f1_score(
        y_test_num,
        y_pred,
        average="weighted"
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Training Time (s)": train_time,
        "Prediction Time (s)": predict_time
    })
# -----------------------------
# Comparison Table
# -----------------------------

results_df = pd.DataFrame(results)

print("\n==============================")
print("MODEL COMPARISON")
print("==============================")
print(results_df)

import os

results_path = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "results",
    "comparison_results.csv"
)

os.makedirs(os.path.dirname(results_path), exist_ok=True)

results_df.to_csv(results_path, index=False)

print("\nComparison results saved successfully!")
print(results_path)