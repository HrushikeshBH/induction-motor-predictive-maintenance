import os
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import kurtosis, skew

# -----------------------------
# Project Paths
# -----------------------------
BASE_PATH = r"D:\projects\Motor_Predictive_Maintenance\dataset\CWRU_Dataset"

FOLDERS = {
    "Healthy": "normal",
    "Ball Fault": "ball_fault",
    "Inner Race Fault": "inner_race",
    "Outer Race Fault": "outer_race"
}

WINDOW_SIZE = 1024

dataset = []
# ---------------------------------
# Feature Extraction Function
# ---------------------------------

def extract_features(signal):
    features = {}

    features["Mean"] = np.mean(signal)
    features["Std"] = np.std(signal)
    features["Max"] = np.max(signal)
    features["Min"] = np.min(signal)

    features["RMS"] = np.sqrt(np.mean(signal ** 2))

    features["Peak_to_Peak"] = np.max(signal) - np.min(signal)

    features["Kurtosis"] = kurtosis(signal)

    features["Skewness"] = skew(signal)

    return features
# ---------------------------------
# Read Every Folder
# ---------------------------------

for label, folder in FOLDERS.items():

    folder_path = os.path.join(BASE_PATH, folder)

    print(f"\nReading {folder}...")

    for file in os.listdir(folder_path):

        if not file.endswith(".mat"):
            continue

        file_path = os.path.join(folder_path, file)

        print("Processing:", file)

        data = loadmat(file_path)
        print(data.keys())
        # Find the Drive End vibration signal
    signal = None

    for key in data.keys():
        if "DE_time" in key:
            signal = data[key].flatten()
            break

    if signal is None:
        print(f"DE signal not found in {file}")
        continue
    # Split signal into windows and extract features
    for i in range(0, len(signal) - WINDOW_SIZE + 1, WINDOW_SIZE):

        window = signal[i:i + WINDOW_SIZE]

        features = extract_features(window)

        features["Label"] = label

        dataset.append(features)
    # ---------------------------------
    # Save Dataset to CSV
    # ---------------------------------

    df = pd.DataFrame(dataset)

    output_file = r"D:\Motor_Predictive_Maintenance\dataset\cwru_features.csv"

    df.to_csv(output_file, index=False)

    print("\nDataset Created Successfully!")
    print(f"Total Samples: {len(df)}")
    print(f"Saved to: {output_file}")