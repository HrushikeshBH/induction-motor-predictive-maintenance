import os
import random
import joblib
import numpy as np
import scipy.io as sio
from scipy.stats import kurtosis, skew


# ============================================================
# CWRU MOTOR FAULT SIMULATOR
# ============================================================

PROJECT_DIR = r"D:\projects\Motor_Predictive_Maintenance"

DATASET_DIR = os.path.join(
    PROJECT_DIR,
    "dataset",
    "CWRU_Dataset"
)

MODEL_DIR = os.path.join(
    PROJECT_DIR,
    "models"
)

WINDOW_SIZE = 1024


# ML label mapping
LABELS = {
    0: "Healthy",
    1: "Ball Fault",
    2: "Inner Race Fault",
    3: "Outer Race Fault"
}


# CWRU folders
FOLDERS = {
    1: ("normal", "Healthy"),
    2: ("ball_fault", "Ball Fault"),
    3: ("inner_race", "Inner Race Fault"),
    4: ("outer_race", "Outer Race Fault")
}


# ============================================================
# FEATURE EXTRACTION
# Same 8 features used by the trained models
# ============================================================

def extract_features(signal):

    signal = np.asarray(signal, dtype=float)

    mean = np.mean(signal)

    std = np.std(signal)

    maximum = np.max(signal)

    minimum = np.min(signal)

    rms = np.sqrt(np.mean(signal ** 2))

    peak_to_peak = np.ptp(signal)

    k = kurtosis(signal, bias=False)

    s = skew(signal, bias=False)

    if np.isnan(k):
        k = 0.0

    if np.isnan(s):
        s = 0.0

    return np.array([
        mean,
        std,
        maximum,
        minimum,
        rms,
        peak_to_peak,
        k,
        s
    ]).reshape(1, -1)


# ============================================================
# FIND CWRU FILES
# ============================================================

def find_mat_files(folder):

    files = []

    for file in os.listdir(folder):

        if file.lower().endswith(".mat"):

            files.append(
                os.path.join(folder, file)
            )

    return files


# ============================================================
# LOAD VIBRATION SIGNAL
# ============================================================

def load_vibration(mat_path):

    data = sio.loadmat(mat_path)

    de_keys = [
        key for key in data.keys()
        if key.endswith("_DE_time")
    ]

    if not de_keys:

        raise ValueError(
            f"No DE_time signal found in:\n{mat_path}"
        )

    vibration_signal = np.ravel(
        data[de_keys[0]]
    ).astype(float)

    if len(vibration_signal) < WINDOW_SIZE:

        raise ValueError(
            f"Signal contains only "
            f"{len(vibration_signal)} samples."
        )

    return vibration_signal


# ============================================================
# SELECT 1024 SAMPLE WINDOW
# ============================================================

def get_window(signal):

    start = random.randint(
        0,
        len(signal) - WINDOW_SIZE
    )

    window = signal[
        start:start + WINDOW_SIZE
    ]

    return window, start


# ============================================================
# MAJORITY VOTING
# ============================================================

def majority_vote(predictions):

    counts = {}

    for prediction in predictions:

        counts[prediction] = (
            counts.get(prediction, 0) + 1
        )

    highest = max(counts.values())

    winners = [
        prediction
        for prediction, count in counts.items()
        if count == highest
    ]

    if len(winners) == 1:

        if highest == 3:
            agreement = "3/3"

        elif highest == 2:
            agreement = "2/3"

        else:
            agreement = "1/3"

        return winners[0], agreement

    return None, "No Consensus"


# ============================================================
# LOAD AI MODELS
# ============================================================

def load_models():

    print("\nLoading AI Models...")

    rf_path = os.path.join(
        MODEL_DIR,
        "random_forest_cwru.pkl"
    )

    xgb_path = os.path.join(
        MODEL_DIR,
        "xgboost_cwru.pkl"
    )

    svm_path = os.path.join(
        MODEL_DIR,
        "svm_cwru.pkl"
    )

    rf_model = joblib.load(rf_path)

    xgb_model = joblib.load(xgb_path)

    svm_model = joblib.load(svm_path)

    print("✓ Random Forest Loaded")

    print("✓ XGBoost Loaded")

    print("✓ SVM Loaded")

    return {
        "Random Forest": rf_model,
        "XGBoost": xgb_model,
        "SVM": svm_model
    }


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 60)

    print(
        "           CWRU MOTOR FAULT SIMULATOR"
    )

    print("=" * 60)

    # Check dataset

    if not os.path.isdir(DATASET_DIR):

        print(
            "\nERROR: CWRU dataset folder not found:"
        )

        print(DATASET_DIR)

        return

    # Load models

    try:

        models = load_models()

    except Exception as error:

        print(
            "\nERROR loading AI models:"
        )

        print(error)

        return


    # Menu

    print("\nSelect Fault Condition:")

    print("1. Healthy")

    print("2. Ball Fault")

    print("3. Inner Race Fault")

    print("4. Outer Race Fault")

    print("0. Exit")


    while True:

        choice = input(
            "\nEnter choice: "
        ).strip()


        # Exit

        if choice == "0":

            print(
                "\nExiting simulator..."
            )

            break


        # Invalid choice

        if choice not in FOLDERS:

            print(
                "Invalid choice."
            )

            print(
                "Enter 0, 1, 2, 3 or 4."
            )

            continue


        # Get selected folder

        folder_name, expected_label = (
            FOLDERS[int(choice)]
        )


        folder = os.path.join(
            DATASET_DIR,
            folder_name
        )


        try:

            # Find .mat files

            files = find_mat_files(
                folder
            )


            if not files:

                print(
                    f"No .mat files found in:"
                )

                print(folder)

                continue


            # Select random CWRU file

            mat_path = random.choice(
                files
            )


            # Load vibration signal

            signal = load_vibration(
                mat_path
            )


            # Select 1024 samples

            window, start = get_window(
                signal
            )


            # Extract features

            features = extract_features(
                window
            )


            print("\n")
            print("-" * 60)

            print(
                f"Simulated Condition : "
                f"{expected_label}"
            )

            print(
                f"Source File         : "
                f"{os.path.basename(mat_path)}"
            )

            print(
                f"Window Start        : "
                f"{start}"
            )

            print(
                f"Window Size         : "
                f"{WINDOW_SIZE} samples"
            )

            print("-" * 60)


            # ==================================================
            # MODEL PREDICTIONS
            # ==================================================

            predictions = []


            for model_name, model in models.items():

                prediction = int(
                    model.predict(features)[0]
                )

                predictions.append(
                    prediction
                )


                print(
                    f"{model_name:<20}: "
                    f"{LABELS.get(prediction, prediction)}"
                )


            # ==================================================
            # MAJORITY VOTING
            # ==================================================

            final_prediction, agreement = (
                majority_vote(predictions)
            )


            print("-" * 60)


            if final_prediction is None:

                print(
                    "FINAL DECISION     : "
                    "No Consensus"
                )

            else:

                print(
                    "FINAL DECISION     : "
                    f"{LABELS[final_prediction]}"
                )


            print(
                f"MODEL AGREEMENT    : "
                f"{agreement}"
            )


            print(
                f"EXPECTED CONDITION : "
                f"{expected_label}"
            )


            print("-" * 60)


            # ==================================================
            # CHECK RESULT
            # ==================================================

            if final_prediction is not None:

                predicted_label = (
                    LABELS[final_prediction]
                )


                if predicted_label == expected_label:

                    print(
                        "RESULT             : "
                        "✓ Correct classification"
                    )

                else:

                    print(
                        "RESULT             : "
                        "⚠ Classification differs"
                    )


            print("-" * 60)


        except Exception as error:

            print(
                "\nERROR during simulation:"
            )

            print(error)


# ============================================================
# START PROGRAM
# ============================================================

if __name__ == "__main__":

    main()