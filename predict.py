import joblib
import pandas as pd

# Load the saved model
model = joblib.load("models/random_forest.pkl")

# Take input from user
voltage = float(input("Enter Voltage: "))
current = float(input("Enter Current: "))
temperature = float(input("Enter Temperature: "))
vibration = float(input("Enter Vibration: "))

# Create DataFrame
new_data = pd.DataFrame(
    [[voltage, current, temperature, vibration]],
    columns=["Voltage", "Current", "Temperature", "Vibration"]
)

# Predict
prediction = model.predict(new_data)

# Convert number back to text
labels = {
    0: "Healthy",
    1: "Warning",
    2: "Critical"
}

print("\nMotor Status:", labels[prediction[0]])