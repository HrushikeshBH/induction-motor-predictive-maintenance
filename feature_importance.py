import joblib
import pandas as pd

# Load the trained model
model = joblib.load("models/random_forest.pkl")

# Feature names
features = ["Voltage", "Current", "Temperature", "Vibration"]

# Importance values
importance = model.feature_importances_

# Create a table
df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

# Sort from highest to lowest
df = df.sort_values(by="Importance", ascending=False)

print(df)