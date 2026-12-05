import joblib
import pandas as pd
import matplotlib.pyplot as plt

# Load model
model = joblib.load("models/random_forest.pkl")

# Feature names
features = ["Voltage", "Current", "Temperature", "Vibration"]

# Importance values
importance = model.feature_importances_

# DataFrame
df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

# Sort
df = df.sort_values(by="Importance", ascending=False)

# Plot
plt.figure(figsize=(7,5))
plt.bar(df["Feature"], df["Importance"])

plt.title("Feature Importance")
plt.xlabel("Sensors")
plt.ylabel("Importance")

plt.tight_layout()

# Save graph
plt.savefig("graphs/feature_importance.png")

plt.show()

print("Graph saved successfully!")