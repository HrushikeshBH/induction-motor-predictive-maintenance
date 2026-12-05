import pandas as pd
import random

data = []

# Healthy
for i in range(2000):
    data.append([
        round(random.uniform(225,235),2),
        round(random.uniform(1.0,1.6),2),
        round(random.uniform(25,40),2),
        round(random.uniform(0.05,0.30),2),
        "Healthy"
    ])

# Warning
for i in range(1500):
    data.append([
        round(random.uniform(220,225),2),
        round(random.uniform(1.6,2.2),2),
        round(random.uniform(40,60),2),
        round(random.uniform(0.30,0.70),2),
        "Warning"
    ])

# Critical
for i in range(1500):
    data.append([
        round(random.uniform(210,220),2),
        round(random.uniform(2.2,3.2),2),
        round(random.uniform(60,90),2),
        round(random.uniform(0.70,1.50),2),
        "Critical"
    ])

df = pd.DataFrame(
    data,
    columns=[
        "Voltage",
        "Current",
        "Temperature",
        "Vibration",
        "Status"
    ]
)

df = df.sample(frac=1).reset_index(drop=True)

df.to_csv("dataset/motor_data_large.csv", index=False)

print("Dataset Created Successfully!")
print(df.head())