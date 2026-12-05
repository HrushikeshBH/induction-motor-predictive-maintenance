import serial
import sqlite3
import joblib
import pandas as pd
import time

# -----------------------------
# Load AI Model
# -----------------------------
model = joblib.load("models/random_forest.pkl")

# -----------------------------
# Connect to ESP32
# -----------------------------
esp32 = serial.Serial("COM6", 115200, timeout=1)

# Give ESP32 time to initialize
time.sleep(2)

# -----------------------------
# Connect to Database
# -----------------------------
conn = sqlite3.connect("motor_database.db")
cursor = conn.cursor()

status_name = {
    0: "Healthy",
    1: "Warning",
    2: "Critical"
}

print("=" * 50)
print(" AI MOTOR LIVE MONITOR (ESP32)")
print("=" * 50)

try:

    while True:

        if esp32.in_waiting > 0:

            data = esp32.readline().decode().strip()

            if data:

                try:
                    voltage, current, temperature, vibration = map(float, data.split(","))

                    sample = pd.DataFrame(
                        [[voltage, current, temperature, vibration]],
                        columns=[
                            "Voltage",
                            "Current",
                            "Temperature",
                            "Vibration"
                        ]
                    )

                    prediction = model.predict(sample)

                    status = status_name[prediction[0]]

                    cursor.execute("""
                    INSERT INTO motor_data
                    (voltage,current,temperature,vibration,status)
                    VALUES(?,?,?,?,?)
                    """,
                    (
                        voltage,
                        current,
                        temperature,
                        vibration,
                        status
                    ))

                    conn.commit()

                    print("\n-----------------------------")
                    print(f"Voltage     : {voltage} V")
                    print(f"Current     : {current} A")
                    print(f"Temperature : {temperature} °C")
                    print(f"Vibration   : {vibration} g")
                    print(f"Status      : {status}")

                    if status == "Critical":
                        print(">>> MOTOR SHUTDOWN SIGNAL <<<")

                except Exception as e:
                    print("Invalid Data :", data)

except KeyboardInterrupt:
    print("\nMonitoring Stopped")

finally:
    esp32.close()
    conn.close()

    print("ESP32 disconnected")
    print("Database closed")