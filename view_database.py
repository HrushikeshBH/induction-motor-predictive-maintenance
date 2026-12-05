import sqlite3
import pandas as pd

# Connect to the database
conn = sqlite3.connect("motor_database.db")

# Read all records
df = pd.read_sql_query("SELECT * FROM motor_data", conn)

# Display the data
print("\nMotor Database Records")
print("=" * 70)
print(df)

# Display total number of records
print("\nTotal Records:", len(df))

# Close the connection
conn.close()