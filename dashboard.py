import streamlit as st
import sqlite3
import pandas as pd
from streamlit_autorefresh import st_autorefresh

st.set_page_config(
    page_title="AI Motor Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)
st_autorefresh(
    interval=2000,   # Refresh every 2 seconds
    key="dashboard_refresh"
)
st.title("⚙️ AI-Based Predictive Maintenance and Intelligent Protection System")

st.markdown("---")
conn = sqlite3.connect("../motor_database.db")

df = pd.read_sql_query(
    "SELECT * FROM motor_data ORDER BY id DESC LIMIT 20",
    conn
)

if len(df) > 0:

    latest = df.iloc[0]

    voltage = latest["voltage"]
    current = latest["current"]
    temperature = latest["temperature"]
    vibration = latest["vibration"]
    status = latest["status"]

else:

    voltage = "--"
    current = "--"
    temperature = "--"
    vibration = "--"
    status = "Waiting for live data..."

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Voltage", f"{voltage} V")

with col2:
    st.metric("Current", f"{current} A")

with col3:
    st.metric("Temperature", f"{temperature} °C")

with col4:
    st.metric("Vibration", f"{vibration} g")

st.markdown("---")

st.subheader("AI Decision")

st.success(status)

st.markdown("---")

st.subheader("Recent Motor Records")

st.dataframe(df)
st.markdown("---")
st.subheader("📈 Live Sensor Graphs")

if not df.empty:

    graph_df = df.sort_values("timestamp")

    st.write("### Voltage")
    st.line_chart(graph_df.set_index("timestamp")["voltage"])

    st.write("### Current")
    st.line_chart(graph_df.set_index("timestamp")["current"])

    st.write("### Temperature")
    st.line_chart(graph_df.set_index("timestamp")["temperature"])

    st.write("### Vibration")
    st.line_chart(graph_df.set_index("timestamp")["vibration"])
    #after running add this in terminal streamlit run dashboard.py