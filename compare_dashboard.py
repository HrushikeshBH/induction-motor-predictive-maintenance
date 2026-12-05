import streamlit as st
import pandas as pd
import os

st.set_page_config(page_title="Model Comparison", layout="wide")

st.title("📊 AI Model Performance Comparison")
st.write("Comparison of Machine Learning Models used for Induction Motor Fault Detection")
results_path = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "results",
    "comparison_results.csv"
)

df = pd.read_csv(results_path)
st.subheader("Performance Comparison")

st.dataframe(df, width="stretch")
st.subheader("Performance Comparison")

st.dataframe(df, width="stretch")

# -----------------------------
# Accuracy Comparison
# -----------------------------
st.subheader("📊 Accuracy Comparison")

st.bar_chart(
    df.set_index("Model")["Accuracy"]
)

# -----------------------------
# Training Time Comparison
# -----------------------------
st.subheader("⏱️ Training Time Comparison")

st.bar_chart(
    df.set_index("Model")["Training Time (s)"]
)

# -----------------------------
# Prediction Time Comparison
# -----------------------------
st.subheader("⚡ Prediction Time Comparison")

st.bar_chart(
    df.set_index("Model")["Prediction Time (s)"]
)

# -----------------------------
# Best Model
# -----------------------------
st.subheader("🏆 Best Model")

st.success("""
Model : SVM

Accuracy : 100%

Reason :
Achieved perfect accuracy with the lowest prediction time,
making it the most efficient model on this dataset.
""")
#add this after running in terminal streamlit run compare_dashboard.py