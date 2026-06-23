import streamlit as st
import pandas as pd
import os


# Page Configuration

st.set_page_config(
    page_title="SmartWatt Dashboard",
    layout="wide"
)

st.title("⚡️ SmartWatt Energy Forecasting System")
st.markdown("Interactive dashboard for electricity consumption forecasting and recommendations")


# Load Predictions File

OUTPUT_PATH = "outputs/predictions_with_recommendations.csv"

if os.path.exists(OUTPUT_PATH):

    df = pd.read_csv(OUTPUT_PATH)

    # Convert timestamp to datetime if exists

    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        df.set_index("Timestamp", inplace=True)

    st.success(" Forecast and recommendation file loaded successfully")

# Show Forecast Chart

st.subheader("📈 Actual vs Predicted Consumption")

if "y_true" in df.columns and "y_pred" in df.columns:
    chart_df = df[["y_true", "y_pred"]]
    st.line_chart(chart_df)
else:
    st.warning(" Forecast columns not found in file.")


# Show Classification Statistics

if "alert" in df.columns:
    st.subheader("🚨 Alert Distribution")

    alert_counts = df["alert"].value_counts()

    for label, count in alert_counts.items():
        st.metric(label, count)


    # Show Sample Data

    st.subheader("📄 Sample Output")
    st.dataframe(df.head())

else:
    st.error(" Prediction file not found. Please run the forecasting module first.")