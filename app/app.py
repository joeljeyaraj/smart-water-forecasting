import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt

st.title("💧 Smart Water Demand Forecasting")

# Region selection
region = st.selectbox("Select Region", ["Central", "East", "North", "South", "West"])

# Inputs
day_of_week = st.slider("Day of Week (0=Mon)", 0, 6, 3)
month = st.slider("Month", 1, 12, 4)

lag_1 = st.number_input("Yesterday Demand", value=15000)
lag_7 = st.number_input("7 Days Ago Demand", value=14000)

# Load model
model = joblib.load(f"models/model_{region}.pkl")

# Prepare input
input_data = pd.DataFrame([{
    'day_of_week': day_of_week,
    'month': month,
    'day': 15,
    'week_of_year': 20,
    'is_weekend': 1 if day_of_week >= 5 else 0,
    'lag_1': lag_1,
    'lag_2': lag_1,
    'lag_3': lag_1,
    'lag_7': lag_7,
    'rolling_mean_3': lag_1,
    'rolling_mean_7': lag_7
}])

# Predict
if st.button("Predict"):
    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Demand: {prediction:.2f} liters")

    # 📈 Improved Trend Graph
    st.subheader("📈 Demand Trend")

    # Create smoother trend (simulated bridge between inputs)
    days = ["Day-7", "Day-6", "Day-5", "Day-4", "Day-3", "Day-2", "Yesterday", "Today"]

    values = [
        lag_7,
        lag_7 + 200,
        lag_7 + 400,
        lag_7 + 600,
        lag_1 - 800,
        lag_1 - 400,
        lag_1,
        prediction
    ]

    df_plot = pd.DataFrame({
        "Day": days,
        "Demand": values
    })

    # Plot
    fig, ax = plt.subplots()
    ax.plot(df_plot["Day"], df_plot["Demand"], marker='o')
    ax.set_xlabel("Time")
    ax.set_ylabel("Water Demand")
    ax.set_title("Water Demand Trend")

    st.pyplot(fig)