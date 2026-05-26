import streamlit as st
import numpy as np
import joblib


# =========================
# LOAD MODEL
# =========================

model = joblib.load("air_quality_model.pkl")

scaler = joblib.load("scaler.pkl")


# =========================
# PAGE TITLE
# =========================

st.title("🌍 Air Quality Prediction System")

st.write("Enter pollution details to predict AQI")


# =========================
# USER INPUTS
# =========================

co = st.number_input("CO(GT)")

no2 = st.number_input("NO2(GT)")

temperature = st.number_input("Temperature (T)")

rh = st.number_input("Relative Humidity (RH)")

ah = st.number_input("Absolute Humidity (AH)")


# =========================
# PREDICTION BUTTON
# =========================

if st.button("Predict AQI"):

    input_data = np.array([
        [co, no2, temperature, rh, ah]
    ])

    # Scale data
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)

    st.success(f"Predicted AQI: {prediction[0]:.2f}")


    # AQI Category
    if prediction[0] <= 800:
        st.info("Air Quality: Good")

    elif prediction[0] <= 1200:
        st.warning("Air Quality: Moderate")

    else:
        st.error("Air Quality: Poor")