import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Airport Wildlife Strike Risk Predictor",
    page_icon="✈️",
    layout="wide"
)

# --------------------------------------------------
# Load Model
# --------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("wildlife_risk_model.pkl")

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file `wildlife_risk_model.pkl` not found. Please place it in the same directory as `app.py`.")
    st.stop()

# --------------------------------------------------
# Constants (Matching Exact Model Training Categories)
# --------------------------------------------------
AIRPORT_CODES = [
    "VAAH", "VABB", "VANP", "VECC", "VEGT", "VIDP",
    "VILK", "VOBL", "VOCI", "VOHS", "VOML", "VOMM"
]

AIRPORT_NAMES = {
    "VAAH": "VAAH - Ahmedabad",
    "VABB": "VABB - Mumbai",
    "VANP": "VANP - Nagpur",
    "VECC": "VECC - Kolkata",
    "VEGT": "VEGT - Guwahati",
    "VIDP": "VIDP - Delhi",
    "VILK": "VILK - Lucknow",
    "VOBL": "VOBL - Bengaluru",
    "VOCI": "VOCI - Kochi",
    "VOHS": "VOHS - Hyderabad",
    "VOML": "VOML - Mangaluru",
    "VOMM": "VOMM - Chennai"
}

SEASONS = ["Monsoon", "Post-Monsoon", "Summer", "Winter"]
TIMES_OF_DAY = ["Afternoon", "Evening", "Morning", "Night"]
WEATHER_OPTIONS = ["Clear", "Cloudy", "Fog", "Rain", "Windy"]
HABITATS = ["Agricultural", "Forest nearby", "Mixed", "Urban", "Wetland nearby"]

# --------------------------------------------------
# Header
# --------------------------------------------------
st.title("✈️ Airport Wildlife Strike Risk Predictor")
st.markdown(
    "Predict **Low**, **Medium**, or **High** wildlife strike risk using your trained "
    "`LogisticRegression` pipeline (`wildlife_risk_model.pkl`)."
)

# --------------------------------------------------
# Sidebar / Input Form
# --------------------------------------------------
st.sidebar.header("Flight & Environmental Inputs")

airport_code = st.sidebar.selectbox(
    "Airport Code",
    options=AIRPORT_CODES,
    format_func=lambda x: AIRPORT_NAMES.get(x, x)
)

month = st.sidebar.slider("Month", min_value=1, max_value=12, value=7)
season = st.sidebar.selectbox("Season", options=SEASONS)

hour_local = st.sidebar.slider("Hour (Local Time, 0–23)", min_value=0, max_value=23, value=14)
time_of_day = st.sidebar.selectbox("Time of Day", options=TIMES_OF_DAY)

weather = st.sidebar.selectbox("Weather", options=WEATHER_OPTIONS)
visibility_km = st.sidebar.number_input(
    "Visibility (km)",
    min_value=0.1,
    max_value=20.0,
    value=9.0,
    step=0.1
)

habitat_near_airport = st.sidebar.selectbox("Habitat Near Airport", options=HABITATS)
wildlife_activity_index = st.sidebar.slider(
    "Wildlife Activity Index",
    min_value=0.0,
    max_value=1.0,
    value=0.65,
    step=0.01
)

aircraft_movements = st.sidebar.number_input(
    "Aircraft Movements",
    min_value=50,
    max_value=2000,
    value=600,
    step=10
)

# Build input DataFrame matching the exact 10 feature names expected by the model
input_data = pd.DataFrame([{
    "airport_code": airport_code,
    "month": month,
    "season": season,
    "hour_local": hour_local,
    "time_of_day": time_of_day,
    "weather": weather,
    "visibility_km": visibility_km,
    "habitat_near_airport": habitat_near_airport,
    "wildlife_activity_index": wildlife_activity_index,
    "aircraft_movements": aircraft_movements
}])

# --------------------------------------------------
# Main Panel: Prediction & Probabilities
# --------------------------------------------------
st.subheader("Current Input Summary")
st.dataframe(input_data, use_container_width=True, hide_index=True)

if st.button("Predict Wildlife Risk", type="primary"):
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    classes = model.classes_

    prob_df = pd.DataFrame({
        "Risk Category": classes,
        "Probability (%)": np.round(probabilities * 100, 2)
    }).set_index("Risk Category")

    st.divider()
    col1, col2 = st.columns([1, 1.5])

    with col1:
        st.subheader("Prediction Result")
        if prediction == "High":
            st.error(f"### Predicted Risk: **{prediction}**")
        elif prediction == "Medium":
            st.warning(f"### Predicted Risk: **{prediction}**")
        else:
            st.success(f"### Predicted Risk: **{prediction}**")

        st.dataframe(prob_df, use_container_width=True)

    with col2:
        st.subheader("Risk Probability Breakdown")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        color_map = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}
        bar_colors = [color_map.get(c, "#3498db") for c in classes]

        ax.bar(classes, probabilities * 100, color=bar_colors)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Probability (%)")
        ax.set_title("Model Confidence by Risk Category")
        for i, v in enumerate(probabilities * 100):
            ax.text(i, v + 2, f"{v:.1f}%", ha="center", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)

# --------------------------------------------------
# Model Reference Info (From Notebook Evaluation)
# --------------------------------------------------
with st.expander("View Model Training & Evaluation Summary"):
    st.markdown(
        """
        - **Algorithm:** Logistic Regression (`class_weight='balanced'`, `max_iter=3000`)
        - **Preprocessing:** Median imputation + `StandardScaler` for numerical features; most-frequent imputation + `OneHotEncoder` for categorical features
        - **Training Split:** 2024 data (722 records) | **Test Split:** 2025 data (786 records)
        - **Test Metrics (2025):** Accuracy: **43.5%** | Macro F1: **0.396** | High-Risk Recall: **36.0%**
        """
    )