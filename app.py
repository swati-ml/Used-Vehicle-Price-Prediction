
import streamlit as st
import pandas as pd
import json
from pathlib import Path
from catboost import CatBoostRegressor

# Project folder
BASE_DIR = Path(__file__).resolve().parent

# Dashboard settings
st.set_page_config(
    page_title="Used Vehicle Price Prediction",
    page_icon="🚗",
    layout="centered"
)

# Load trained model
@st.cache_resource
def load_model():
    model = CatBoostRegressor()
    model.load_model(
        str(BASE_DIR / "used_vehicle_catboost.cbm")
    )
    return model

# Load categories
@st.cache_data
def load_categories():
    with open(BASE_DIR / "categories.json", "r") as f:
        return json.load(f)

try:
    model = load_model()
    categories = load_categories()
except (FileNotFoundError, OSError, ValueError) as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()

# Dashboard title
st.title("🚗 Used Vehicle Price Prediction")

st.write("Predict the estimated selling price of a used car.")

st.divider()

# User inputs
brand = st.selectbox(
    "Select Car Brand",
    categories["brand"]
)

year = st.number_input(
    "Manufacturing Year",
    min_value=1992,
    max_value=2020,
    value=2018
)

km_driven = st.number_input(
    "Kilometers Driven",
    min_value=0,
    max_value=1000000,
    value=50000
)

fuel = st.selectbox(
    "Fuel Type",
    categories["fuel"]
)

transmission = st.selectbox(
    "Transmission",
    categories["transmission"]
)

owner = st.selectbox(
    "Owner Type",
    categories["owner"]
)

seller_type = st.selectbox(
    "Seller Type",
    categories["seller_type"]
)

# Same reference year used during training
vehicle_age = 2026 - year

# Price prediction
if st.button("Predict Price", type="primary"):

    input_data = pd.DataFrame([{
        "km_driven": km_driven,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "vehicle_age": vehicle_age,
        "brand": brand
    }])

    # Match training features
    input_data = input_data[model.feature_names_]

    prediction = float(model.predict(input_data)[0])

    predicted_price = max(0, prediction)

    st.success(
        f"Estimated Selling Price: ₹{predicted_price:,.0f}"
    )

    st.metric(
        "Estimated Price in Lakhs",
        f"₹{predicted_price / 100000:.2f} Lakh"
    )

    st.caption(
        "This is a historical-data-based estimate, "
        "not a guaranteed market price."
    )
