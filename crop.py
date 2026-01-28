# crop.py

import streamlit as st
import pandas as pd
import joblib


# Page configuration
st.set_page_config(page_title="Crop View", page_icon="🌾", layout="centered")

# Title
st.title("🌾 Crop View")
st.markdown("#### A Smart Agriculture Assistant Using Machine Learning")

# Sidebar navigation
menu = st.sidebar.selectbox("Choose a Feature", [
    "Home",
    "Crop Recommendation",
    "Yield Prediction",
    "Fertilizer Suggestion",
    "Pesticide Recommendation",
    "Sowing Calendar",
    "About"
])

# Pages
if menu == "Home":
    st.image("https://cdn-icons-png.flaticon.com/512/2917/2917999.png", width=100)
    st.markdown("""
    Welcome to Crop View!  
    This application helps farmers and researchers make informed crop decisions using machine learning and real-world agricultural knowledge.
    """)

elif menu == "Crop Recommendation":
    st.subheader("🌱 Recommend the Best Crop to Grow")
    st.markdown("Enter the soil and weather conditions below:")
    
    n = st.number_input("Nitrogen (N) [0-140]")
    p = st.number_input("Phosphorus (P) [5-145]")
    k = st.number_input("Potassium (K) [5-205]")
    temperature = st.number_input("Temperature (°C) [0-50]")
    humidity = st.number_input("Humidity (%) [0-100]") 
    ph = st.number_input("Soil pH [0-14]")
    rainfall = st.number_input("Rainfall (mm) [0-1000]")
    
    model = joblib.load("models/crop_model.pkl")
    prediction = model.predict([[n, p, k, temperature, humidity, ph, rainfall]])
    lep = joblib.load("models/label_encoder.pkl")
    crop_name = lep.inverse_transform(prediction) 
    c_name=crop_name[0]

    if st.button("Predict Crop"):
        st.success(f"🔍 Predicted Crop: {c_name}")  # Placeholder (we’ll connect model later)



elif menu == "Yield Prediction":
    st.subheader("📈 Predict Crop Yield (kg/ha)")
    st.markdown("Get an estimate of crop yield and total production.")
    # Load model and encoder
    yield_model = joblib.load("models/yield_model.pkl")
    yield_encoder = joblib.load("models/yield_label_encoder.pkl")

    crop = st.selectbox("Select Crop", yield_encoder.classes_)
    temperature = st.number_input("Temperature (°C) [0-50]")
    rainfall = st.number_input("Rainfall (mm) [0-1000]")
    land_area = st.number_input("Land Area (hectares)")

    if st.button("Predict Yield"):
            crop_encoded = yield_encoder.transform([crop])[0]
            predicted_yield = yield_model.predict([[crop_encoded, temperature, rainfall]])[0]
            total_production = predicted_yield * land_area
            st.success(f"🌾 Predicted Yield: *{predicted_yield:.2f} kg/ha*")
            st.info(f"📦 Estimated Total Production: *{total_production:.2f} kg*")



elif menu == "Fertilizer Suggestion":
    st.subheader("🌿 Fertilizer Recommendation")

    # Load fertilizer dataset
    df = pd.read_csv("C:/Users/embar/OneDrive/Desktop/CropView/crop_fertilizer_recommendation.csv")
    df.columns = df.columns.str.strip()  # Clean column names

    # Crop selection using selectbox
    crops = sorted(df["Crop"].unique())
    selected_crop = st.selectbox("Select a Crop", crops)

    recommendation = df[df["Crop"] == selected_crop]["Recommended Fertilizer"].values

    if len(recommendation) > 0:
        st.success(f"✅ Recommended Fertilizer for *{selected_crop}:\n\n🧪 **{recommendation[0]}*")
    else:
        st.warning(" No recommendation found for this crop.")


elif menu == "Pesticide Recommendation":
    st.subheader("🐛 Pesticide Suggestion")
    
    # Load Pesticide dataset
    df = pd.read_csv("C:/Users/embar/OneDrive/Desktop/CropView/crop_pest_pesticide_recommendation.csv")
    df.columns = df.columns.str.strip()  # Clean column names

    # Crop selection using selectbox
    crops = sorted(df["Crop"].unique())
    selected_crop = st.selectbox("Select a Crop", crops)

    c_pest = df[df["Crop"] == selected_crop]["Common Pest"].values
    c_pesticide = df[df["Crop"] == selected_crop]["Recommended Pesticide"].values

    if len(c_pesticide) > 0:
        st.success(f"✅Common Pests for *{selected_crop}:\n\n🐛 **{c_pest[0]}*")
        st.success(f"✅Recommended Pesticide for *{selected_crop}:\n\n🧪 **{c_pesticide[0]}*")
    else:
        st.warning("No recommendation found for this crop.")

        
elif menu == "Sowing Calendar":
    st.subheader("📅 Crop Sowing & Harvest Calendar")
    calendar_df = pd.read_csv("C:/Users/embar/OneDrive/Desktop/CropView/crop_sowing_harvest_months.csv")
    calendar_df.columns = calendar_df.columns.str.strip()  # Clean column names
    # Dropdown to choose a crop
    crops = sorted(calendar_df["Crop"].unique())
    selected_crop = st.selectbox("Select a Crop", crops)

    sowing_month = calendar_df[calendar_df["Crop"] == selected_crop]["Sowing Month"].values
    harvest_month = calendar_df[calendar_df["Crop"] == selected_crop]["Harvest Month"].values

    if len(sowing_month) > 0 and len(harvest_month) > 0:
        st.success(f"🗓 Sowing Time for *{selected_crop}: **{sowing_month[0]}*")
        st.success(f"🌾 Harvest Time for *{selected_crop}: **{harvest_month[0]}*")
    else:
        st.warning("No calendar data found for the selected crop.")


elif menu == "About":
    st.markdown("""
    Crop View is a smart ML-based agriculture assistant developed by Team GARUDA.  
    It helps users choose crops, estimate yield, and manage fertilizers, pests, and rainfall decisions.
    """)