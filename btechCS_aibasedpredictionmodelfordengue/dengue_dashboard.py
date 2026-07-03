import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# --- App Configuration ---
st.set_page_config(page_title="Dengue Outbreak Predictor", layout="wide")

st.title("🦟 Dengue Pre-Outbreak Prediction Dashboard")
st.markdown("""
Upload your environmental and demographic data to train the model and predict the 
**outbreak intensity percentage** for your region.
""")

# --- Sidebar: File Upload ---
st.sidebar.header("1. Data Input")
uploaded_file = st.sidebar.file_uploader("Upload CSV File", type=["csv"])

def preprocess_data(df):
    """Encodes categorical data and prepares features."""
    le_region = LabelEncoder()
    le_month = LabelEncoder()
    le_risk = LabelEncoder()
    
    df['Region_Encoded'] = le_region.fit_transform(df['Region'])
    df['Month_Encoded'] = le_month.fit_transform(df['Month'])
    
    # Target variable 'Risk_Level' (e.g., Low, Medium, High)
    df['Target'] = le_risk.fit_transform(df['Risk_Level'])
    
    return df, le_region, le_month, le_risk

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.write("### Preview of Uploaded Data", data.head())
    
    # Process Data
    processed_data, le_reg, le_mon, le_risk = preprocess_data(data)
    
    # Features & Target
    # We use Temp, Rainfall, Humidity, Pop_Density, and Encoded Month/Region
    X = processed_data[['Month_Encoded', 'Temperature', 'Rainfall', 'Humidity', 'Population_Density']]
    y = processed_data['Target']
    
    # --- Model Training ---
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    st.success("✅ ML Model trained successfully on your dataset!")

    # --- Prediction Section ---
    st.divider()
    st.header("2. Predict Outbreak Intensity")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        u_month = st.selectbox("Select Month", data['Month'].unique())
        u_temp = st.number_input("Temperature (°C)", value=28.0)
    with col2:
        u_rain = st.number_input("Rainfall (mm)", value=150.0)
        u_hum = st.slider("Humidity (%)", 0, 100, 70)
    with col3:
        u_pop = st.number_input("Population Density (per sq km)", value=500)
        
    # Format input for prediction
    month_val = le_mon.transform([u_month])[0]
    input_data = np.array([[month_val, u_temp, u_rain, u_hum, u_pop]])
    
    if st.button("Calculate Risk Intensity"):
        # Get probability of the 'High' risk class (assuming 'High' is the last index in label encoder)
        probs = model.predict_proba(input_data)[0]
        high_risk_idx = np.where(le_risk.classes_ == 'High')[0]
        
        if len(high_risk_idx) > 0:
            intensity = probs[high_risk_idx[0]] * 100
        else:
            # Fallback if 'High' isn't in training: use highest probability class
            intensity = np.max(probs) * 100
            
        # Display Result
        st.metric(label="Predicted Outbreak Intensity", value=f"{intensity:.2f}%")
        
        if intensity > 70:
            st.error("🚨 WARNING: High spreading capability detected for this region.")
        elif intensity > 40:
            st.warning("⚠️ MODERATE: Significant risk of localized spread.")
        else:
            st.success("✅ LOW: Minimal outbreak potential currently.")

else:
    st.info("Please upload a CSV file with columns: Region, Month, Temperature, Rainfall, Humidity, Population_Density, Risk_Level.")
    
    # Example template generator
    if st.checkbox("Show CSV template example"):
        example_df = pd.DataFrame({
            'Region': ['North', 'South'],
            'Month': ['January', 'February'],
            'Temperature': [25.5, 30.2],
            'Rainfall': [100, 250],
            'Humidity': [60, 85],
            'Population_Density': [400, 1200],
            'Risk_Level': ['Low', 'High']
        })
        st.table(example_df)