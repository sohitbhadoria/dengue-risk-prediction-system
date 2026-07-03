import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# --- Dashboard Setup ---
st.set_page_config(page_title="Dengue Intensity Analyzer", layout="wide")
st.title("🌡️ Dengue Outbreak Intensity Predictor")

st.markdown("""
### Instructions:
1. **Upload** a CSV file containing historical records of your region.
2. The AI will **train** on this data to understand local outbreak patterns.
3. **Adjust** the sliders to see the predicted intensity (0-100%) for a specific scenario.
""")

# --- Sidebar: Data Requirements ---
with st.sidebar:
    st.header("Upload Historical Data")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    st.info("""
    **Required Columns:**
    - Region
    - Month
    - Temperature
    - Rainfall in mm
    - Humidity
    - Population_Density
    - Risk_Level (High/Medium/Low)
    """)

# --- Processing Engine ---
if uploaded_file is not None:
    # 1. Load Data
    df = pd.read_csv(uploaded_file)
    
    # 2. Basic Validation
    required_cols = ['Region', 'Month', 'Temperature', 'Rainfall in mm', 'Humidity', 'Population_Density', 'Risk_Level']
    if not all(col in df.columns for col in required_cols):
        st.error(f"Missing columns! Please ensure your file has: {', '.join(required_cols)}")
    else:
        # 3. Data Preprocessing
        le_region = LabelEncoder()
        le_month = LabelEncoder()
        le_risk = LabelEncoder()
        
        # We create a copy to avoid modifying the original display data
        train_df = df.copy()
        train_df['Region'] = le_region.fit_transform(df['Region'])
        train_df['Month'] = le_month.fit_transform(df['Month'])
        train_df['Risk_Level'] = le_risk.fit_transform(df['Risk_Level'])
        
        # Define Features (X) and Target (y)
        X = train_df[['Region', 'Month', 'Temperature', 'Rainfall in mm', 'Humidity', 'Population_Density']]
        y = train_df['Risk_Level']
        
        # 4. Train Model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)
        
        st.success("✨ Model trained successfully on your local data!")

        # --- Interactive Prediction ---
        st.divider()
        st.header("📊 Predict Current/Future Risk")
        
        c1, c2, c3 = st.columns(3)
        
        with c1:
            sel_region = st.selectbox("Select Region", df['Region'].unique())
            sel_month = st.selectbox("Select Month", df['Month'].unique())
        with c2:
            sel_temp = st.number_input("Temperature (°C)", value=float(df['Temperature'].mean()))
            sel_rain = st.number_input("Rainfall (mm)", value=float(df['Rainfall in mm'].mean()))
        with c3:
            sel_hum = st.slider("Humidity (%)", 0, 100, int(df['Humidity'].mean()))
            sel_pop = st.number_input("Population Density", value=int(df['Population_Density'].mean()))

        # 5. Calculate Intensity
        # Transform inputs to match model format
        input_query = pd.DataFrame([[
            le_region.transform([sel_region])[0],
            le_month.transform([sel_month])[0],
            sel_temp, sel_rain, sel_hum, sel_pop
        ]], columns=X.columns)
        
        # Get probability of 'High' risk (intensity)
        # We find which index in the LabelEncoder represents 'High'
        try:
            high_idx = list(le_risk.classes_).index('High')
            probs = model.predict_proba(input_query)[0]
            intensity_score = probs[high_idx] * 100
        except ValueError:
            # If 'High' isn't in the data, we use the highest probability class
            intensity_score = np.max(model.predict_proba(input_query)[0]) * 100

        # --- Results Display ---
        st.subheader("Results")
        
        # Progress bar for visual representation
        st.progress(intensity_score / 100)
        
        col_res1, col_res2 = st.columns(2)
        with col_res1:
            st.metric(label="Outbreak Intensity", value=f"{intensity_score:.1f}%")
        
        with col_res2:
            if intensity_score > 75:
                st.error("CRITICAL: High probability of rapid spread.")
            elif intensity_score > 40:
                st.warning("ELEVATED: Conditions are favorable for an outbreak.")
            else:
                st.success("STABLE: Low outbreak risk detected.")

        # Show Feature Importance (What is driving the risk?)
        with st.expander("See which factors are driving this risk"):
            importance = pd.DataFrame({
                'Factor': X.columns,
                'Importance': model.feature_importances_
            }).sort_values(by='Importance', ascending=False)
            st.bar_chart(importance.set_index('Factor'))

else:
    st.warning("Please upload your CSV file in the sidebar to begin analysis.")