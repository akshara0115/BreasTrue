import streamlit as st
import joblib
import numpy as np

# 1. Load the saved assets
model = joblib.load('cancer_model.pkl')
scaler = joblib.load('scaler.pkl')

# 2. Page Configuration
st.set_page_config(page_title="Breast Cancer Diagnostic Tool", page_icon="🎗️")
st.title("🎗️ Breast Cancer Diagnostic Tool")
st.markdown("""
This app predicts whether a tumor is **Benign** or **Malignant** based on cell nucleus measurements.
*Note: This is a diagnostic aid, not a replacement for professional medical advice.*
""")

# 3. Sidebar Inputs (Top 5 Features)
st.sidebar.header("Tumor Measurements")

def user_input_features():
    # Ranges based on your actual dataset analysis
    cp_mean = st.sidebar.slider('Concave Points (Mean)', 0.0, 0.21, 0.05)
    r_worst = st.sidebar.slider('Radius (Worst)', 7.9, 36.1, 16.3)
    p_worst = st.sidebar.slider('Perimeter (Worst)', 50.4, 251.2, 107.2)
    a_worst = st.sidebar.slider('Area (Worst)', 185.0, 4254.0, 880.0)
    cp_worst = st.sidebar.slider('Concave Points (Worst)', 0.0, 0.3, 0.11)
    
    data = np.array([[cp_mean, r_worst, p_worst, a_worst, cp_worst]])
    return data

input_data = user_input_features()

# 4. Prediction Logic
if st.button('Run Diagnosis'):
    # Preprocess the input
    scaled_input = scaler.transform(input_data)
    
    # Predict
    prediction = model.predict(scaled_input)
    probability = model.predict_proba(scaled_input)[0][1]
    
    # Display Results
    st.subheader("Results")
    if prediction[0] == 1:
        st.error(f"Prediction: **MALIGNANT**")
        st.write(f"Confidence Score: {probability:.2%}")
        st.warning("Immediate follow-up biopsy recommended (Cost-Sensitive recall logic applied).")
    else:
        st.success(f"Prediction: **BENIGN**")
        st.write(f"Confidence Score: {1 - probability:.2%}")
        st.info("The cell features suggest a low risk of malignancy.")

st.sidebar.info("Model Priority: **Recall (Minimize Missed Cases)**")