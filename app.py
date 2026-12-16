import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model_churn_musicstream.joblib")
fitur = joblib.load("fitur_churn_musicstream.joblib")

st.title("Prediksi Churn Pelanggan MusicStream")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (bulan)", 0, 72, 12)
    contract = st.selectbox("Contract", ["Monthly", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

with col2:
    payment = st.selectbox("Payment Method", ["E-Wallet", "Credit Card", "Bank Transfer", "Virtual Account"])
    music_plan = st.selectbox("Music Plan", ["Free", "Premium"])
    stream_quality = st.selectbox("Stream Quality", ["Standard", "High", "Ultra"])
    multi_device = st.selectbox("Multi Device", ["No", "Yes", "No device"])
    family_plan = st.selectbox("Family Plan", ["No", "Yes"])
    monthly = st.slider("Monthly Charges", 5.0, 25.0, 15.0)

if st.button("Prediksi"):
    data = {
        "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "MusicPlan": music_plan,
        "MultiDevice": multi_device, "StreamQuality": stream_quality,
        "OfflineMode": "No", "FamilyPlan": family_plan,
        "DeviceProtection": "No", "TechSupport": "No",
        "StreamingRadio": "No", "PodcastAccess": "No",
        "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly,
        "TotalCharges": monthly * tenure,
        "tenure_group": "baru" if tenure <= 12 else "1-2thn" if tenure <= 24 else "2-4thn" if tenure <= 48 else "lama",
        "charges_per_tenure": monthly if tenure == 0 else (monthly * tenure) / tenure,
    }
    df_in = pd.DataFrame([data])
    pred = int(model.predict(df_in)[0])
    proba = float(model.predict_proba(df_in)[0][1])
    if pred == 1:
        st.error(f"Pelanggan diprediksi CHURN ({proba:.2%})")
    else:
        st.success(f"Pelanggan diprediksi TIDAK CHURN (probabilitas churn {proba:.2%})")
