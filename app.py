import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("model.pkl", "rb"))

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Churn Prediction App", layout="centered")

# =========================
# TITLE
# =========================
st.title("📊 Customer Churn Prediction System")
st.markdown("Predict whether a customer is likely to churn based on key features.")

st.divider()

# =========================
# INPUT SECTION
# =========================
st.subheader("🔍 Customer Information")

col1, col2 = st.columns(2)

with col1:
    tenure = st.number_input("Tenure (months)", min_value=0, value=12)
    monthly_charges = st.number_input("Monthly Charges (€)", min_value=0.0, value=50.0)

with col2:
    total_charges = st.number_input("Total Charges (€)", min_value=0.0, value=600.0)

st.divider()

# =========================
# PREDICTION
# =========================
if st.button("🚀 Predict Churn"):

    data = np.array([[tenure, monthly_charges, total_charges]])

    prediction = model.predict(data)

    st.subheader("📈 Prediction Result")

    if prediction[0] == 1:
        st.error("⚠️ High Risk: Customer is likely to churn")

        st.markdown("""
        ### 💡 Recommended Actions:
        - Offer personalized discounts  
        - Improve customer engagement  
        - Provide loyalty benefits  
        """)

    else:
        st.success("✅ Low Risk: Customer is likely to stay")

        st.markdown("""
        ### 💡 Recommended Actions:
        - Maintain service quality  
        - Upsell premium services  
        - Strengthen customer relationship  
        """)