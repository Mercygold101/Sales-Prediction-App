import streamlit as st
import joblib
import pandas as pd

# Load model
rf = joblib.load('rf_model.pk1')

st.title("Random Forest Sales Predictor")

# Input fields
gender = st.selectbox("Gender", [0, 1])
branch = st.selectbox("Branch", [0, 1, 2])
city = st.selectbox("City", [0, 1, 2])
customer_type = st.selectbox("Customer Type", [0, 1])
product_line = st.selectbox("Product Line", [0, 1, 2, 3, 4])
unit_price = st.number_input("Unit Price")
quantity = st.number_input("Quantity", min_value=1)
tax = st.number_input("Tax5%")

if st.button("Predict Total Sale"):
    df = pd.DataFrame([[gender, branch, city, customer_type, product_line, unit_price, quantity, tax]],
                      columns=["Gender", "Branch", "City", "Customer Type", "Product Line", "Unit Price", "Quantity", "Tax5%"])
    prediction = rf.predict(df)
    st.success(f"Predicted Total Sale: {prediction[0]:.2f}")
