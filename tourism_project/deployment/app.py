import os
import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model_path = "tourism_project/deployment/best_model.pkl"
model = joblib.load(model_path)

# Page title
st.title("Wellness Tourism Package Prediction")

st.write("""
This application predicts whether a customer is likely
to purchase a Wellness Tourism Package based on their details.
""")

# Customer inputs

Age = st.number_input("Age", 18, 100, 30)

TypeofContact = st.selectbox("Type of Contact", ["Company Invited", "Self Inquiry"])

CityTier = st.selectbox("City Tier", [1, 2, 3])

Occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])

Gender = st.selectbox("Gender", ["Male", "Female"])

NumberOfPersonVisiting = st.number_input("Number of Persons Visiting", 1, 20, 2)

PreferredPropertyStar = st.selectbox("Preferred Property Star", [3, 4, 5])

MaritalStatus = st.selectbox("Marital Status",["Married", "Single", "Divorced"])

NumberOfTrips = st.number_input("Number of Trips", 0, 20, 3)

Passport = st.selectbox("Passport", [0, 1],format_func=lambda x: "No" if x == 0 else "Yes")

OwnCar = st.selectbox("Own Car", [0, 1],format_func=lambda x: "No" if x == 0 else "Yes")

NumberOfChildrenVisiting = st.number_input("Number of Children Visiting", 0, 10, 0)

Designation = st.selectbox("Designation",["Executive", "Manager", "Senior Manager", "AVP", "VP"])

MonthlyIncome = st.number_input("Monthly Income", min_value=0, value=25000)

PitchSatisfactionScore = st.slider("Pitch Satisfaction Score", 1, 5, 3)

ProductPitched = st.selectbox("Product Pitched", ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])

NumberOfFollowups = st.number_input("Number of Followups", 0, 10, 3)

DurationOfPitch = st.number_input("Duration of Pitch", 0, 60, 10)

# Prediction

if st.button("Predict"):

    input_data = pd.DataFrame([{
        "Age": Age,
        "TypeofContact": TypeofContact,
        "CityTier": CityTier,
        "Occupation": Occupation,
        "Gender": Gender,
        "NumberOfPersonVisiting": NumberOfPersonVisiting,
        "PreferredPropertyStar": PreferredPropertyStar,
        "MaritalStatus": MaritalStatus,
        "NumberOfTrips": NumberOfTrips,
        "Passport": Passport,
        "OwnCar": OwnCar,
        "NumberOfChildrenVisiting": NumberOfChildrenVisiting,
        "Designation": Designation,
        "MonthlyIncome": MonthlyIncome,
        "PitchSatisfactionScore": PitchSatisfactionScore,
        "ProductPitched": ProductPitched,
        "NumberOfFollowups": NumberOfFollowups,
        "DurationOfPitch": DurationOfPitch
    }])

    st.subheader("Customer Information")
    st.dataframe(input_data)

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result:")

    if prediction == 1:
        st.success(
            "The customer is likely to purchase the "
            "Wellness Tourism Package."
        )
    else:
        st.warning(
            "The customer is unlikely to purchase the "
            "Wellness Tourism Package."
        )
