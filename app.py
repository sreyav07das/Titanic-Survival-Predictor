
import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("model.joblib")

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# Website title
st.title("🚢 Titanic Survival Predictor")

st.write(
    "Enter passenger details below to predict "
    "the possibility of survival."
)

# Passenger inputs
st.subheader("Passenger Information")

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex = st.selectbox(
    "Gender",
    ["Female", "Male"]
)

age = st.slider(
    "Passenger Age",
    1, 80, 25
)

fare = st.number_input(
    "Ticket Fare",
    min_value=0.0,
    max_value=600.0,
    value=32.0
)

# Convert gender into the same format used in training
sex_value = 1 if sex == "Female" else 0

# Prediction button
if st.button("Predict Survival"):

    # Prepare input in the same column order as training
    input_data = pd.DataFrame(
        [[pclass, sex_value, age, fare]],
        columns=["pclass", "sex", "age", "fare"]
    )

    # Make prediction
    prediction = model.predict(input_data)[0]

    # Calculate survival probability
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("The model predicts that the passenger may survive.")
    else:
        st.error("The model predicts that the passenger may not survive.")

    st.write(
        f"Predicted survival probability: {probability * 100:.2f}%"
    )

    st.caption(
        "This is a machine learning prediction, not a guarantee "
        "of an actual outcome."
    )
