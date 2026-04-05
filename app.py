import streamlit as st
import numpy as np
import pandas as pd
import joblib


st.set_page_config(page_title="Mental Health Predictor", layout="wide")

model = joblib.load('mental_health_model.pkl')

st.title("Mental Health Treatment Predictor")
st.markdown("### Predict likelihood of seeking mental health treatment")
st.write(
    "Predictions are based on a Random Forest model trained on selected key features. "
    "The model estimates the likelihood of a female individual needing mental health treatment."
)
st.markdown("---")

st.sidebar.header("User Input")

st.sidebar.markdown("---")
gender = st.sidebar.selectbox("Gender", ["Female", "Male"])

st.sidebar.markdown("---")
st.sidebar.markdown("## Model Information")
st.sidebar.write("**Model Used:** Random Forest Classifier")
st.sidebar.write("**Accuracy:** 71.7%")
st.sidebar.write("- Recall (Treatment): 80%")
st.sidebar.write("- Precision (Treatment): 75%")
st.sidebar.markdown("---")

if gender == "Male":
    st.warning("This model was trained only on female data. Prediction not available for males.")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    country = st.selectbox("Country", [
        "United States", "United Kingdom", "Canada", "Australia", "Sweden",
        "Ireland", "Poland", "South Africa", "New Zealand", "Netherlands",
        "India", "Belgium"
    ])

    occupation = st.selectbox("Occupation", [
        "Student", "Housewife", "Business", "Others", "Corporate"
    ])

    self_employed = st.selectbox("Self Employed", ["Yes", "No"])

    family_history = st.selectbox("Family History", ["Yes", "No"])

    days_indoors = st.selectbox("Days Indoors", [
        "1-14 days", "15-30 days", "31-60 days",
        "More than 2 months", "Go out Every day"
    ])

    growing_stress = st.selectbox("Growing Stress", ["Yes", "No", "Maybe"])

with col2:
    changes_habits = st.selectbox("Changes in Habits", ["Yes", "No", "Maybe"])

    mental_health_history = st.selectbox("Mental Health History", ["Yes", "No", "Maybe"])

    mood_swings = st.selectbox("Mood Swings", ["Low", "Medium", "High"])

    coping_struggles = st.selectbox("Coping Struggles", ["Yes", "No"])

    work_interest = st.selectbox("Work Interest", ["Yes", "No", "Maybe"])

    social_weakness = st.selectbox("Social Weakness", ["Yes", "No", "Maybe"])

    mental_health_interview = st.selectbox("Mental Health Interview", ["Yes", "No", "Maybe"])

    care_options = st.selectbox("Care Options", ["Yes", "No", "Not sure"])

st.markdown("---")

input_data = pd.DataFrame({
        'Country': [country],
        'Occupation': [occupation],
        'self_employed': [self_employed],
        'family_history': [family_history],
        'Days_Indoors': [days_indoors],
        'Growing_Stress': [growing_stress],
        'Changes_Habits': [changes_habits],
        'Mental_Health_History': [mental_health_history],
        'Mood_Swings': [mood_swings],
        'Coping_Struggles': [coping_struggles],
        'Work_Interest': [work_interest],
        'Social_Weakness': [social_weakness],
        'mental_health_interview': [mental_health_interview],
        'care_options': [care_options]
    })

input_encoded = pd.get_dummies(input_data)

if st.button("🔍 Predict"):
    model_features = model.feature_names_in_
    input_encoded = input_encoded.reindex(columns=model_features, fill_value=0)

    prediction = model.predict(input_encoded)
    probability = model.predict_proba(input_encoded)

    st.markdown("## Prediction Result")

    if prediction[0] == 1:
        st.error(f"Likely to need treatment")
    else:
        st.success(f" Unlikely to need treatment")
        