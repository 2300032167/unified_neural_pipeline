import streamlit as st
import numpy as np
import joblib

# Load model
artifact = joblib.load("models/model.joblib")
preproc = artifact["preprocessor"]
model = artifact["model"]

st.title("Unified Neural Pipeline - Prediction UI")
st.write("Enter 20 feature values to get a prediction.")

# Input fields
def input_features():
    features = []
    for i in range(20):
        val = st.number_input(f"Feature {i+1}", value=0.0)
        features.append(val)
    return np.array(features).reshape(1, -1)

features = input_features()

if st.button("Predict"):
    Xt = preproc.transform(features)
    pred = model.predict(Xt)[0]
    prob = model.predict_proba(Xt)[0].tolist()

    st.subheader("Prediction Result")
    st.write(f"**Predicted Class:** {pred}")
    st.write(f"**Probabilities:** {prob}")
