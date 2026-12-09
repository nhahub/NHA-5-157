from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Diabetes Risk Prediction",
    page_icon="🩺",
    layout="centered",
)

MODEL_PATH = Path(__file__).parent / "diabetes_model.joblib"

# Updated screening threshold per team adjustment (0.30 instead of 0.24)
THRESHOLD = 0.30

SMOKING_MAP = {
    "never": "never",
    "No Info": "no_info",
    "current": "current",
    "former": "past",
    "not current": "past",
    "ever": "past",
}


@st.cache_resource
def load_artifact(path: Path):
    return joblib.load(path)


def preprocess_input(
    gender: str,
    age: float,
    hypertension: str,
    heart_disease: str,
    smoking: str,
    bmi: float,
    hba1c: float,
    glucose: int,
    features: list[str],
) -> tuple[pd.DataFrame, bool]:
    mapped_smoking = SMOKING_MAP[smoking]
    bmi_capped = max(12.0, min(60.0, float(bmi)))
    was_capped = bmi_capped != float(bmi)

    row = {
        "gender": 1 if gender == "Male" else 0,
        "age": float(age),
        "hypertension": 1 if hypertension == "Yes" else 0,
        "heart_disease": 1 if heart_disease == "Yes" else 0,
        "bmi": bmi_capped,
        "HbA1c_level": float(hba1c),
        "blood_glucose_level": int(glucose),
        "smoking_history_never": 1 if mapped_smoking == "never" else 0,
        "smoking_history_no_info": 1 if mapped_smoking == "no_info" else 0,
        "smoking_history_past": 1 if mapped_smoking == "past" else 0,
    }
    return pd.DataFrame([row])[features], was_capped


st.title("🩺 Diabetes Risk Prediction")
st.write(
    "Enter patient clinical and demographic details below to estimate diabetes risk "
    "using the tuned LightGBM model."
)

if not MODEL_PATH.exists():
    st.error(
        "Model file `diabetes_model.joblib` was not found in the app folder. "
        "Please export it from the notebook and place it next to `app.py`."
    )
    st.stop()

artifact = load_artifact(MODEL_PATH)
model = artifact["model"]
features = artifact["features"]

with st.form("patient_form"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.number_input("Age (years)", min_value=0.0, max_value=100.0, value=45.0, step=1.0)
        hypertension = st.selectbox("Hypertension", ["No", "Yes"])
        heart_disease = st.selectbox("Heart Disease", ["No", "Yes"])

    with col2:
        smoking = st.selectbox(
            "Smoking History",
            ["never", "No Info", "current", "former", "not current", "ever"],
        )
        bmi = st.number_input("BMI", min_value=10.0, max_value=100.0, value=27.3, step=0.1)
        hba1c = st.number_input("HbA1c Level (%)", min_value=3.0, max_value=15.0, value=5.8, step=0.1)
        glucose = st.number_input(
            "Blood Glucose Level (mg/dL)", min_value=50, max_value=400, value=140, step=1
        )

    submitted = st.form_submit_button("Predict Risk", type="primary", use_container_width=True)

if submitted:
    input_df, was_capped = preprocess_input(
        gender=gender,
        age=age,
        hypertension=hypertension,
        heart_disease=heart_disease,
        smoking=smoking,
        bmi=bmi,
        hba1c=hba1c,
        glucose=glucose,
        features=features,
    )

    proba = float(model.predict_proba(input_df)[0, 1])
    pred = int(proba >= THRESHOLD)

    st.subheader("Prediction Result")
    st.metric("Predicted Diabetes Probability", f"{proba * 100:.1f}%")
    st.progress(min(max(proba, 0.0), 1.0))

    if pred == 1:
        st.error(
            f"**High Risk — Diabetic** (Probability {proba * 100:.1f}% is at or above "
            f"the screening threshold of {THRESHOLD * 100:.0f}%)."
        )
    else:
        st.success(
            f"**Low Risk — Non-Diabetic** (Probability {proba * 100:.1f}% is below "
            f"the screening threshold of {THRESHOLD * 100:.0f}%)."
        )

    if was_capped:
        st.info("Note: BMI was capped to the medically plausible range (12–60) to match training.")

# ======================== PARAMETER REFERENCE GUIDE ========================
st.divider()
st.subheader("📋 Input Parameters Reference Guide")
st.caption(
    "Quick clinical reference for all model inputs — stays visible below the form so you can test values easily without leaving the page."
)

numeric_ref = pd.DataFrame(
    [
        {
            "Parameter": "Blood Glucose (mg/dL)",
            "Low": "< 70 (Hypoglycemia)",
            "Normal": "70 – 139 (Fasting < 100)",
            "Elevated / Borderline": "140 – 199 (Prediabetic)",
            "High / Severe": "≥ 200 (Diabetic range; dataset 80–300)",
        },
        {
            "Parameter": "HbA1c Level (%)",
            "Low": "< 4.0 (Very low)",
            "Normal": "4.0 – 5.6",
            "Elevated / Borderline": "5.7 – 6.4 (Prediabetic)",
            "High / Severe": "≥ 6.5 (Diabetic; > 7.5 poorly controlled)",
        },
        {
            "Parameter": "BMI (kg/m²)",
            "Low": "< 18.5 (Underweight)",
            "Normal": "18.5 – 24.9",
            "Elevated / Borderline": "25.0 – 29.9 (Overweight)",
            "High / Severe": "30.0 – 39.9 Obese · 40–60 Severe (capped 12–60)",
        },
        {
            "Parameter": "Age (years)",
            "Low": "0.08 – 20 (Very low risk)",
            "Normal": "21 – 44 (Low–moderate)",
            "Elevated / Borderline": "45 – 64 (Higher risk)",
            "High / Severe": "65 – 80 (Highest risk group)",
        },
    ]
)
st.dataframe(numeric_ref, use_container_width=True, hide_index=True)

col_bin, col_smoke = st.columns(2)

with col_bin:
    st.markdown("**Binary & Demographic Inputs**")
    binary_ref = pd.DataFrame(
        [
            {"Input": "Gender", "Options & Meaning": "Female (0) · Male (1)"},
            {
                "Input": "Hypertension",
                "Options & Meaning": "No (0) = normal BP · Yes (1) = diagnosed high blood pressure",
            },
            {
                "Input": "Heart Disease",
                "Options & Meaning": "No (0) = no history · Yes (1) = history of heart disease",
            },
        ]
    )
    st.dataframe(binary_ref, use_container_width=True, hide_index=True)

with col_smoke:
    st.markdown("**Smoking History Options**")
    smoking_ref = pd.DataFrame(
        [
            {"Option": "never", "Meaning": "Patient has never smoked"},
            {"Option": "current", "Meaning": "Patient currently smokes"},
            {"Option": "former", "Meaning": "Smoked in the past and quit (grouped as past)"},
            {"Option": "not current", "Meaning": "Not smoking now, smoked before (grouped as past)"},
            {"Option": "ever", "Meaning": "Smoked at some point in life (grouped as past)"},
            {"Option": "No Info", "Meaning": "Smoking status unknown / not recorded"},
        ]
    )
    st.dataframe(smoking_ref, use_container_width=True, hide_index=True)

st.caption(
    "Disclaimer: This app is for educational and screening-support purposes only and does not replace professional medical diagnosis."
)