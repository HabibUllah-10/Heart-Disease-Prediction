
import streamlit as st
import pandas as pd
import joblib

# ---------------- LOAD MODEL ----------------
model = joblib.load("SVM_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

# ---------------- PAGE CONFIGURATION ----------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* Main Background */
.stApp {
    background: linear-gradient(135deg, #D6EAF8, #E8F6F3);
}

/* Main Title */
h1 {
    color: #063B5C !important;
    text-align: center;
    font-size: 42px !important;
    font-weight: 800 !important;
}

/* Section Headings */
h2, h3 {
    color: #075985 !important;
    font-weight: bold !important;
}

/* Input Labels */
label {
    color: #064663 !important;
    font-weight: 700 !important;
}

/* Information Box */
.info-box {
    background: linear-gradient(90deg, #087E8B, #075985);
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    color: white !important;
    font-size: 18px;
    font-weight: bold;
    margin-bottom: 20px;
}

/* Input Fields */
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #FFFFFF !important;
    border: 1px solid #70AFC4 !important;
    border-radius: 10px !important;
}

/* Slider Color */
.stSlider [data-baseweb="slider"] {
    color: #087E8B !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #075985, #087E8B);
    color: white !important;
    border-radius: 12px;
    border: none;
    width: 100%;
    height: 55px;
    font-size: 20px;
    font-weight: bold;
    transition: 0.3s;
}

/* Button Hover */
.stButton > button:hover {
    background: #063B5C;
    border: 2px solid #087E8B;
    color: white !important;
}

/* Result Messages */
div[data-testid="stAlert"] {
    border-radius: 12px;
    font-size: 18px;
    font-weight: bold;
}

/* Divider */
hr {
    border-color: #80B7C9;
}

/* Footer */
.footer {
    text-align: center;
    color: #075985;
    font-weight: bold;
    font-size: 15px;
    margin-top: 30px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown("""
<h1>❤️ Heart Disease Prediction System</h1>
""", unsafe_allow_html=True)

st.markdown("""
<div class="info-box">
Enter your health information below to estimate your heart disease risk.
</div>
""", unsafe_allow_html=True)

st.divider()

# ---------------- USER INPUT ----------------

st.subheader("👤 Personal Information")

age = st.slider("Age", 18, 100, 40)

sex = st.selectbox(
    "Sex",
    ["M", "F"]
)

st.subheader("🫀 Heart Health Information")

chest_pain = st.selectbox(
    "Chest Pain Type",
    ["ATA", "NAP", "TA", "ASY"]
)

resting_bp = st.number_input(
    "Resting Blood Pressure (mm Hg)",
    80, 200, 120
)

cholesterol = st.number_input(
    "Cholesterol (mg/dL)",
    100, 600, 200
)

fasting_bs = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dL",
    [0, 1]
)

resting_ecg = st.selectbox(
    "Resting ECG",
    ["Normal", "ST", "LVH"]
)

max_hr = st.slider(
    "Maximum Heart Rate",
    60, 220, 150
)

exercise_angina = st.selectbox(
    "Exercise-Induced Angina",
    ["Y", "N"]
)

oldpeak = st.slider(
    "Oldpeak (ST Depression)",
    0.0, 6.0, 1.0
)

st_slope = st.selectbox(
    "ST Slope",
    ["Up", "Flat", "Down"]
)

st.divider()

# ---------------- PREDICTION ----------------

if st.button("🔍 Predict Heart Disease Risk"):

    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    # Create DataFrame
    input_df = pd.DataFrame([raw_input])

    # Add missing columns
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Arrange columns correctly
    input_df = input_df[expected_columns]

    # Scale input
    scaled_input = scaler.transform(input_df)

    # Predict
    prediction = model.predict(scaled_input)[0]

    st.divider()
    st.subheader("📊 Prediction Result")

    if prediction == 1:

        st.error("""
        ⚠️ HIGH RISK OF HEART DISEASE

        """)

    else:

        st.success("""
        ✅ LOW RISK OF HEART DISEASE

       
        """)



# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
❤️ Heart Disease Prediction System | Machine Learning Project
</div>
""", unsafe_allow_html=True)
