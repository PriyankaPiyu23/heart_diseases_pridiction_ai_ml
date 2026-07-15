import streamlit as st
import joblib
import numpy as np

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

.stApp{
background: linear-gradient(to right,#e3f2fd,#ffffff);
}

.title{
text-align:center;
font-size:42px;
font-weight:bold;
color:#d90429;
}

.subtitle{
text-align:center;
font-size:18px;
color:#555;
}

.section{
background:white;
padding:20px;
border-radius:15px;
box-shadow:0px 0px 12px rgba(0,0,0,0.15);
margin-bottom:20px;
}

.footer{
text-align:center;
font-size:16px;
color:gray;
margin-top:40px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
model = joblib.load("heart_model.pkl")
scaler = joblib.load("scaler.pkl")

# ---------------- HEADER ----------------
st.markdown("<div class='title'>❤️ Heart Disease Prediction System ❤️</div>", unsafe_allow_html=True)

st.markdown("<div class='subtitle'>Machine Learning Based Healthcare Application</div>", unsafe_allow_html=True)

st.write("---")

# ---------------- PATIENT DETAILS ----------------

st.subheader("👤 Patient Information")

col1,col2,col3=st.columns(3)

with col1:
    age=st.number_input("Age",18,100,25)

with col2:
    gender=st.selectbox("Gender",["Female","Male"])

with col3:
    weight=st.number_input("Weight (kg)",30.0,200.0,60.0)

col4,col5,col6=st.columns(3)

with col4:
    height=st.number_input("Height (cm)",100.0,220.0,165.0)

with col5:
    bmi=st.number_input("BMI",10.0,50.0,22.0)

with col6:
    heart_rate=st.number_input("Heart Rate",40,180,72)

st.write("---")

# ---------------- LIFESTYLE ----------------

st.subheader("🥗 Lifestyle Information")

col1,col2,col3=st.columns(3)

with col1:
    smoking=st.selectbox("Smoking",["Never","Former","Current"])

with col2:
    alcohol=st.selectbox("Alcohol Intake",["None","Low","Moderate","High"])

with col3:
    physical=st.selectbox("Physical Activity",["Sedentary","Moderate","Active"])

col4,col5=st.columns(2)

with col4:
    diet=st.selectbox("Diet",["Healthy","Average","Unhealthy"])

with col5:
    stress=st.selectbox("Stress Level",["Low","Medium","High"])

st.write("---")

# ---------------- MEDICAL HISTORY ----------------

st.subheader("🩺 Medical History")

col1,col2,col3=st.columns(3)

with col1:
    hypertension=st.selectbox("Hypertension",[0,1])

with col2:
    diabetes=st.selectbox("Diabetes",[0,1])

with col3:
    hyperlipidemia=st.selectbox("Hyperlipidemia",[0,1])

col4,col5=st.columns(2)

with col4:
    family=st.selectbox("Family History",[0,1])

with col5:
    previous=st.selectbox("Previous Heart Problems",[0,1])

st.write("---")

# ---------------- HEALTH PARAMETERS ----------------

st.subheader("❤️ Health Parameters")

col1,col2,col3=st.columns(3)

with col1:
    systolic=st.number_input("Systolic BP",80,220,120)

with col2:
    diastolic=st.number_input("Diastolic BP",40,140,80)

with col3:
    blood_sugar=st.number_input("Blood Sugar",50.0,400.0,100.0)

cholesterol=st.number_input("Cholesterol",100.0,500.0,180.0)

st.write("---")

# ---------------- ENCODING ----------------

gender=1 if gender=="Male" else 0

smoking={"Never":0,"Former":1,"Current":2}[smoking]

alcohol={"None":0,"Low":1,"Moderate":2,"High":3}[alcohol]

physical={"Sedentary":0,"Moderate":1,"Active":2}[physical]

diet={"Healthy":0,"Average":1,"Unhealthy":2}[diet]

stress={"Low":0,"Medium":1,"High":2}[stress]

# ---------------- PREDICT ----------------

if st.button("❤️ Predict Heart Disease",use_container_width=True):

    data=np.array([[

        age,
        gender,
        weight,
        height,
        bmi,
        smoking,
        alcohol,
        physical,
        diet,
        stress,
        hypertension,
        diabetes,
        hyperlipidemia,
        family,
        previous,
        systolic,
        diastolic,
        heart_rate,
        blood_sugar,
        cholesterol

    ]])

    data=scaler.transform(data)

    prediction=model.predict(data)

    st.write("")

    if prediction[0]==1:

        st.error("⚠️ High Risk of Heart Disease")

        st.warning("""
### Recommendations

❤️ Consult a Cardiologist

🥗 Eat Healthy Food

🏃 Exercise Daily

🚭 Stop Smoking

🩺 Monitor Blood Pressure Regularly
""")

    else:

        st.success("🎉 Congratulations!")

        st.balloons()

        st.success("No Heart Disease Detected")

        st.info("""
### Healthy Tips

✅ Continue Healthy Lifestyle

🥗 Balanced Diet

💧 Drink Enough Water

🏃 Exercise Daily

😴 Sleep 7-8 Hours
""")

st.write("---")

st.markdown("""
<div class='footer'>
Developed by <b>Priyanka Sharma</b><br>
Master of Computer Applications (MCA)<br>
Python • Machine Learning • Streamlit
</div>
""",unsafe_allow_html=True)