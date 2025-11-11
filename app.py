import streamlit as st
import joblib
import numpy as np

# --- 1. โหลดโมเดลและ Scaler ที่เซฟไว้ ---
model = joblib.load('diabetes_model.joblib')
scaler = joblib.load('scaler.joblib')

# --- 2. หน้าตา Web App ---
st.title('แบบจำลองทำนายโรคเบาหวาน 🩺')
st.write('กรอกข้อมูลผู้ป่วย 8 ปัจจัยด้านล่างนี้')

# --- 3. สร้างฟอร์มรับข้อมูล (แบ่ง 2 คอลัมน์ให้สวยงาม) ---
col1, col2 = st.columns(2)

with col1:
    Pregnancies = st.number_input('จำนวนครั้งที่ตั้งครรภ์ (Pregnancies)', min_value=0, max_value=20, value=0)
    Glucose = st.number_input('ระดับกลูโคส (Glucose)', min_value=0, max_value=300, value=120)
    BloodPressure = st.number_input('ความดันโลหิต (BloodPressure)', min_value=0, max_value=150, value=70)
    SkinThickness = st.number_input('ความหนาผิวหนัง (SkinThickness)', min_value=0, max_value=100, value=20)

with col2:
    Insulin = st.number_input('ระดับอินซูลิน (Insulin)', min_value=0, max_value=1000, value=79)
    BMI = st.number_input('ค่าดัชนีมวลกาย (BMI)', min_value=0.0, max_value=70.0, value=32.0, format="%.1f")
    DiabetesPedigreeFunction = st.number_input('ประวัติเบาหวานในญาติ (DPF)', min_value=0.0, max_value=3.0, value=0.47, format="%.3f")
    Age = st.number_input('อายุ (Age)', min_value=0, max_value=120, value=33)

# --- 4. ปุ่มทำนายผล ---
if st.button('ทำนายผล (Predict)'):
    # 1. รวบรวมข้อมูล
    features = np.array([[
        Pregnancies, Glucose, BloodPressure, SkinThickness,
        Insulin, BMI, DiabetesPedigreeFunction, Age
    ]])
    
    # 2. Scale ข้อมูล
    features_scaled = scaler.transform(features)
    
    # 3. ทำนาย
    prediction = model.predict(features_scaled)
    
    # 4. แสดงผล
    if prediction[0] == 0:
        st.success('ผลการทำนาย: คุณ "ไม่เป็น" โรคเบาหวาน (ปกติ) ✅')
    else:
        st.error('ผลการทำนาย: คุณ "เป็น" โรคเบาหวาน (มีความเสี่ยง) 🚨')