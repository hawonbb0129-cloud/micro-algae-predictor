import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="미세조류 생산성 예측", page_icon="🌱")

@st.cache_resource
def load_model():
    return joblib.load("microalgae_model.pkl")

model_data = load_model()
model = model_data["model"]
feature_columns = model_data["feature_columns"]

st.title("미세조류 생물량 생산성 예측")
st.write("CO₂ 농도와 배양 온도를 입력하면 생물량 생산성을 예측합니다.")

temperature = st.slider("배양 온도 (℃)", 25.0, 32.5, 30.0, 0.5)
co2 = st.slider("CO₂ 농도 (%)", 0.04, 15.0, 6.0, 0.1)

values = {
    "temperature": temperature,
    "CO2": co2,
    "temperature_CO2": temperature * co2
}

input_data = pd.DataFrame(
    [[values[col] for col in feature_columns]],
    columns=feature_columns
)

if st.button("생산성 예측하기"):
    prediction = model.predict(input_data)[0]

    st.subheader("AI 예측 결과")
    st.metric("예측 생물량 생산성", f"{prediction:.3f} g/L/day")
    st.caption("예측값은 모델의 추정치이며 실제 측정값과 다를 수 있습니다.")
