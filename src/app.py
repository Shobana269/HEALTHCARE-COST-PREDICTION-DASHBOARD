import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

DATA_PATH = Path("data/insurance_synthetic.csv")
MODEL_PATH = Path("artifacts/healthcare_model.pkl")
METRICS_PATH = Path("artifacts/metrics.json")
USD_TO_INR = 93.62
st.set_page_config(page_title="Healthcare Cost Analytics", layout="wide")
st.title("Healthcare Cost Prediction & Analytics Dashboard")
st.caption("End-to-end ML pipeline with reproducible synthetic cohort, model leaderboard, and what-if optimization.")

if not MODEL_PATH.exists():
    st.error("Model not found. Run `python data/generate_dataset.py` and `python src/train.py` first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]

with st.sidebar:
    currency = st.sidebar.radio("Display Currency", ["INR (₹)", "USD ($)"], index=0)
    rate = USD_TO_INR if currency == "INR (₹)" else 1.0
    symbol = "₹" if currency == "INR (₹)" else "$"
    st.header("Patient Profile")
    age = st.slider("Age", 18, 80, 34)
    sex = st.selectbox("Sex", ["female", "male"])
    bmi = st.slider("BMI", 16.0, 50.0, 29.4, step=0.1)
    children = st.selectbox("Dependents", [0, 1, 2, 3, 4, 5])
    smoker = st.selectbox("Smoker", ["no", "yes"])
    scope = st.selectbox("Coverage Scope", ["india", "worldwide"])
    region_options = (
        [
            "south_india",
            "north_india",
            "west_india",
            "east_india",
            "northeast_india",
            "central_india",
        ]
        if scope == "india"
        else ["global_average"]
    )
    region = st.selectbox("Region", region_options)

smoker_flag = 1.0 if smoker == "yes" else 0.0
age_bracket = "18-29" if age <= 29 else "30-44" if age <= 44 else "45-59" if age <= 59 else "60+"

row = pd.DataFrame([{
    "age": age,
    "sex": sex,
    "bmi": bmi,
    "children": children,
    "smoker": smoker,
    "scope": scope,
    "region": region,
    "bmi_smoker_interaction": bmi * smoker_flag,
    "age_bracket": age_bracket,
}])

opt_row = row.copy()
opt_row["bmi"] = min(bmi, 24.9)
opt_row["smoker"] = "no"
opt_row["bmi_smoker_interaction"] = 0.0

pred = float(pipeline.predict(row)[0])
opt_pred = float(pipeline.predict(opt_row)[0])
savings = max(0.0, pred - opt_pred)

c1, c2, c3 = st.columns(3)
c1.metric("Predicted Annual Cost", f"{symbol}{pred * rate:,.2f}")
c2.metric("Optimized Scenario Cost", f"{symbol}{opt_pred * rate:,.2f}")
c3.metric("Estimated Savings", f"{symbol}{savings * rate:,.2f}")
if METRICS_PATH.exists():
    st.subheader("Model Leaderboard (Holdout Test Set)")
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    st.dataframe(pd.DataFrame(metrics["leaderboard"]).T, use_container_width=True)

if DATA_PATH.exists():
    df = pd.read_csv(DATA_PATH).drop_duplicates()
    st.subheader("BMI vs. Medical Charges by Smoking Status")
    fig, ax = plt.subplots(figsize=(8, 4))
    for status, color in [("no", "#2563eb"), ("yes", "#dc2626")]:
        subset = df[df["smoker"] == status]
        ax.scatter(subset["bmi"], subset["charges"]* rate, label=f"Smoker: {status}", alpha=0.45, s=16, c=color)
    ax.set_xlabel("BMI")
    ax.set_ylabel(f"Annual Charges ({symbol})")
    ax.legend()
    st.pyplot(fig)