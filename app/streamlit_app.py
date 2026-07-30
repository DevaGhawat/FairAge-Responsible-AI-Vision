import streamlit as st
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="FairAge Responsible AI Dashboard", layout="wide")

st.title("FairAge — Responsible AI Computer Vision Dashboard")

st.warning(
    "Academic prototype only. Not for autonomous legal age verification, surveillance, identity recognition, or access-control decisions."
)

st.header("Final Model Performance")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Model", "EfficientNet-B2")
col2.metric("Accuracy", "56.24%")
col3.metric("Macro F1", "0.5536")
col4.metric("Adjacent ±1 Accuracy", "93.87%")

st.header("Fairness Audit")

race_path = ROOT / "outputs/fairness/fairness_race_efficientnet_b2.csv"
gender_path = ROOT / "outputs/fairness/fairness_gender_efficientnet_b2.csv"
inter_path = ROOT / "outputs/fairness/fairness_intersectional_efficientnet_b2.csv"

if race_path.exists():
    race = pd.read_csv(race_path)
    st.subheader("Race-level Fairness")
    st.dataframe(race)
    st.bar_chart(race.set_index("race")["accuracy"])

if gender_path.exists():
    gender = pd.read_csv(gender_path)
    st.subheader("Gender-level Fairness")
    st.dataframe(gender)
    st.bar_chart(gender.set_index("gender")["accuracy"])

if inter_path.exists():
    inter = pd.read_csv(inter_path)
    st.subheader("Intersectional Fairness")
    st.dataframe(inter.sort_values("accuracy", ascending=True))

st.header("Figures")

for fig in [
    ROOT / "outputs/figures/age_distribution.png",
    ROOT / "outputs/figures/confusion_matrix_efficientnet_b2.png",
    ROOT / "outputs/figures/race_accuracy_efficientnet_b2.png",
]:
    if fig.exists():
        st.image(str(fig), caption=fig.name, use_container_width=True)

st.header("Grad-CAM Explainability")

for img in sorted((ROOT / "outputs/xai").glob("gradcam_*.png")):
    st.image(str(img), caption=img.name, use_container_width=True)

st.header("Safety Policy")

policy = pd.DataFrame({
    "Metric": [
        "Manual fallback rate",
        "Assistive adult bucket rate",
        "False adult risk count",
        "False adult risk rate"
    ],
    "Value": [
        "98.97%",
        "1.03%",
        "1 / 10,954",
        "0.0091%"
    ]
})

st.dataframe(policy)

sample_path = ROOT / "outputs/sample_results/validation_predictions_sample.csv"
if sample_path.exists():
    st.subheader("Safe Sample Predictions")
    sample = pd.read_csv(sample_path)
    st.dataframe(sample)
