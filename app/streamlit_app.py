import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

st.set_page_config(
    page_title="FairAge Responsible AI Dashboard",
    layout="wide"
)

st.title("FairAge — Responsible AI Computer Vision Dashboard")

st.warning(
    "Academic prototype only. Not for autonomous legal age verification, surveillance, identity recognition, or access-control decisions."
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Live Camera Demo",
        "Fairness Audit",
        "Grad-CAM Explainability",
        "Safety Policy",
        "Sample Predictions",
    ],
)

CHECKPOINT_PATH = ROOT / "models/best_efficientnet_b2_fairage_v2.pth"


@st.cache_resource
def cached_model():
    from src.models.inference import load_model
    return load_model(CHECKPOINT_PATH)


def show_overview():
    st.header("Final Model Performance")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model", "EfficientNet-B2")
    col2.metric("Accuracy", "56.24%")
    col3.metric("Macro F1", "0.5536")
    col4.metric("Adjacent ±1 Accuracy", "93.87%")

    st.markdown(
        """
        FairAge predicts age buckets from face images and evaluates the system using
        accuracy, macro F1, ordinal age-bin distance, fairness audits, explainability,
        and safety-policy outcomes.
        """
    )

    history_path = ROOT / "outputs/sample_results/history_efficientnet_b2.csv"
    if history_path.exists():
        st.subheader("Training History")
        history = pd.read_csv(history_path)
        st.dataframe(history)
        st.line_chart(
            history.set_index("epoch")[["val_accuracy", "val_macro_f1", "val_weighted_f1"]]
        )


def show_live_camera_demo():
    st.header("Live Camera Demo")

    st.info(
        "Capture one image from your browser camera, run EfficientNet-B2 inference, "
        "and apply the safety policy. The image is not stored by this Streamlit app."
    )

    if not CHECKPOINT_PATH.exists():
        st.error(f"Model checkpoint missing: {CHECKPOINT_PATH}")
        return

    confidence_threshold = st.slider(
        "Confidence threshold for manual fallback",
        min_value=0.10,
        max_value=0.95,
        value=0.75,
        step=0.05,
    )

    st.markdown("### Optional Fairness Context")

    race_group = st.selectbox(
        "Race group for audit context only — not predicted by the model",
        [
            "Not provided",
            "Black",
            "East Asian",
            "Indian",
            "Latino_Hispanic",
            "Middle Eastern",
            "Southeast Asian",
            "White",
        ],
    )

    gender_group = st.selectbox(
        "Gender group for audit context only — not predicted by the model",
        [
            "Not provided",
            "Female",
            "Male",
        ],
    )

    st.caption(
        "Race and gender are not inferred from the webcam image. "
        "They are optional audit attributes used only to explain historical subgroup performance."
    )

    camera_image = st.camera_input("Take a photo for age-bucket prediction")

    if camera_image is not None:
        image = Image.open(camera_image).convert("RGB")

        st.subheader("Captured Image")
        st.image(image, width=320)

        with st.spinner("Running EfficientNet-B2 inference..."):
            from src.models.inference import predict_age_bucket

            model = cached_model()
            result = predict_age_bucket(
                image=image,
                model=model,
                confidence_threshold=confidence_threshold,
            )

        st.subheader("Prediction Result")

        col1, col2, col3 = st.columns(3)
        col1.metric("Predicted Age Bucket", result["predicted_age"])
        col2.metric("Confidence", f"{result['confidence']:.2%}")
        col3.metric("Manual Fallback", "Yes" if result["manual_fallback"] else "No")

        st.markdown("### Policy Decision")

        if result["policy_decision"] == "assistive_adult_bucket":
            st.success("Assistive adult bucket — not a legal age-verification decision.")
        elif result["policy_decision"] == "manual_check_low_confidence":
            st.warning("Manual review required because model confidence is below threshold.")
        elif result["policy_decision"] == "manual_check_young_or_uncertain":
            st.warning("Manual review required because the predicted class is young or uncertain.")
        else:
            st.warning("Manual review required.")

        st.code(result["policy_decision"])

        st.caption(
            "Responsible AI note: this prediction must not be used for autonomous age verification, "
            "identity recognition, surveillance, or access-control decisions."
        )

        st.markdown("### Selected Fairness Audit Context")

        st.caption(
            "The following subgroup metrics come from the validation fairness audit. "
            "They are not live predictions of race or gender."
        )

        race_path = ROOT / "outputs/fairness/fairness_race_efficientnet_b2.csv"
        gender_path = ROOT / "outputs/fairness/fairness_gender_efficientnet_b2.csv"

        if race_group != "Not provided" and race_path.exists():
            race_df = pd.read_csv(race_path)
            race_row = race_df[race_df["race"] == race_group]
            if not race_row.empty:
                st.write(f"Race-group audit metrics: **{race_group}**")
                st.dataframe(race_row, use_container_width=True)

                r = race_row.iloc[0]
                c1, c2, c3 = st.columns(3)
                c1.metric("Race Group Accuracy", f"{r['accuracy']:.2%}")
                c2.metric("Race Group Macro F1", f"{r['macro_f1']:.3f}")

                adjacent_cols = ["adjacent_accuracy", "adjacent_acc", "adjacent_within_1", "adjacent_within_1_accuracy"]
                adjacent_col = next((col for col in adjacent_cols if col in race_row.columns), None)

                if adjacent_col:
                    c3.metric("Adjacent ±1 Accuracy", f"{r[adjacent_col]:.2%}")
                elif "mean_abs_distance" in race_row.columns:
                    c3.metric("Mean Abs Bin Distance", f"{r['mean_abs_distance']:.3f}")
                else:
                    c3.metric("Adjacent ±1 Accuracy", "N/A")

        if gender_group != "Not provided" and gender_path.exists():
            gender_df = pd.read_csv(gender_path)
            gender_row = gender_df[gender_df["gender"] == gender_group]
            if not gender_row.empty:
                st.write(f"Gender-group audit metrics: **{gender_group}**")
                st.dataframe(gender_row, use_container_width=True)

                g = gender_row.iloc[0]
                c1, c2, c3 = st.columns(3)
                c1.metric("Gender Group Accuracy", f"{g['accuracy']:.2%}")
                c2.metric("Gender Group Macro F1", f"{g['macro_f1']:.3f}")

                adjacent_cols = ["adjacent_accuracy", "adjacent_acc", "adjacent_within_1", "adjacent_within_1_accuracy"]
                adjacent_col = next((col for col in adjacent_cols if col in gender_row.columns), None)

                if adjacent_col:
                    c3.metric("Adjacent ±1 Accuracy", f"{g[adjacent_col]:.2%}")
                elif "mean_abs_distance" in gender_row.columns:
                    c3.metric("Mean Abs Bin Distance", f"{g['mean_abs_distance']:.3f}")
                else:
                    c3.metric("Adjacent ±1 Accuracy", "N/A")


def show_fairness():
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


def show_gradcam():
    st.header("Grad-CAM Explainability")

    xai_files = sorted((ROOT / "outputs/xai").glob("gradcam_*.png"))

    if not xai_files:
        st.info("No Grad-CAM files found.")
        return

    cols = st.columns(2)
    for i, img_path in enumerate(xai_files):
        cols[i % 2].image(
            str(img_path),
            caption=img_path.name,
            use_container_width=True,
        )


def show_safety_policy():
    st.header("Safety Policy")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Manual Fallback Rate", "98.97%")
    col2.metric("Assistive Adult Bucket", "1.03%")
    col3.metric("False Adult Risk", "1 / 10,954")
    col4.metric("False Adult Risk Rate", "0.0091%")

    st.markdown(
        """
        The safety policy is intentionally conservative:

        - low-confidence predictions go to manual review
        - young or uncertain age buckets go to manual review
        - only high-confidence older age buckets enter the assistive adult bucket
        """
    )


def show_sample_predictions():
    st.header("Safe Sample Predictions")

    sample_path = ROOT / "outputs/sample_results/validation_predictions_sample.csv"

    if sample_path.exists():
        sample = pd.read_csv(sample_path)
        st.dataframe(sample)
    else:
        st.info("Sample prediction file not found.")


if page == "Overview":
    show_overview()
elif page == "Live Camera Demo":
    show_live_camera_demo()
elif page == "Fairness Audit":
    show_fairness()
elif page == "Grad-CAM Explainability":
    show_gradcam()
elif page == "Safety Policy":
    show_safety_policy()
elif page == "Sample Predictions":
    show_sample_predictions()
