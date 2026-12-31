import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Divorce Prediction",
    page_icon="💍",
    layout="centered"
)

MODEL_PATH = Path("divorce_model.pkl")
FEATURES_PATH = Path("feature_columns.pkl")

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURES_PATH)
    return model, list(feature_columns)

st.title("Divorce Prediction System")
st.write(
    "Answer the 54 questionnaire items. The machine-learning model will "
    "estimate the class based on your responses."
)
st.warning(
    "This is an educational machine-learning project, not a professional "
    "relationship assessment or a reliable way to determine whether a marriage will end."
)

if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
    st.error(
        "Model files are missing. Upload divorce_model.pkl and "
        "feature_columns.pkl to the same GitHub repository as app.py."
    )
    st.stop()

try:
    model, feature_columns = load_artifacts()
except Exception as e:
    st.error(f"Could not load the model files: {e}")
    st.stop()

st.subheader("Questionnaire")
st.caption("Select an answer from 0 to 4 for each question.")

answers = {}
for feature in feature_columns:
    answers[feature] = st.slider(
        label=str(feature),
        min_value=0,
        max_value=4,
        value=2,
        step=1,
        help="Choose a value from 0 to 4."
    )

if st.button("Predict", type="primary", use_container_width=True):
    input_data = pd.DataFrame([answers], columns=feature_columns)

    try:
        prediction = int(model.predict(input_data)[0])

        if prediction == 1:
            st.error("Model prediction: DIVORCED")
        else:
            st.success("Model prediction: NOT DIVORCED")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            confidence = float(max(probabilities)) * 100
            st.write(f"Model confidence: {confidence:.2f}%")
            st.caption(
                "Confidence is the model's estimated class probability, "
                "not a guarantee about any real relationship."
            )

    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.info(
            "Check that feature_columns.pkl contains the same input columns "
            "used when the model was trained."
        )

st.divider()
st.caption("For educational and research purposes only.")
