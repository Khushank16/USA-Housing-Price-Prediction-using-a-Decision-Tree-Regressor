"""USA Housing Price Predictor (Decision Tree Regressor)."""

import pickle
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
MODEL_PATH = Path(__file__).parent / "housing_model.pkl"

# Exact feature names and order the model was trained with.
FEATURES = [
    "Avg. Area Income",
    "Avg. Area House Age",
    "Avg. Area Number of Rooms",
    "Area Population",
]

# Limits come from X.describe() on the training data, rounded inward.
# A decision tree cannot extrapolate, so inputs stay inside this range.
RANGES = {
    "Avg. Area Income": {
        "min": 17800.0, "max": 107700.0, "default": 68583.0,
        "step": 500.0, "format": "%.0f", "unit": "USD per year",
    },
    "Avg. Area House Age": {
        "min": 2.65, "max": 9.51, "default": 5.98,
        "step": 0.1, "format": "%.2f", "unit": "years",
    },
    "Avg. Area Number of Rooms": {
        "min": 3.24, "max": 10.75, "default": 6.99,
        "step": 0.1, "format": "%.2f", "unit": "rooms",
    },
    "Area Population": {
        "min": 173.0, "max": 69600.0, "default": 36164.0,
        "step": 100.0, "format": "%.0f", "unit": "people",
    },
}

st.set_page_config(page_title="USA Housing Price Predictor", page_icon="🏠", layout="wide")


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def get_model():
    """Load the model and stop the app with a clear message if anything is wrong."""
    try:
        model = load_model()
    except FileNotFoundError:
        st.error(f"Model file not found: {MODEL_PATH}\n\nPut housing_model.pkl next to app.py.")
        st.stop()
    except Exception as e:
        st.error(f"Could not load the model (often a scikit-learn version mismatch).\n\n{e}")
        st.stop()

    if list(model.feature_names_in_) != FEATURES:
        st.error(
            "Feature mismatch between the app and the model.\n\n"
            f"Model expects: {list(model.feature_names_in_)}\n\n"
            f"App provides: {FEATURES}"
        )
        st.stop()
    return model


def build_report(input_df: pd.DataFrame, prediction: float, timestamp: str) -> str:
    """Plain-text report of the inputs and the result."""
    lines = [
        "USA Housing Price Prediction",
        f"Date: {timestamp}",
        "Model: Decision Tree Regressor",
        "",
        "INPUTS",
        "------",
    ]
    for name in FEATURES:
        lines.append(f"{name} ({RANGES[name]['unit']}): {input_df[name].iloc[0]:,.2f}")
    lines += [
        "",
        "RESULT",
        "------",
        f"Estimated House Price: ${prediction:,.0f}",
        "",
        "Note: Rough estimate from a decision tree model, not a valuation.",
    ]
    return "\n".join(lines)


def render_sidebar():
    with st.sidebar:
        st.header("About")
        st.write("Model: Decision Tree Regressor, tuned with Randomized Search.")
        st.write("Inputs: 4 numeric area features. No encoding or scaling is applied.")

        st.subheader("Allowed input ranges")
        st.dataframe(
            pd.DataFrame(
                {
                    "Min": [RANGES[f]["min"] for f in FEATURES],
                    "Max": [RANGES[f]["max"] for f in FEATURES],
                },
                index=FEATURES,
            )
        )
        st.caption(
            "Decision trees give step-like estimates and cannot extrapolate "
            "beyond the training data. Treat the result as a rough estimate."
        )


def render_inputs() -> dict:
    st.subheader("Area details")
    left, right = st.columns(2)
    column_for = {
        "Avg. Area Income": left,
        "Avg. Area House Age": left,
        "Avg. Area Number of Rooms": right,
        "Area Population": right,
    }

    values = {}
    for name in FEATURES:
        r = RANGES[name]
        with column_for[name]:
            values[name] = st.number_input(
                f"{name} ({r['unit']})",
                min_value=r["min"],
                max_value=r["max"],
                value=r["default"],
                step=r["step"],
                format=r["format"],
                key=name,
            )
    return values


def render_result():
    input_df = st.session_state["input_df"]
    prediction = st.session_state["prediction"]
    timestamp = st.session_state["predicted_at"]

    st.divider()
    st.subheader("Result")
    st.metric("Estimated House Price", f"${prediction:,.0f}")

    with st.expander("Show the exact inputs sent to the model"):
        st.dataframe(input_df)

    st.download_button(
        label="Download inputs and result (.txt)",
        data=build_report(input_df, prediction, timestamp),
        file_name="housing_prediction.txt",
        mime="text/plain",
    )


# ------------------------------------------------------------------
# App
# ------------------------------------------------------------------
model = get_model()
render_sidebar()

st.title("🏠 USA Housing Price Predictor")
st.write("Enter the details of an area below to get an estimated house price.")
st.divider()

inputs = render_inputs()

if st.button("Predict Price", type="primary"):
    # Exact feature names and order, no extra preprocessing.
    input_df = pd.DataFrame([inputs], columns=FEATURES)

    # Stored in session_state so the result survives the rerun
    # that Streamlit triggers when the download button is clicked.
    st.session_state["input_df"] = input_df
    st.session_state["prediction"] = float(model.predict(input_df)[0])
    st.session_state["predicted_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

if "prediction" in st.session_state:
    render_result()