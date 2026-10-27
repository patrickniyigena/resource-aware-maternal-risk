"""Local dashboard for frozen maternal-risk research models."""

import json

import pandas as pd
import streamlit as st

from maternal_risk.data import ROOT
from maternal_risk.inference import get_recipe, predict_measurements

LABELS = {
    "age": "Age (years)",
    "temperature_f": "Temperature (degrees F)",
    "temperature_source": "Temperature (source units unresolved)",
    "pulse_bpm": "Pulse (beats/min)",
    "systolic_mmhg": "Systolic BP (mmHg)",
    "diastolic_mmhg": "Diastolic BP (mmHg)",
    "bmi": "BMI (kg/m^2)",
    "hba1c_source": "HbA1c (source units unresolved)",
    "glucose_source": "Glucose (source units unresolved)",
}
EXAMPLE = {
    "age": 28.0,
    "temperature_f": 98.0,
    "temperature_source": 36.5,
    "pulse_bpm": 80.0,
    "systolic_mmhg": 120.0,
    "diastolic_mmhg": 80.0,
    "bmi": 23.0,
    "hba1c_source": 5.0,
    "glucose_source": 6.0,
}


def main() -> None:
    """Render synthetic inference, saved results, and a usage guide."""
    st.set_page_config(page_title="Maternal Risk Research", layout="wide")
    st.title("Maternal Risk Research")
    st.caption("Measurement availability | frozen models | research evidence")
    st.info(
        "Educational demonstration, not a clinical screening tool. "
        "Use synthetic inputs only; predictions reproduce dataset labels."
    )
    dataset = st.sidebar.selectbox("Dataset", ["tanzania", "bangladesh"])
    view = st.sidebar.radio("Explore", ["Inference", "Results", "How to use"])
    if view == "How to use":
        st.header("A synthetic walkthrough")
        st.markdown(
            "1. Select a dataset and full or reduced scenario.\n"
            "2. Inspect the example and mark missing fields.\n"
            "3. Run inference and review all class probabilities.\n"
            "4. Explore held-out results and the documented trade-offs."
        )
        st.warning(
            "Source units for some measurements remain unresolved. "
            "Example numbers are invented source-scale inputs, not "
            "clinical reference values or conversion guidance."
        )
        st.write(
            "Blank measurements use the pipeline's training-fitted "
            "imputation. Invalid values are rejected, not corrected "
            "silently. Inputs are not saved to disk by this app."
        )
        st.markdown(
            (ROOT / "docs/FINAL_FINDINGS.md").read_text(encoding="utf-8")
        )
        return
    if view == "Results":
        st.header("Final held-out results")
        records = json.loads(
            (ROOT / "results/final/metrics.json").read_text(encoding="utf-8")
        )
        frame = pd.DataFrame(records)
        frame = frame.loc[frame["dataset"].eq(dataset)]
        metrics = ["macro_f1", "high_risk_recall", "severe_under_triage"]
        st.dataframe(
            frame[["stratum", "n", "n_high", *metrics]], hide_index=True
        )
        st.bar_chart(frame.set_index("stratum")[metrics])
        st.caption("Higher recall alone does not establish clinical safety.")
        bounds = pd.read_csv(ROOT / "results/final/intervals.csv")
        st.dataframe(
            bounds.loc[bounds["dataset"].eq(dataset)], hide_index=True
        )
        st.caption(
            "95% paired duplicate-group percentile intervals; "
            "delta means reduced minus full. These exclude training "
            "and selection uncertainty. Zero events can give [0, 0]."
        )
        st.image(str(ROOT / "results/figures/final_confusions.png"))
        return
    stratum = st.sidebar.selectbox("Measurements", ["reduced", "full"])
    recipe = get_recipe(dataset, stratum)
    st.header("Synthetic inference")
    st.caption(f"Frozen recipe: {recipe['candidate']}")
    st.warning(
        "Values below are synthetic. Unresolved source units must "
        "not be interpreted as established clinical units."
    )
    if st.button("Reset synthetic example"):
        for key in list(st.session_state):
            if isinstance(key, str) and key.startswith("measurement_"):
                del st.session_state[key]
        st.rerun()
    values: dict[str, float | None] = {}
    with st.form(f"inference_{dataset}_{stratum}"):
        for column in recipe["columns"]:
            key = f"measurement_{dataset}_{stratum}_{column}"
            number = st.number_input(
                LABELS[column], value=EXAMPLE[column], key=key
            )
            missing = st.checkbox(
                "Missing: " + LABELS[column], key=key + "_missing"
            )
            values[column] = None if missing else number
        submitted = st.form_submit_button("Predict synthetic example")
    if submitted:
        try:
            result = predict_measurements(dataset, stratum, values)
        except FileNotFoundError:
            st.error(
                "Local model unavailable. Reproduce Phases 1-6 using "
                "the README. Results exploration remains available."
            )
        except ValueError as error:
            st.error(str(error))
        else:
            st.subheader(f"Predicted dataset label: {result.label}")
            st.bar_chart(pd.Series(result.probabilities, name="Probability"))
            st.write("Model probabilities:", result.probabilities)
            st.write("Imputed fields:", list(result.missing) or "None")


if __name__ == "__main__":
    main()
