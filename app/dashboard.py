"""Local dashboard for frozen maternal-risk research models."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from maternal_risk.dashboard_data import explanation_summary, load_evidence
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


METRICS = {
    "macro_f1": "Macro F1 (higher is better)",
    "high_risk_recall": "High-risk recall (higher is better)",
    "severe_under_triage": "High-to-low / true high (lower is better)",
    "log_loss": "Log loss (lower is better)",
}


def _results(dataset: str) -> None:
    st.header("Research results")
    section = st.selectbox(
        "Evidence view",
        [
            "Held-out performance",
            "Calibration",
            "Resources",
            "Development tiers",
            "Development missingness",
            "Development ablations",
        ],
        key="evidence_view",
    )
    if section == "Calibration":
        table = load_evidence("reliability", dataset)
        tier = st.selectbox("Model measurements", ["full", "reduced"])
        table = table.loc[table["stratum"].eq(tier)]
        st.subheader("Held-out reliability: high risk versus rest")
        st.caption(
            "Ten fixed probability bins; empty bins have undefined rates. "
            "Bin supports are shown below; this is descriptive, not a refit."
        )
        figure, axis = plt.subplots(figsize=(7, 4))
        observed = table.loc[table["n"].gt(0)]
        axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Ideal")
        axis.plot(
            observed["mean_probability"],
            observed["observed_high_fraction"],
            marker="o",
            label=tier,
        )
        axis.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="Mean predicted probability",
            ylabel="Observed high-risk fraction",
        )
        axis.legend()
        st.pyplot(figure)
        plt.close(figure)
        st.dataframe(table, hide_index=True)
        return
    if section == "Resources":
        st.subheader("Frozen pipeline resources")
        table = load_evidence("resources", dataset)
        st.dataframe(table, hide_index=True)
        st.bar_chart(table.set_index("stratum")[["median_ms", "p95_ms"]])
        st.caption(
            "Bytes: serialized size. Milliseconds: single development-row "
            "inference, five warmups and 50 repeats on the original "
            "Windows machine. Not a target-device benchmark."
        )
        return
    metric = st.selectbox(
        "Metric", list(METRICS), format_func=lambda key: METRICS[key]
    )
    if section.startswith("Development"):
        st.subheader(section + " (five development folds)")
        name = "missingness" if section.endswith("missingness") else "tiers"
        table = load_evidence(name, dataset)
        if name == "tiers":
            if section.endswith("tiers"):
                table = table.loc[table["family"].eq("tier")]
            else:
                table = table.loc[
                    ~table["family"].eq("tier") & table["mode"].eq("none")
                ]
        model = st.selectbox("Model family", sorted(table["model"].unique()))
        table = table.loc[table["model"].eq(model)]
        if name == "missingness":
            modes = st.multiselect(
                "Mask application",
                sorted(table["mode"].unique()),
                default=sorted(table["mode"].unique()),
            )
            table = table.loc[table["mode"].isin(modes)]
            if table.empty:
                st.info(
                    "Select at least one mask application to display results."
                )
                return
            chart = table.pivot(
                index="rate", columns="mode", values=metric + "_mean"
            )
            st.line_chart(chart)
            st.caption(
                "Rate is the simulated missingness probability (0–1). "
                "none is the unmasked reference; validation_only masks "
                "validation records, train_and_validation masks both. "
                "Seeds are averaged within folds before computing SD."
            )
        else:
            st.bar_chart(table.set_index("scenario")[[metric + "_mean"]])
        st.caption(
            "Mean and sample fold SD are development summaries, not "
            "held-out results or confidence intervals."
        )
        columns = [
            c
            for c in [
                "scenario",
                "feature_count",
                "model",
                "mode",
                "rate",
                metric + "_mean",
                metric + "_std",
            ]
            if c in table
        ]
        st.dataframe(table[columns], hide_index=True)
        return
    st.subheader("Final held-out performance")
    records = load_evidence("metrics", dataset)
    comparison = st.selectbox(
        "Comparison", ["Both", "full", "reduced", "delta"]
    )
    bounds = load_evidence("intervals", dataset)
    bounds = bounds.loc[bounds["metric"].eq(metric)]
    bounds = bounds.loc[
        bounds["comparison"].isin(
            ["full", "reduced"] if comparison == "Both" else [comparison]
        )
    ]
    figure, axis = plt.subplots(figsize=(7, 3))
    positions = np.arange(len(bounds))
    axis.hlines(positions, bounds["lower"], bounds["upper"], color="teal")
    axis.scatter(bounds["estimate"], positions, color="teal")
    axis.set_yticks(positions, bounds["comparison"])
    axis.set_xlabel(METRICS[metric])
    axis.margins(y=0.4)
    if comparison == "delta":
        axis.axvline(0, color="gray", linestyle="--")
    st.pyplot(figure)
    plt.close(figure)
    st.dataframe(bounds, hide_index=True)
    st.caption(
        "95% paired duplicate-group percentile intervals, 1,000 draws. "
        "Delta = reduced minus full. Intervals exclude selection/training "
        "uncertainty; no observed events can yield [0, 0]."
    )
    st.dataframe(
        records[["stratum", "n", "n_high", *METRICS]], hide_index=True
    )
    st.subheader("Confusion matrices (counts)")
    labels = (
        ["low", "high"] if dataset == "tanzania" else ["low", "mid", "high"]
    )
    for record in records.to_dict("records"):
        st.write(
            f"{record['stratum']}: rows = true class; columns = predicted"
        )
        st.dataframe(
            pd.DataFrame(
                record["confusion_matrix"], index=labels, columns=labels
            )
        )


def _interpretation(dataset: str) -> None:
    st.header("Model interpretation")
    st.caption(
        "Development-fold explanations of high-risk probability. "
        "These describe the selected models, not the current input."
    )
    tier = st.selectbox("Model measurements", ["full", "reduced"])
    method = st.selectbox(
        "Explanation",
        ["Grouped SHAP", "Permutation importance"],
        key="explanation_method",
    )
    name, metric = (
        ("shap", "mean_abs_shap")
        if method == "Grouped SHAP"
        else ("permutation", "macro_f1_drop")
    )
    table = load_evidence(name, dataset)
    table = table.loc[table["stratum"].eq(tier)]
    summary = explanation_summary(table, metric)
    st.bar_chart(summary[["mean"]])
    st.dataframe(summary)
    st.caption(
        "Mean and sample SD across folds after averaging background "
        "seeds/repeats within each fold. SHAP magnitude is in high-risk "
        "probability units; permutation is macro-F1 drop (can be negative). "
        "Paired blood-pressure measurements form one group."
    )
    with st.expander("Background stability and interpretation limits"):
        stability = load_evidence("stability", dataset)
        st.dataframe(
            stability.loc[stability["stratum"].eq(tier)], hide_index=True
        )
        st.write(
            "Small background/sample sizes and correlated predictors can "
            "change rankings. Importance is not causal measurement value; "
            "use the controlled development ablations alongside it."
        )


def main() -> None:
    """Render synthetic inference, saved results, and a usage guide."""
    st.set_page_config(page_title="Maternal Risk Research", layout="wide")
    st.title("Maternal Risk Research")
    st.caption("Measurement availability | frozen models | research evidence")
    dataset = st.sidebar.selectbox("Dataset", ["tanzania", "bangladesh"])
    view = st.sidebar.radio(
        "Explore", ["Inference", "Results", "Interpretation", "How to use"]
    )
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
            "Read high-risk recall alongside macro-F1 and the confusion "
            "matrix: greater recall can come with more false alarms. "
            "The Results view contains the public aggregate evidence. "
            "Development experiments and held-out results are separate; "
            "neither establishes clinical safety."
        )
        return
    if view in {"Results", "Interpretation"}:
        try:
            if view == "Results":
                _results(dataset)
            else:
                _interpretation(dataset)
        except (ValueError, FileNotFoundError, KeyError) as error:
            st.error(f"Shared evidence is unavailable or changed: {error}")
            st.caption(
                "Restore the matching tracked artifacts before continuing."
            )
        return
    stratum = st.sidebar.selectbox("Measurements", ["reduced", "full"])
    try:
        recipe = get_recipe(dataset, stratum)
    except (ValueError, FileNotFoundError, KeyError) as error:
        st.error(f"Model recipe is unavailable or changed: {error}")
        return
    st.header("Synthetic inference")
    st.caption(f"Frozen recipe: {recipe['candidate']}")
    st.caption(
        "Start with the invented example below or enter values in the "
        "displayed units. Mark unavailable measurements as missing."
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
        except (ValueError, KeyError) as error:
            st.error(str(error))
        else:
            st.subheader(f"Predicted dataset label: {result.label}")
            st.bar_chart(pd.Series(result.probabilities, name="Probability"))
            st.write("Model probabilities:", result.probabilities)
            st.write("Imputed fields:", list(result.missing) or "None")


if __name__ == "__main__":
    main()
