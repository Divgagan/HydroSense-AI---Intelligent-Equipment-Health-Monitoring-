"""Interactive dashboard for the saved hydraulic condition model results."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
METRICS_PATH = ROOT / "reports" / "metrics.json"
EXPECTED_TARGETS = {"cooler", "valve", "pump", "accumulator"}
LABEL_NAMES = {
    "cooler": {3: "Close to failure", 20: "Reduced efficiency", 100: "Full efficiency"},
    "valve": {73: "Close to failure", 80: "Severe lag", 90: "Small lag", 100: "Optimal switching"},
    "pump": {0: "No leakage", 1: "Weak leakage", 2: "Severe leakage"},
    "accumulator": {90: "Close to failure", 100: "Severely reduced", 115: "Slightly reduced", 130: "Optimal pressure"},
}

st.set_page_config(page_title="Hydraulic Condition Monitoring", page_icon="⚙️", layout="wide")


def load_results() -> dict:
    if not METRICS_PATH.exists():
        return {}
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        st.error(f"Could not read reports/metrics.json: {exc}")
        return {}


def label_names(target: str, labels: list[int]) -> list[str]:
    names = LABEL_NAMES.get(target, {})
    return [f"{value} · {names.get(value, 'Unknown condition')}" for value in labels]


def show_confusion_matrix(target: str, test: dict) -> None:
    labels = test.get("labels", [])
    matrix = np.asarray(test.get("confusion_matrix", []), dtype=int)
    if matrix.size == 0 or matrix.shape != (len(labels), len(labels)):
        st.info("No confusion matrix is available for this target yet.")
        return

    names = label_names(target, labels)
    matrix_frame = pd.DataFrame(
        matrix,
        index=names,
        columns=[f"Predicted · {name}" for name in names],
    )
    matrix_frame.index.name = "Actual condition"
    st.subheader(f"{target.title()} · final test confusion matrix")
    st.dataframe(
        matrix_frame.style
        .format("{:,.0f}")
        .background_gradient(cmap="Blues", axis=None),
        use_container_width=True,
    )
    st.caption("Rows are actual conditions; columns are predicted conditions. The diagonal contains correct predictions.")


def show_cv(target_result: dict) -> None:
    candidates = target_result.get("cv", [])
    if not candidates:
        st.info("Cross-validation results are not available yet.")
        return
    frame = pd.DataFrame(candidates)
    frame["candidate"] = frame["model"].str.upper() + " · " + frame["features"].str.replace("_", " + ")
    frame = frame.sort_values("mean", ascending=False)
    frame["selected"] = frame.apply(
        lambda row: "Selected" if row["model"] == target_result.get("winner", {}).get("model")
        and row["features"] == target_result.get("winner", {}).get("features") else "",
        axis=1,
    )
    st.bar_chart(frame.set_index("candidate")[["mean"]], y_label="Mean CV macro-F1")
    st.dataframe(
        frame[["candidate", "n_features", "mean", "std", "selected"]]
        .rename(columns={"candidate": "Candidate", "n_features": "Features", "mean": "Mean macro-F1", "std": "Fold SD"})
        .style.format({"Mean macro-F1": "{:.4f}", "Fold SD": "{:.4f}"}),
        hide_index=True,
        use_container_width=True,
    )
    st.caption("Selection uses training-only repeated cross-validation. Fold SD describes fold variation; it is not a confidence interval.")


def main() -> None:
    st.title("Hydraulic System Condition Monitoring")
    st.write("Interactive view of the saved model evaluation, test results, and sensor diagnostics.")

    results = load_results()
    target_results = results.get("targets", {})
    if not target_results:
        st.warning("No target results are available yet. Run `python scripts/run_notebooks.py` first.")
        st.stop()

    available_targets = list(target_results)
    if set(available_targets) != EXPECTED_TARGETS:
        missing = sorted(EXPECTED_TARGETS - set(available_targets))
        st.warning(
            f"Partial results: {len(available_targets)} of 4 targets are present. "
            f"Currently missing: {', '.join(missing)}. The dashboard will update after the modeling notebook finishes."
        )

    with st.sidebar:
        st.header("Explore results")
        st.caption("Maintained and extended by Gagan Diwakar")
        target = st.selectbox("Component", available_targets, format_func=str.title)
        st.caption("Results are read from `reports/metrics.json`; this dashboard does not retrain models.")
        if st.button("Refresh saved results", use_container_width=True):
            st.rerun()

    result = target_results[target]
    winner = result.get("winner", {})
    test = result.get("test", {})
    ci = test.get("macro_f1_ci95", [float("nan"), float("nan")])
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Selected model", f"{winner.get('model', '—').upper()} · {winner.get('features', '—').replace('_', ' + ')}")
    col2.metric("CV macro-F1", f"{winner.get('mean', float('nan')):.4f}", f"± {winner.get('std', float('nan')):.4f} fold SD")
    col3.metric("Test accuracy", f"{test.get('accuracy', float('nan')):.2%}", f"{test.get('n', 0):,} test cycles")
    col4.metric("Test macro-F1", f"{test.get('macro_f1', float('nan')):.4f}", f"95% CI {ci[0]:.4f}–{ci[1]:.4f}")

    overview, validation, stability, sensors, notes = st.tabs(
        ["Test results", "Model comparison", "Stable vs transient", "Sensor diagnostics", "Method and limits"]
    )

    with overview:
        left, right = st.columns([1.4, 1])
        with left:
            show_confusion_matrix(target, test)
        with right:
            st.subheader("Per-condition test results")
            labels = test.get("labels", [])
            support = test.get("class_support", [])
            recall = test.get("per_class_recall", [])
            if labels:
                per_class = pd.DataFrame({
                    "Condition": label_names(target, labels),
                    "Test cycles": support,
                    "Recall": recall,
                })
                st.dataframe(per_class.style.format({"Recall": "{:.1%}"}), hide_index=True, use_container_width=True)
            st.download_button(
                "Download this target's metrics (JSON)",
                json.dumps({target: result}, indent=2),
                file_name=f"{target}_metrics.json",
                mime="application/json",
            )

    with validation:
        st.subheader("Training-only candidate comparison")
        show_cv(result)

    with stability:
        st.subheader("Test metrics by stability flag")
        subgroup_results = result.get("stability", {})
        if subgroup_results:
            stability_rows = []
            for flag, subgroup in subgroup_results.items():
                stability_rows.append({
                    "Group": "Stable" if flag == "0" else "Possibly transient",
                    "Test cycles": subgroup.get("n"),
                    "Accuracy": subgroup.get("accuracy"),
                    "Macro-F1": subgroup.get("macro_f1"),
                    "95% CI": "–".join(f"{value:.3f}" for value in subgroup.get("macro_f1_ci95", [])),
                })
            st.dataframe(
                pd.DataFrame(stability_rows).style.format({"Accuracy": "{:.1%}", "Macro-F1": "{:.4f}"}),
                hide_index=True,
                use_container_width=True,
            )
            chosen_group = st.selectbox("Inspect subgroup confusion matrix", list(subgroup_results),
                                        format_func=lambda flag: "Stable" if flag == "0" else "Possibly transient",
                                        key="stability_group")
            show_confusion_matrix(target, subgroup_results[chosen_group])
        else:
            st.info("Stability subgroup metrics are not available yet.")
        st.caption("Subgroups can have different class mixes. A low fixed-label macro-F1 can occur when a subgroup contains only some of the component conditions.")

    with sensors:
        left, right = st.columns(2)
        permutation = result.get("permutation_sensors", [])
        with left:
            st.subheader("Grouped sensor permutation")
            if permutation:
                perm = pd.DataFrame(permutation).sort_values("mean", ascending=False)
                st.bar_chart(perm.set_index("sensor")[["mean"]], y_label="Macro-F1 change after shuffling")
                st.caption("Computed on a training validation fold. Larger positive drops indicate more model sensitivity; values are diagnostic, not causal.")
            else:
                st.info("Sensor permutation results are not available yet.")
        with right:
            st.subheader("Retrained sensor and family ablation")
            ablations = result.get("ablations", [])
            if ablations:
                ablation = pd.DataFrame(ablations)
                ablation = ablation[ablation["removed"] != "none"].sort_values("mean_drop", ascending=False)
                st.bar_chart(ablation.set_index("removed")[["mean_drop"]], y_label="Mean paired macro-F1 decrease")
                st.caption("Each variant is retrained on training folds. Negative values indicate a small improvement after removal.")
            else:
                st.info("Ablation results are not available yet.")
        ordered = result.get("ordered_sensitivity", [])
        if ordered:
            st.subheader("Ordered-split sensitivity")
            ordered_frame = pd.DataFrame(ordered)
            ordered_frame.index = [f"Window {i + 1}" for i in range(len(ordered_frame))]
            st.dataframe(ordered_frame, use_container_width=True)
            st.caption("This is a row-order sensitivity check, not verified chronological or asset-held-out validation.")

    with notes:
        st.subheader("How to read these scores")
        st.markdown(
            """
            - Each component is a separate classification task on 60-second laboratory test-rig cycles.
            - Candidate selection uses training-only cross-validation. The final test scores the selected model once.
            - The 95% macro-F1 interval bootstraps fixed predictions and assumes independent cycles; it does not include model-selection uncertainty.
            - Random cycle splits may share correlated operating regimes. These results do not establish performance on new machines or field conditions.
            - Permutation and ablation results are model diagnostics, not causal sensor rankings or purchasing recommendations.
            """
        )
        st.caption(
            f"Saved results report {results.get('n_cycles', '—')} cycles and "
            f"{results.get('n_features', '—')} features. See README.md and PROJECT_GUIDE.md for the full protocol."
        )

    st.divider()
    st.caption("Hydraulic Condition Monitoring · maintained and extended by Gagan Diwakar · local dashboard")


if __name__ == "__main__":
    main()
