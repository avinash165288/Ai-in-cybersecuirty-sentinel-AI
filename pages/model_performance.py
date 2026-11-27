"""Page 4: AI Model Performance & Rule-Based Comparison."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import PLOTS_DIR
from src.data_access_ui import load_json_artifact
from src.ui_theme import (
    render_dataset_provenance_banner,
    render_kpi_card,
    render_page_header,
)

render_page_header(
    "AI Model Performance & Evaluation",
    "Objective test-split comparison across Rule-Based Detection, Machine Learning (RF, XGBoost, SVM), Deep Learning (ANN, LSTM), and Autoencoder Anomaly Detection.",
)

eval_data = load_json_artifact("model_evaluation_summary.json")
if not eval_data or not eval_data.get("models"):
    st.error("Model evaluation metrics not found. Run `python scripts/train_pipeline.py` first.")
    st.stop()

is_demo = bool(eval_data.get("is_synthetic_demo", True))
render_dataset_provenance_banner(is_demo, "SYNTHETIC_DEMONSTRATION" if is_demo else "CERT_SUBSET")

best = eval_data.get("best_model", {})
models_list = eval_data["models"]

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Best AI Model", str(best.get("model", "N/A")), f"Score type: {best.get('score_type', 'probability')}", "#00D4AA")
with c2:
    render_kpi_card("Best Test F1-Score", f"{best.get('f1_score', 0):.4f}", f"Precision: {best.get('precision', 0):.4f} | Recall: {best.get('recall', 0):.4f}", "#38BDF8")
with c3:
    auc_str = f"{best['roc_auc']:.4f}" if best.get("roc_auc") is not None else "N/A"
    render_kpi_card("Best ROC-AUC", auc_str, f"Accuracy: {best.get('accuracy', 0):.4f}", "#00D4AA")
with c4:
    render_kpi_card(
        "Error Rates (Best)",
        f"FPR: {best.get('false_positive_rate', 0):.4f}",
        f"FNR: {best.get('false_negative_rate', 0):.4f}",
        "#FFB020",
    )

st.info(
    "**Score Calibration Note:** Supervised models (Random Forest, XGBoost, SVM, ANN, LSTM) output "
    "probabilities, whereas the **Autoencoder** outputs an **uncalibrated reconstruction error anomaly score**."
)

# Build flat comparison DataFrame
rows = []
for m in models_list:
    cm = m.get("confusion_matrix", {})
    rows.append(
        {
            "Model": m["model"],
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1-Score": m["f1_score"],
            "ROC-AUC": m["roc_auc"] if m["roc_auc"] is not None else 0.0,
            "FPR": m["false_positive_rate"],
            "FNR": m["false_negative_rate"],
            "TN": cm.get("tn", 0),
            "FP": cm.get("fp", 0),
            "FN": cm.get("fn", 0),
            "TP": cm.get("tp", 0),
            "Output Type": m.get("score_type", ""),
        }
    )
metrics_df = pd.DataFrame(rows)

st.subheader("Test Split Benchmark Table")
st.dataframe(metrics_df, use_container_width=True, hide_index=True)

# Grouped Metrics Bar Chart + Interactive Confusion Matrix Inspector
col_chart, col_cm = st.columns([1.4, 1.0])

with col_chart:
    melted = metrics_df.melt(
        id_vars=["Model"],
        value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig_bar = px.bar(
        melted,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Model Comparison Across Key Metrics",
    )
    fig_bar.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        yaxis_range=[0, 1.08],
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with col_cm:
    selected_model = st.selectbox("Inspect Confusion Matrix", metrics_df["Model"].tolist())
    sel_row = metrics_df[metrics_df["Model"] == selected_model].iloc[0]
    cm_matrix = [[int(sel_row["TN"]), int(sel_row["FP"])], [int(sel_row["FN"]), int(sel_row["TP"])]]
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=cm_matrix,
            x=["Predicted Normal", "Predicted Threat"],
            y=["Actual Normal", "Actual Threat"],
            text=[[str(v) for v in r] for r in cm_matrix],
            texttemplate="%{text}",
            textfont={"size": 18},
            colorscale="Teal",
            showscale=False,
        )
    )
    fig_cm.update_layout(
        title=f"Confusion Matrix — {selected_model}",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_cm, use_container_width=True)

# Saved ROC Curve & Feature Selection Plots
st.subheader("Evaluation Visualizations")
p1, p2 = st.columns(2)
roc_img = PLOTS_DIR / "model_roc_comparison.png"
fs_img = PLOTS_DIR / "feature_selection_comparison.png"
with p1:
    if roc_img.exists():
        st.image(str(roc_img), caption="ROC Curve Comparison (Test Split)", use_container_width=True)
with p2:
    if fs_img.exists():
        st.image(str(fs_img), caption="Feature Selection: Information Gain vs. RFE", use_container_width=True)
