"""Page 5: Explainable AI (SHAP Global Importance & LIME Local Explanations)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import PLOTS_DIR
from src.data_access_ui import (
    load_json_artifact,
    load_scored_activities,
    load_xai_artifacts,
)
from src.explainability import (
    create_lime_explainer,
    explain_instance_lime,
    explain_instance_shap,
)
from src.feature_selection import engineer_behavioural_features
from src.ui_theme import render_page_header

render_page_header(
    "Explainable AI (SHAP & LIME)",
    "Transparent global feature importance (SHAP) and individual alert explanations (LIME + local SHAP) showing WHY an employee activity was flagged.",
)

shap_json = load_json_artifact("shap_global_importance.json")
df = load_scored_activities()
xai = load_xai_artifacts()

if not xai or df.empty:
    st.error("XAI artifacts not found. Run `python scripts/train_pipeline.py` first.")
    st.stop()

# Section 1: Global SHAP Importance
st.subheader(f"Global Feature Importance ({xai['tree_model_name']} via SHAP)")
col_shap_chart, col_shap_img = st.columns(2)

with col_shap_chart:
    if shap_json and shap_json.get("features"):
        imp_df = pd.DataFrame(shap_json["features"]).head(14).iloc[::-1]
        fig_imp = px.bar(
            imp_df,
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            title="Top Behavioural Drivers (Mean |SHAP Value|)",
            color="mean_abs_shap",
            color_continuous_scale=["#38BDF8", "#00D4AA"],
        )
        fig_imp.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.55)",
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_imp, use_container_width=True)

with col_shap_img:
    shap_summary_img = PLOTS_DIR / "shap_summary.png"
    if shap_summary_img.exists():
        st.image(str(shap_summary_img), caption="SHAP Beeswarm Summary Plot", use_container_width=True)

st.divider()

# Section 2: Individual Alert Explanation (LIME + Local SHAP)
st.subheader("Individual Alert Explanation (LIME & Local SHAP)")

alert_candidates = df.sort_values("risk_score", ascending=False).head(60).reset_index(drop=True)
option_labels = [
    f"{row['employee_id']} | {row['date']} | Risk: {row['risk_score']:.1f} ({row['predicted_status']}) — {row['predicted_threat_category']}"
    for _, row in alert_candidates.iterrows()
]
selected_label = st.selectbox("Select an Employee Activity Record to Explain", option_labels)
selected_idx = option_labels.index(selected_label)
selected_row = alert_candidates.iloc[[selected_idx]].copy()

st.markdown(f"**Alert Summary:** {selected_row['alert_reason'].iloc[0]}")

# Transform selected row through saved feature pipeline
feat_bundle = xai["feature_bundle"]
row_eng = engineer_behavioural_features(selected_row)
X_all = feat_bundle["preprocessor"].transform(row_eng[feat_bundle["input_cols"]])
X_sel = X_all[:, feat_bundle["selected_indices"]]
selected_features = feat_bundle["selected_features"]
tree_model = xai["tree_model"]

col_lime, col_local_shap = st.columns(2)

with col_lime:
    st.markdown("#### LIME Local Prediction Explanation")
    with st.spinner("Computing LIME explanation..."):
        lime_exp = create_lime_explainer(feat_bundle["X_train_background"], selected_features)
        lime_result = explain_instance_lime(
            lime_exp,
            tree_model.predict_proba,
            X_sel[0],
            num_features=8,
        )
    st.info(lime_result["summary_reason"])
    lime_df = pd.DataFrame(lime_result["contributions"])
    fig_lime = px.bar(
        lime_df.iloc[::-1],
        x="weight",
        y="condition",
        orientation="h",
        color="impact",
        title=f"LIME Feature Weights (Threat Prob: {lime_result['threat_probability']:.2%})",
        color_discrete_map={
            "Increases Threat Likelihood": "#FF4B5C",
            "Supports Normal Activity": "#00D4AA",
        },
    )
    fig_lime.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
    )
    st.plotly_chart(fig_lime, use_container_width=True)

with col_local_shap:
    st.markdown("#### Local SHAP Feature Contributions")
    local_shap_df = explain_instance_shap(
        tree_model,
        X_sel[0],
        selected_features,
        top_n=8,
        background_data=feat_bundle["X_train_background"],
    )
    fig_lshap = px.bar(
        local_shap_df.iloc[::-1],
        x="shap_contribution",
        y="feature",
        orientation="h",
        color="direction",
        title="SHAP Contribution for Selected Activity",
        color_discrete_map={"Increases Risk": "#FF4B5C", "Reduces Risk": "#00D4AA"},
    )
    fig_lshap.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
    )
    st.plotly_chart(fig_lshap, use_container_width=True)
