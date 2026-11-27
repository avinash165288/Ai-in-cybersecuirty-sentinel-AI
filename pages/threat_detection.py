"""Page 3: Threat Detection & CSV Upload Analysis."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_access_ui import load_sample_csv_bytes
from src.pipeline import score_activity_dataframe, validate_uploaded_activity_csv
from src.ui_theme import render_kpi_card, render_page_header

render_page_header(
    "Threat Detection & Activity Scanner",
    "Upload historical employee activity CSV logs to run AI + Autoencoder + Rule-Based threat detection and generate prioritized alerts.",
)

sample_bytes = load_sample_csv_bytes()

col_up, col_sample = st.columns([2, 1])
with col_up:
    uploaded_file = st.file_uploader(
        "Upload Activity CSV (e.g., data/sample/sample_insider_activities.csv)",
        type=["csv"],
    )
with col_sample:
    st.markdown("**Need a test dataset?**")
    use_sample = st.button("Load Pre-Packaged Sample CSV", use_container_width=True)
    if sample_bytes:
        st.download_button(
            "Download Sample CSV Template",
            data=sample_bytes,
            file_name="sample_insider_activities.csv",
            mime="text/csv",
            use_container_width=True,
        )

if use_sample:
    st.session_state["threat_detection_use_sample"] = True
if uploaded_file is not None:
    st.session_state["threat_detection_use_sample"] = False

input_df: pd.DataFrame | None = None
source_label = ""

if uploaded_file is not None:
    st.session_state["uploaded_activity_name"] = uploaded_file.name
    st.session_state.pop("last_uploaded_scored_df", None)
    try:
        input_df = pd.read_csv(uploaded_file)
        source_label = f"Uploaded File: {uploaded_file.name}"
    except Exception as exc:
        st.error(f"Could not read uploaded CSV file: {exc}")
        st.stop()
elif st.session_state.get("threat_detection_use_sample"):
    if sample_bytes:
        st.session_state["uploaded_activity_name"] = "Pre-Packaged Sample CSV"
        st.session_state.pop("last_uploaded_scored_df", None)
        from io import BytesIO

        input_df = pd.read_csv(BytesIO(sample_bytes))
        source_label = "Sample CSV (data/sample/sample_insider_activities.csv)"
    else:
        st.warning("Sample CSV not found on disk.")

if input_df is None:
    st.info("Upload a CSV file or click **Load Pre-Packaged Sample CSV** above to run threat detection.")
    st.stop()

is_valid, msg = validate_uploaded_activity_csv(input_df)
if not is_valid:
    st.error(f"Invalid CSV Schema: {msg}")
    st.stop()

st.success(f"Loaded {len(input_df):,} records from **{source_label}**.")

with st.spinner("Running Rule Engine, Supervised AI, Autoencoder Anomaly Detection, and Risk Scoring..."):
    try:
        scored_df = score_activity_dataframe(input_df)
        st.session_state["last_uploaded_scored_df"] = scored_df
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        st.stop()

flagged = scored_df[scored_df["predicted_status"].isin(["Suspicious", "High Risk"])].copy()
high_risk = scored_df[scored_df["predicted_status"] == "High Risk"]
suspicious = scored_df[scored_df["predicted_status"] == "Suspicious"]

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Rows Analysed", f"{len(scored_df):,}", f"{scored_df['employee_id'].nunique()} employees", "#38BDF8")
with c2:
    render_kpi_card("High Risk Alerts", f"{len(high_risk):,}", "Risk Score >= 61", "#FF4B5C")
with c3:
    render_kpi_card("Suspicious Alerts", f"{len(suspicious):,}", "Risk Score 31–60", "#FFB020")
with c4:
    render_kpi_card("Normal Activities", f"{len(scored_df) - len(flagged):,}", "Risk Score <= 30", "#00D4AA")

st.markdown("<br>", unsafe_allow_html=True)

if not flagged.empty:
    col_cat, col_risk = st.columns(2)
    with col_cat:
        cat_counts = flagged["predicted_threat_category"].value_counts().reset_index()
        cat_counts.columns = ["Threat Category", "Alerts"]
        fig_cat = px.bar(
            cat_counts,
            x="Alerts",
            y="Threat Category",
            orientation="h",
            title="Detected Threat Categories",
            color="Alerts",
            color_continuous_scale=["#FFB020", "#FF4B5C"],
        )
        fig_cat.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.55)",
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    with col_risk:
        fig_hist = px.histogram(
            scored_df,
            x="risk_score",
            color="predicted_status",
            nbins=25,
            title="Risk Score Distribution Across Analysed Records",
            color_discrete_map={"Normal": "#00D4AA", "Suspicious": "#FFB020", "High Risk": "#FF4B5C"},
        )
        fig_hist.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.55)",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("Generated Security Alerts")
    st.dataframe(
        flagged.sort_values("risk_score", ascending=False)[
            [
                "date",
                "employee_id",
                "department",
                "risk_score",
                "risk_level",
                "predicted_threat_category",
                "calibrated_threat_probability",
                "autoencoder_anomaly_score",
                "triggered_rules",
                "alert_reason",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.success("No suspicious or high-risk activities detected in this dataset.")

csv_export = scored_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download Full Scored Results (CSV)",
    data=csv_export,
    file_name="sentinel_ai_scored_analysis.csv",
    mime="text/csv",
)
