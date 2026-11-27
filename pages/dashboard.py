"""Page 1: SOC Overview Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_access_ui import (
    load_active_employee_risk_summary,
    load_active_scored_activities,
    load_dataset_metadata,
)
from src.ui_theme import (
    render_dataset_provenance_banner,
    render_kpi_card,
    render_page_header,
)

render_page_header(
    "SENTINEL AI — Enterprise SOC Overview",
    "Historical behavioural risk telemetry across monitored employees, risk tiers, and recent security alerts.",
)

df = load_active_scored_activities()
emp_summary = load_active_employee_risk_summary()
metadata = load_dataset_metadata()

if df.empty:
    st.error("No scored activity data found. Run `python scripts/train_pipeline.py` first.")
    st.stop()

uploaded_name = st.session_state.get("uploaded_activity_name")
if uploaded_name:
    st.info(f"Showing uploaded file: **{uploaded_name}**. Activity scores use the saved models; benchmark metrics are unchanged.")
else:
    render_dataset_provenance_banner(
        bool(metadata.get("is_synthetic_demo", True)),
        str(metadata.get("dataset_source", "")),
    )

# Interactive Sidebar Filters
with st.sidebar:
    st.subheader("Overview Filters")
    depts = sorted(df["department"].dropna().unique().tolist())
    selected_depts = st.multiselect("Departments", depts, default=depts)
    risk_levels = ["Low Risk", "Medium Risk", "High Risk", "Critical Risk"]
    selected_risks = st.multiselect("Risk Levels", risk_levels, default=risk_levels)

filtered = df[
    df["department"].isin(selected_depts) & df["risk_level"].isin(selected_risks)
].copy()

if filtered.empty:
    st.warning("No records match the selected filters.")
    st.stop()

# KPI Cards
total_employees = int(filtered["employee_id"].nunique())
total_activities = int(len(filtered))
suspicious_count = int((filtered["predicted_status"] == "Suspicious").sum())
high_risk_count = int((filtered["predicted_status"] == "High Risk").sum())
high_risk_employees = int(
    filtered.loc[filtered["risk_score"] >= 61, "employee_id"].nunique()
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Employees Analysed", f"{total_employees:,}", "Unique monitored identities", "#38BDF8")
with c2:
    render_kpi_card("Activities Monitored", f"{total_activities:,}", "Historical daily telemetry rows", "#00D4AA")
with c3:
    render_kpi_card(
        "Suspicious Activities",
        f"{suspicious_count + high_risk_count:,}",
        f"{suspicious_count} Suspicious | {high_risk_count} High Risk",
        "#FFB020",
    )
with c4:
    render_kpi_card(
        "High-Risk Employees",
        f"{high_risk_employees:,}",
        "Max Risk Score >= 61",
        "#FF4B5C",
    )

st.markdown("<br>", unsafe_allow_html=True)

# Risk Distribution Charts
col_left, col_right = st.columns(2)

with col_left:
    risk_counts = (
        filtered["risk_level"]
        .value_counts()
        .reindex(["Low Risk", "Medium Risk", "High Risk", "Critical Risk"], fill_value=0)
        .reset_index()
    )
    risk_counts.columns = ["Risk Level", "Count"]
    fig_donut = px.pie(
        risk_counts,
        names="Risk Level",
        values="Count",
        hole=0.55,
        title="Activity Distribution by Risk Band",
        color="Risk Level",
        color_discrete_map={
            "Low Risk": "#00D4AA",
            "Medium Risk": "#FFB020",
            "High Risk": "#F97316",
            "Critical Risk": "#FF4B5C",
        },
    )
    fig_donut.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
    )
    st.plotly_chart(fig_donut, use_container_width=True)

with col_right:
    daily_trend = (
        filtered.groupby(["date", "predicted_status"], as_index=False)
        .size()
        .rename(columns={"size": "Alerts"})
    )
    alerts_only = daily_trend[daily_trend["predicted_status"].isin(["Suspicious", "High Risk"])]
    fig_trend = px.bar(
        alerts_only,
        x="date",
        y="Alerts",
        color="predicted_status",
        title="Daily Suspicious & High-Risk Activity Trend",
        color_discrete_map={"Suspicious": "#FFB020", "High Risk": "#FF4B5C"},
    )
    fig_trend.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        xaxis_title="Date",
        yaxis_title="Flagged Records",
    )
    st.plotly_chart(fig_trend, use_container_width=True)

# Department Risk Breakdown & Top Risky Employees
col_a, col_b = st.columns([1.1, 1.2])
with col_a:
    dept_avg = (
        filtered.groupby("department", as_index=False)["risk_score"]
        .mean()
        .sort_values("risk_score", ascending=True)
    )
    fig_dept = px.bar(
        dept_avg,
        x="risk_score",
        y="department",
        orientation="h",
        title="Average Risk Score by Department",
        color="risk_score",
        color_continuous_scale=["#00D4AA", "#FFB020", "#FF4B5C"],
    )
    fig_dept.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        xaxis_title="Mean Risk Score (0–100)",
        yaxis_title="",
        coloraxis_showscale=False,
    )
    st.plotly_chart(fig_dept, use_container_width=True)

with col_b:
    st.subheader("Top Flagged Employees")
    if not emp_summary.empty:
        top_emps = emp_summary[emp_summary["department"].isin(selected_depts)].head(10)
        st.dataframe(
            top_emps[
                [
                    "employee_id",
                    "department",
                    "role",
                    "max_risk_score",
                    "overall_risk_level",
                    "high_risk_days",
                    "suspicious_days",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

# Recent Security Alerts
st.subheader("Recent Security Alerts (Sorted by Risk Score & Date)")
recent_alerts = (
    filtered[filtered["predicted_status"].isin(["Suspicious", "High Risk"])]
    .sort_values(["risk_score", "date"], ascending=[False, False])
    .head(25)
)
display_cols = [
    "date",
    "employee_id",
    "department",
    "risk_score",
    "risk_level",
    "predicted_threat_category",
    "calibrated_threat_probability",
    "autoencoder_anomaly_score",
    "alert_reason",
]
st.dataframe(recent_alerts[display_cols], use_container_width=True, hide_index=True)
