"""Page 6: Security Reports & CSV Exports."""

from __future__ import annotations

from datetime import datetime, timezone

import streamlit as st

from src.config import REPORTS_DIR
from src.data_access_ui import (
    load_active_employee_risk_summary,
    load_active_scored_activities,
    load_dataset_metadata,
    load_json_artifact,
)
from src.ui_theme import render_dataset_provenance_banner, render_page_header

render_page_header(
    "Security Reports & Compliance Exports",
    "Generate downloadable SOC investigation reports, export suspicious activity logs to CSV, and review employee risk summaries.",
)

df = load_active_scored_activities()
emp_summary = load_active_employee_risk_summary()
eval_data = load_json_artifact("model_evaluation_summary.json")
metadata = load_dataset_metadata()

if df.empty:
    st.error("No scored activity data found. Run `python scripts/train_pipeline.py` first.")
    st.stop()

is_demo = bool(metadata.get("is_synthetic_demo", True))
uploaded_name = st.session_state.get("uploaded_activity_name")
if uploaded_name:
    st.info(f"Showing uploaded file: **{uploaded_name}**. The report uses saved-model scores; benchmark metrics are unchanged.")
else:
    render_dataset_provenance_banner(is_demo, str(metadata.get("dataset_source", "")))

flagged = df[df["predicted_status"].isin(["Suspicious", "High Risk"])].sort_values(
    "risk_score", ascending=False
)

# Build dynamic executive Markdown security report
best_model = eval_data.get("best_model", {})
top_risky = emp_summary.head(10) if not emp_summary.empty else df.head(10)

report_lines = [
    "# SENTINEL AI — Insider Threat Investigation Report",
    f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
    f"- **Dataset Source:** {uploaded_name or metadata.get('dataset_source', 'UNKNOWN')}",
    f"- **Synthetic Demonstration Flag:** {is_demo}",
    f"- **Total Daily Activities Monitored:** {len(df):,}",
    f"- **Total Employees Analysed:** {df['employee_id'].nunique():,}",
    f"- **High Risk Alerts:** {(df['predicted_status'] == 'High Risk').sum():,}",
    f"- **Suspicious Alerts:** {(df['predicted_status'] == 'Suspicious').sum():,}",
    "",
    "## Best AI Detection Model",
    f"- **Model:** {best_model.get('model', 'N/A')}",
    f"- **Test F1-Score:** {best_model.get('f1_score', 'N/A')}",
    f"- **Test ROC-AUC:** {best_model.get('roc_auc', 'N/A')}",
    f"- **False Positive Rate:** {best_model.get('false_positive_rate', 'N/A')}",
    f"- **False Negative Rate:** {best_model.get('false_negative_rate', 'N/A')}",
    "",
    "## Top High-Risk Employees",
]

for _, row in top_risky.iterrows():
    report_lines.append(
        f"- **{row['employee_id']}** ({row['department']} / {row['role']}): "
        f"Max Risk Score = {row['max_risk_score']}, Overall Tier = {row['overall_risk_level']}, "
        f"High Risk Days = {row['high_risk_days']}, Suspicious Days = {row['suspicious_days']}"
    )

report_lines.extend(["", "## Top 15 Security Alerts"])
for _, row in flagged.head(15).iterrows():
    report_lines.append(
        f"- [{row['date']}] **{row['employee_id']}** | Score: {row['risk_score']} ({row['risk_level']}) | "
        f"Category: {row['predicted_threat_category']} | Reason: {row['alert_reason']}"
    )

report_md = "\n".join(report_lines)

col1, col2, col3 = st.columns(3)
with col1:
    st.download_button(
        "Download Executive Security Report (.md)",
        data=report_md.encode("utf-8"),
        file_name="sentinel_ai_security_report.md",
        mime="text/markdown",
        use_container_width=True,
    )
with col2:
    st.download_button(
        "Export Suspicious & High-Risk Alerts (.csv)",
        data=flagged.to_csv(index=False).encode("utf-8"),
        file_name="sentinel_ai_suspicious_alerts.csv",
        mime="text/csv",
        use_container_width=True,
    )
with col3:
    if not emp_summary.empty:
        st.download_button(
            "Export Employee Risk Summary (.csv)",
            data=emp_summary.to_csv(index=False).encode("utf-8"),
            file_name="sentinel_ai_employee_risk_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )

if st.button("Save Report Snapshot to outputs/reports/"):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    snap_path = REPORTS_DIR / "latest_security_report.md"
    snap_path.write_text(report_md, encoding="utf-8")
    flagged.to_csv(REPORTS_DIR / "latest_suspicious_alerts.csv", index=False)
    st.success(f"Saved report and CSV snapshot to `{REPORTS_DIR}`")

st.subheader("Employee Risk Summary Table")
if not emp_summary.empty:
    st.dataframe(emp_summary, use_container_width=True, hide_index=True)

st.subheader("Report Preview")
st.markdown(report_md)
