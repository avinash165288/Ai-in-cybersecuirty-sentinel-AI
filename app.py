"""SENTINEL AI – Enterprise SOC Streamlit Dashboard Entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_access_ui import load_dataset_metadata  # noqa: E402
from src.ui_theme import inject_soc_theme  # noqa: E402

st.set_page_config(
    page_title="SENTINEL AI | Insider Threat SOC",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_soc_theme()

metadata = load_dataset_metadata()
is_demo = bool(metadata.get("is_synthetic_demo", True))

with st.sidebar:
    st.markdown("## 🛡️ SENTINEL AI")
    st.caption("Intelligent Insider Threat Detection & Behavioural Risk Analysis")
    st.divider()
    if is_demo:
        st.warning("Mode: Synthetic Demo Dataset")
    else:
        st.success(f"Mode: {metadata.get('dataset_source', 'CERT Subset')}")
    st.caption("Analysis Scope: Historical Activity Logs (Batch / CSV Upload)")

pages = [
    st.Page("pages/dashboard.py", title="Overview Dashboard", icon="📊", default=True),
    st.Page("pages/employee_analysis.py", title="Employee Behaviour", icon="👤"),
    st.Page("pages/threat_detection.py", title="Threat Detection (CSV)", icon="🚨"),
    st.Page("pages/model_performance.py", title="AI Model Performance", icon="📈"),
    st.Page("pages/explainable_ai.py", title="Explainable AI (SHAP/LIME)", icon="🧠"),
    st.Page("pages/reports.py", title="Security Reports", icon="📄"),
]

pg = st.navigation(pages)
pg.run()
