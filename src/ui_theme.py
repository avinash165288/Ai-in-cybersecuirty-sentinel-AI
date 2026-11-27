"""Shared SOC dark theme styling, KPI cards, and dataset provenance banners."""

from __future__ import annotations

import streamlit as st


SOC_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top right, #0F172A 0%, #070B14 55%, #04070D 100%);
        color: #E2E8F0;
    }
    [data-testid="stSidebar"] {
        background-color: #090F1D;
        border-right: 1px solid #1E293B;
    }
    .soc-header {
        background: linear-gradient(90deg, rgba(0, 212, 170, 0.12) 0%, rgba(56, 189, 248, 0.08) 100%);
        border: 1px solid rgba(0, 212, 170, 0.28);
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 18px;
    }
    .soc-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: 0.4px;
    }
    .soc-subtitle {
        font-size: 0.92rem;
        color: #94A3B8;
        margin-top: 4px;
        margin-bottom: 0;
    }
    .kpi-card {
        background-color: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 16px 18px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94A3B8;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.1;
    }
    .kpi-delta {
        font-size: 0.80rem;
        margin-top: 6px;
        color: #00D4AA;
    }
    .demo-banner {
        background: rgba(255, 176, 32, 0.10);
        border: 1px solid rgba(255, 176, 32, 0.45);
        border-left: 4px solid #FFB020;
        border-radius: 8px;
        padding: 10px 14px;
        font-size: 0.86rem;
        color: #FDE68A;
        margin-bottom: 14px;
    }
    .cert-banner {
        background: rgba(0, 212, 170, 0.10);
        border: 1px solid rgba(0, 212, 170, 0.45);
        border-left: 4px solid #00D4AA;
        border-radius: 8px;
        padding: 10px 14px;
        font-size: 0.86rem;
        color: #A7F3D0;
        margin-bottom: 14px;
    }
</style>
"""


def inject_soc_theme() -> None:
    """Inject custom dark SOC CSS into the active Streamlit page."""
    st.markdown(SOC_CSS, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent cybersecurity header card."""
    inject_soc_theme()
    st.markdown(
        f"""
        <div class="soc-header">
            <div class="soc-title">{title}</div>
            <div class="soc-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str | int, delta: str = "", accent: str = "#00D4AA") -> None:
    """Render a styled SOC metric card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta" style="color: {accent};">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dataset_provenance_banner(is_synthetic_demo: bool, dataset_source: str = "") -> None:
    """Explicitly disclose whether displayed data is Synthetic Demo or CERT Subset."""
    if is_synthetic_demo:
        st.markdown(
            """
            <div class="demo-banner">
                <strong>SYNTHETIC DEMONSTRATION MODE:</strong> Displaying historical activity from a
                clearly labelled synthetic demonstration dataset (not real-world CERT experimental results).
                Place CERT Insider Threat CSVs in <code>data/raw/</code> and re-run ingestion to switch to real logs.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="cert-banner">
                <strong>CERT DATASET ACTIVE ({dataset_source}):</strong> Displaying historical activity
                ingested from the CERT Insider Threat Dataset subset with official ground-truth labels.
            </div>
            """,
            unsafe_allow_html=True,
        )
