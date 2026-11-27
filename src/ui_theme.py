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
        position: relative;
        overflow: hidden;
        background: linear-gradient(120deg, rgba(0, 212, 170, 0.16), rgba(56, 189, 248, 0.10)) !important;
        border: 1px solid rgba(94, 234, 212, 0.34);
        border-top-color: rgba(226, 255, 251, 0.42);
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 18px;
        backdrop-filter: blur(18px) saturate(155%);
        -webkit-backdrop-filter: blur(18px) saturate(155%);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.16),
                    0 10px 28px rgba(0, 0, 0, 0.20);
        transition: border-color 180ms ease, box-shadow 180ms ease, transform 180ms ease;
    }
    .soc-header:hover {
        transform: translateY(-1px);
        border-color: rgba(94, 234, 212, 0.52);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.2),
                    0 14px 32px rgba(0, 212, 170, 0.10);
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
        background: linear-gradient(145deg, rgba(255, 255, 255, 0.085), rgba(15, 23, 42, 0.68)) !important;
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-top-color: rgba(226, 232, 240, 0.30);
        border-radius: 10px;
        padding: 16px 18px;
        backdrop-filter: blur(16px) saturate(145%);
        -webkit-backdrop-filter: blur(16px) saturate(145%);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12),
                    0 8px 24px rgba(0, 0, 0, 0.28);
        transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(148, 163, 184, 0.38);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.18),
                    0 14px 30px rgba(0, 0, 0, 0.32);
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
        background: linear-gradient(120deg, rgba(255, 176, 32, 0.15), rgba(255, 176, 32, 0.055)) !important;
        border: 1px solid rgba(255, 196, 82, 0.42);
        border-top-color: rgba(255, 232, 177, 0.52);
        border-left: 4px solid #FFB020;
        border-radius: 8px;
        padding: 10px 14px;
        font-size: 0.86rem;
        color: #FDE68A;
        margin-bottom: 14px;
        backdrop-filter: blur(16px) saturate(145%);
        -webkit-backdrop-filter: blur(16px) saturate(145%);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12),
                    0 8px 22px rgba(0, 0, 0, 0.22);
    }
    .cert-banner {
        background: linear-gradient(120deg, rgba(0, 212, 170, 0.16), rgba(0, 212, 170, 0.055)) !important;
        border: 1px solid rgba(94, 234, 212, 0.42);
        border-top-color: rgba(204, 251, 241, 0.5);
        border-left: 4px solid #00D4AA;
        border-radius: 8px;
        padding: 10px 14px;
        font-size: 0.86rem;
        color: #A7F3D0;
        margin-bottom: 14px;
        backdrop-filter: blur(16px) saturate(145%);
        -webkit-backdrop-filter: blur(16px) saturate(145%);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12),
                    0 8px 22px rgba(0, 0, 0, 0.22);
    }

    /* iPhone-inspired glass treatment for Streamlit action buttons. */
    .stApp button,
    .stApp [data-testid="stSidebarNav"] a,
    .stApp [data-testid="stPageLink"] a {
        position: relative;
        overflow: hidden;
        isolation: isolate;
        display: flex;
        align-items: center;
        justify-content: center;
        min-height: 2.6rem;
        padding: 0.55rem 0.9rem;
        color: #F4FBFF !important;
        background: linear-gradient(145deg, rgba(255, 255, 255, 0.15), rgba(255, 255, 255, 0.045)) !important;
        border: 1px solid rgba(255, 255, 255, 0.24) !important;
        border-top-color: rgba(255, 255, 255, 0.42) !important;
        border-radius: 14px !important;
        text-decoration: none !important;
        backdrop-filter: blur(18px) saturate(160%);
        -webkit-backdrop-filter: blur(18px) saturate(160%);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.2),
                    inset 0 -1px 0 rgba(255, 255, 255, 0.05),
                    0 8px 24px rgba(0, 0, 0, 0.24);
        transition: transform 180ms ease, background 180ms ease,
                    border-color 180ms ease, box-shadow 180ms ease;
    }
    .stApp [data-testid="stSidebarNav"] a,
    .stApp [data-testid="stPageLink"] a {
        width: 100%;
        box-sizing: border-box;
        justify-content: flex-start;
        margin: 3px 0;
    }
    .stApp button::before,
    .stApp [data-testid="stSidebarNav"] a::before,
    .stApp [data-testid="stPageLink"] a::before {
        content: "";
        position: absolute;
        inset: 0;
        z-index: -1;
        pointer-events: none;
        background: linear-gradient(115deg, rgba(255, 255, 255, 0.17), transparent 42%);
        opacity: 0.8;
    }
    .stApp button:hover,
    .stApp [data-testid="stSidebarNav"] a:hover,
    .stApp [data-testid="stPageLink"] a:hover {
        transform: translateY(-1px);
        background: linear-gradient(145deg, rgba(0, 212, 170, 0.26), rgba(255, 255, 255, 0.09)) !important;
        border-color: rgba(94, 234, 212, 0.58) !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.28),
                    0 10px 28px rgba(0, 212, 170, 0.14);
    }
    .stApp button:active,
    .stApp [data-testid="stSidebarNav"] a:active,
    .stApp [data-testid="stPageLink"] a:active {
        transform: scale(0.985);
    }
    .stApp button:focus-visible,
    .stApp [data-testid="stSidebarNav"] a:focus-visible,
    .stApp [data-testid="stPageLink"] a:focus-visible {
        outline: 2px solid rgba(45, 212, 191, 0.9) !important;
        outline-offset: 3px;
    }
    .stApp button:disabled {
        opacity: 0.5;
        box-shadow: none;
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
