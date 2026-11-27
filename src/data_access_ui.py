"""Cached data and model artifact loaders for the Streamlit SOC dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from src.config import DATA_PROCESSED_DIR, DATASET_METADATA_PATH, MODELS_DIR, SAMPLE_CSV_PATH


@st.cache_data(show_spinner=False)
def load_scored_activities() -> pd.DataFrame:
    """Load pre-scored historical activity records."""
    path = DATA_PROCESSED_DIR / "scored_activities.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_active_scored_activities() -> pd.DataFrame:
    """Return this session's uploaded analysis when available, else saved history."""
    uploaded = st.session_state.get("last_uploaded_scored_df")
    if isinstance(uploaded, pd.DataFrame) and not uploaded.empty:
        return uploaded.copy()
    return load_scored_activities()


@st.cache_data(show_spinner=False)
def load_employee_risk_summary() -> pd.DataFrame:
    """Load aggregated employee-level risk leaderboard."""
    path = DATA_PROCESSED_DIR / "employee_risk_summary.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_active_employee_risk_summary() -> pd.DataFrame:
    """Summarize the active session dataset, including uploaded CSV results."""
    active = load_active_scored_activities()
    uploaded = st.session_state.get("last_uploaded_scored_df")
    if not isinstance(uploaded, pd.DataFrame) or uploaded.empty or active.empty:
        return load_employee_risk_summary()

    agg = active.groupby("employee_id", as_index=False).agg(
        department=("department", "first"),
        role=("role", "first"),
        days_monitored=("date", "size"),
        max_risk_score=("risk_score", "max"),
        avg_risk_score=("risk_score", "mean"),
        avg_calibrated_prob=("calibrated_threat_probability", "mean"),
        max_anomaly_score=("autoencoder_anomaly_score", "max"),
        suspicious_days=("predicted_status", lambda s: int((s == "Suspicious").sum())),
        high_risk_days=("predicted_status", lambda s: int((s == "High Risk").sum())),
        total_downloads=("file_downloads", "sum"),
        total_data_mb=("data_transferred_mb", "sum"),
    )
    top_rows = active.loc[active.groupby("employee_id")["risk_score"].idxmax()]
    risk_levels = top_rows.set_index("employee_id")["risk_level"]
    agg["overall_risk_level"] = agg["employee_id"].map(risk_levels)
    return agg.sort_values("max_risk_score", ascending=False).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_json_artifact(filename: str) -> dict[str, Any]:
    """Load a JSON report from data/processed/ safely."""
    path = DATA_PROCESSED_DIR / filename
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_dataset_metadata() -> dict[str, Any]:
    """Load Phase 1 dataset provenance metadata."""
    if not DATASET_METADATA_PATH.exists():
        return {"is_synthetic_demo": True, "dataset_source": "UNKNOWN"}
    return json.loads(DATASET_METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_sample_csv_bytes() -> bytes:
    """Read the sample insider activity CSV as bytes for download or quick testing."""
    if not SAMPLE_CSV_PATH.exists():
        return b""
    return SAMPLE_CSV_PATH.read_bytes()


@st.cache_resource(show_spinner=False)
def load_xai_artifacts() -> dict[str, Any]:
    """Load saved feature pipeline and tree model for live SHAP & LIME explanations."""
    feat_path = MODELS_DIR / "feature_pipeline.joblib"
    if not feat_path.exists():
        return {}
    feat_bundle = joblib.load(feat_path)

    eval_data = load_json_artifact("model_evaluation_summary.json")
    best_name = eval_data.get("best_model", {}).get("model", "XGBoost")

    # Tree model for SHAP (XGBoost or Random Forest)
    tree_name = best_name if best_name in {"XGBoost", "Random Forest"} else "XGBoost"
    tree_file = MODELS_DIR / ("xgb_model.joblib" if tree_name == "XGBoost" else "rf_model.joblib")
    tree_bundle = joblib.load(tree_file)

    return {
        "feature_bundle": feat_bundle,
        "tree_model": tree_bundle["model"],
        "tree_model_name": tree_name,
    }
