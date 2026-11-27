"""Phase 3: Domain feature engineering and feature selection (Information Gain & RFE)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import (  # noqa: E402
    CATEGORICAL_COLUMNS,
    DATA_PROCESSED_DIR,
    NUMERIC_FEATURE_COLUMNS,
    PLOTS_DIR,
    RANDOM_SEED,
    ensure_project_directories,
)

logger = logging.getLogger(__name__)

ENGINEERED_FEATURE_COLUMNS = [
    "after_hours_ratio",
    "confidential_file_ratio",
    "download_to_access_ratio",
    "attachment_per_email",
    "mb_per_download",
    "off_hours_deviation",
    "exfil_risk_composite",
]


def engineer_behavioural_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute row-level behavioural ratio and risk indicators without cross-row leakage."""
    out = df.copy()

    # Guarantee required base columns exist
    for col in NUMERIC_FEATURE_COLUMNS:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    out["after_hours_ratio"] = (
        out["after_hours_login_count"] / np.maximum(out["login_count"], 1.0)
    ).round(4)
    out["confidential_file_ratio"] = (
        out["confidential_files_accessed"] / np.maximum(out["files_accessed"], 1.0)
    ).round(4)
    out["download_to_access_ratio"] = (
        out["file_downloads"] / np.maximum(out["files_accessed"], 1.0)
    ).round(4)
    out["attachment_per_email"] = (
        out["email_attachments_count"] / np.maximum(out["external_emails_sent"], 1.0)
    ).round(4)
    out["mb_per_download"] = (
        out["data_transferred_mb"] / (out["file_downloads"] + 1.0)
    ).round(4)
    out["off_hours_deviation"] = np.abs(out["avg_login_hour"] - 13.0).round(4)
    out["exfil_risk_composite"] = (
        out["usb_connect_count"] * 2.0
        + out["external_emails_sent"] * 1.0
        + out["http_suspicious_domain_visits"] * 1.5
    ).round(4)

    return out


def get_all_model_numeric_features() -> list[str]:
    """Return the combined list of base numeric + engineered behavioural features."""
    return NUMERIC_FEATURE_COLUMNS + ENGINEERED_FEATURE_COLUMNS


def select_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    top_k: int = 16,
    plots_dir: Path = PLOTS_DIR,
    save_plot: bool = True,
) -> tuple[list[str], pd.DataFrame]:
    """Apply Information Gain (Mutual Information) and Recursive Feature Elimination (RFE).

    Fit strictly on the training split to prevent feature-selection leakage.
    Returns:
        (selected_feature_names, full_ranking_dataframe)
    """
    ensure_project_directories()
    n_features = len(feature_names)
    top_k = min(top_k, n_features)

    # 1. Information Gain (Mutual Information)
    mi_scores = mutual_info_classif(X_train, y_train, random_state=RANDOM_SEED)

    # 2. Recursive Feature Elimination (RFE) with balanced Random Forest
    estimator = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rfe = RFE(estimator=estimator, n_features_to_select=top_k, step=1)
    rfe.fit(X_train, y_train)

    ranking_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mutual_info_score": np.round(mi_scores, 5),
            "rfe_rank": rfe.ranking_,
            "rfe_selected": rfe.support_,
        }
    )

    # Normalized consensus score combining Information Gain and inverse RFE rank
    mi_max = max(1e-9, float(ranking_df["mutual_info_score"].max()))
    ranking_df["mi_norm"] = ranking_df["mutual_info_score"] / mi_max
    ranking_df["rfe_norm"] = 1.0 - (ranking_df["rfe_rank"] - 1) / max(1, n_features - 1)
    ranking_df["consensus_score"] = np.round(
        0.5 * ranking_df["mi_norm"] + 0.5 * ranking_df["rfe_norm"], 4
    )
    ranking_df = ranking_df.sort_values("consensus_score", ascending=False).reset_index(drop=True)

    # Select top_k features by consensus score (union prioritized by consensus)
    selected_features = ranking_df.head(top_k)["feature"].tolist()

    if save_plot:
        plots_dir = Path(plots_dir)
        plots_dir.mkdir(parents=True, exist_ok=True)
        plt.style.use("dark_background")
        top_plot = ranking_df.head(min(15, len(ranking_df))).iloc[::-1]

        fig, ax = plt.subplots(figsize=(10, 6))
        y_pos = np.arange(len(top_plot))
        ax.barh(y_pos - 0.18, top_plot["mi_norm"], height=0.35, label="Information Gain (Norm)", color="#00D4AA")
        ax.barh(y_pos + 0.18, top_plot["rfe_norm"], height=0.35, label="RFE Score (Norm)", color="#38BDF8")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_plot["feature"], fontsize=9)
        ax.set_xlabel("Normalized Importance Score")
        ax.set_title("Phase 3: Feature Selection (Information Gain vs. RFE)", fontsize=12, fontweight="bold")
        ax.legend()
        plt.tight_layout()
        fig.savefig(plots_dir / "feature_selection_comparison.png", dpi=150)
        plt.close(fig)

    return selected_features, ranking_df


def save_feature_selection_report(
    selected_features: list[str],
    ranking_df: pd.DataFrame,
    output_dir: Path = DATA_PROCESSED_DIR,
) -> Path:
    """Persist selected features and full ranking table to JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "feature_selection_report.json"
    payload: dict[str, Any] = {
        "engineered_features": ENGINEERED_FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_COLUMNS,
        "selected_features": selected_features,
        "total_candidate_features": int(len(ranking_df)),
        "selected_count": int(len(selected_features)),
        "ranking": ranking_df.to_dict(orient="records"),
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return report_path
