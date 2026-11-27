"""Phase 8: Calibrated 0-100 Employee Behavioural Risk Scoring Engine.

Explicitly distinguishes:
- `calibrated_threat_probability`: Supervised model probability in [0, 1].
- `autoencoder_anomaly_score`: Uncalibrated reconstruction error score in [0, 1].
- `rule_score`: Deterministic SOC rule severity in [0, 100].
- `risk_score`: Final weighted composite risk score in [0, 100].
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import RISK_BANDS


def map_risk_level(score: float) -> str:
    """Map numeric 0-100 risk score to Low, Medium, High, or Critical Risk."""
    s = int(round(np.clip(score, 0, 100)))
    for low, high, label in RISK_BANDS:
        if low <= s <= high:
            return label
    return "Critical Risk" if s > 80 else "Low Risk"


def build_alert_reason(row: pd.Series) -> str:
    """Generate a concise human-readable explanation for why an alert was raised."""
    reasons: list[str] = []

    triggered = str(row.get("triggered_rules", "None"))
    if triggered and triggered != "None":
        reasons.append(f"Rules: {triggered}")

    if float(row.get("confidential_files_accessed", 0) or 0) >= 5:
        reasons.append(f"Confidential files accessed ({int(row['confidential_files_accessed'])})")
    if float(row.get("file_downloads", 0) or 0) >= 20:
        reasons.append(f"High downloads ({int(row['file_downloads'])})")
    if float(row.get("data_transferred_mb", 0) or 0) >= 100:
        reasons.append(f"Data transfer ({float(row['data_transferred_mb']):.1f} MB)")
    if float(row.get("after_hours_login_count", 0) or 0) >= 2:
        reasons.append(f"After-hours logins ({int(row['after_hours_login_count'])})")
    if float(row.get("usb_connect_count", 0) or 0) >= 2:
        reasons.append(f"USB connections ({int(row['usb_connect_count'])})")
    if float(row.get("failed_login_attempts", 0) or 0) >= 3:
        reasons.append(f"Failed logins ({int(row['failed_login_attempts'])})")

    if not reasons:
        prob = float(row.get("calibrated_threat_probability", 0.0) or 0.0)
        anom = float(row.get("autoencoder_anomaly_score", 0.0) or 0.0)
        if prob >= 0.5 or anom >= 0.6:
            reasons.append("Multivariate behavioural deviation detected by AI ensemble")
        else:
            reasons.append("Within normal behavioural baseline")

    return " | ".join(reasons)


def infer_threat_category(row: pd.Series) -> str:
    """Infer the most likely threat category from behavioural telemetry and rules."""
    if str(row.get("risk_level", "Low Risk")) == "Low Risk":
        return "Normal"

    if float(row.get("usb_connect_count", 0) or 0) >= 2 or float(row.get("data_transferred_mb", 0) or 0) >= 150:
        return "Data Exfiltration"
    if float(row.get("failed_login_attempts", 0) or 0) >= 4:
        return "Credential Abuse"
    if float(row.get("confidential_files_accessed", 0) or 0) >= 6:
        return "Unauthorized Confidential Access"
    if float(row.get("file_downloads", 0) or 0) >= 20:
        return "Excessive Downloads"
    if float(row.get("after_hours_login_count", 0) or 0) >= 2 or float(row.get("avg_login_hour", 12) or 12) >= 21:
        return "Unusual Login Timing"

    rule_cat = str(row.get("rule_threat_category", "Normal"))
    return rule_cat if rule_cat != "Normal" else "Abnormal Behavioural Pattern"


def compute_risk_scores(
    df_with_rules: pd.DataFrame,
    calibrated_probabilities: np.ndarray,
    anomaly_scores: np.ndarray,
    reconstruction_mse: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute composite 0-100 risk scores while keeping probabilities & anomaly scores distinct."""
    out = df_with_rules.copy()

    probs = np.clip(np.asarray(calibrated_probabilities, dtype=float), 0.0, 1.0)
    anom = np.clip(np.asarray(anomaly_scores, dtype=float), 0.0, 1.0)
    rule_norm = np.clip(out["rule_score"].to_numpy(dtype=float) / 100.0, 0.0, 1.0)

    composite = 100.0 * (0.55 * probs + 0.25 * anom + 0.20 * rule_norm)
    risk_scores = np.round(np.clip(composite, 0.0, 100.0), 1)

    out["calibrated_threat_probability"] = np.round(probs, 4)
    out["autoencoder_anomaly_score"] = np.round(anom, 4)
    if reconstruction_mse is not None:
        out["autoencoder_reconstruction_mse"] = np.round(np.asarray(reconstruction_mse, dtype=float), 5)

    out["risk_score"] = risk_scores
    out["risk_level"] = [map_risk_level(s) for s in risk_scores]

    # Classify activity into Normal / Suspicious / High Risk
    out["predicted_status"] = np.where(
        risk_scores >= 61,
        "High Risk",
        np.where(risk_scores >= 31, "Suspicious", "Normal"),
    )
    out["predicted_threat_category"] = [infer_threat_category(row) for _, row in out.iterrows()]
    out["alert_reason"] = [build_alert_reason(row) for _, row in out.iterrows()]

    return out


def summarize_employee_risk(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily risk scores into an employee-level risk leaderboard."""
    summary = (
        scored_df.groupby(["employee_id", "department", "role"], as_index=False)
        .agg(
            days_monitored=("date", "count"),
            max_risk_score=("risk_score", "max"),
            avg_risk_score=("risk_score", "mean"),
            avg_calibrated_prob=("calibrated_threat_probability", "mean"),
            max_anomaly_score=("autoencoder_anomaly_score", "max"),
            suspicious_days=("predicted_status", lambda s: int((s == "Suspicious").sum())),
            high_risk_days=("predicted_status", lambda s: int((s == "High Risk").sum())),
            total_downloads=("file_downloads", "sum"),
            total_data_mb=("data_transferred_mb", "sum"),
        )
        .sort_values(["max_risk_score", "avg_risk_score"], ascending=False)
        .reset_index(drop=True)
    )
    summary["avg_risk_score"] = summary["avg_risk_score"].round(1)
    summary["avg_calibrated_prob"] = summary["avg_calibrated_prob"].round(4)
    summary["max_anomaly_score"] = summary["max_anomaly_score"].round(4)
    summary["total_data_mb"] = summary["total_data_mb"].round(2)
    summary["overall_risk_level"] = [map_risk_level(s) for s in summary["max_risk_score"]]
    return summary
