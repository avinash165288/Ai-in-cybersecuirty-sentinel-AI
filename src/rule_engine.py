"""Phase 4: Traditional rule-based insider threat detection engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DetectionRule:
    """Definition of a single deterministic SOC rule."""

    rule_id: str
    name: str
    category: str
    weight: int
    description: str


DEFAULT_RULES: list[DetectionRule] = [
    DetectionRule(
        rule_id="R1_AFTER_HOURS_LOGIN",
        name="After-Hours Login Activity",
        category="Unusual Login Timing",
        weight=22,
        description="Multiple after-hours logins (>=2) or off-hours average login (<06:00 or >=21:00).",
    ),
    DetectionRule(
        rule_id="R2_EXCESSIVE_DOWNLOADS",
        name="Excessive File Downloads",
        category="Excessive Downloads",
        weight=25,
        description="Daily file downloads exceed baseline threshold (>=25 downloads).",
    ),
    DetectionRule(
        rule_id="R3_UNUSUAL_DATA_TRANSFER",
        name="High Data Transfer Volume",
        category="Data Exfiltration",
        weight=28,
        description="Outbound or transfer volume >=150 MB in a single day.",
    ),
    DetectionRule(
        rule_id="R4_FAILED_LOGINS",
        name="Multiple Failed Login Attempts",
        category="Credential Abuse",
        weight=25,
        description="Repeated authentication failures (>=4 failed attempts).",
    ),
    DetectionRule(
        rule_id="R5_CONFIDENTIAL_ACCESS",
        name="Confidential File Spike",
        category="Unauthorized Confidential Access",
        weight=25,
        description="High access to restricted/confidential documents (>=8 accesses).",
    ),
    DetectionRule(
        rule_id="R6_USB_EXFILTRATION",
        name="Removable Media + Bulk Transfer",
        category="Data Exfiltration",
        weight=30,
        description="USB media connected (>=2 times) combined with elevated downloads or transfer.",
    ),
]


def evaluate_rules_on_row(row: pd.Series) -> dict[str, Any]:
    """Evaluate all deterministic rules on a single daily activity record."""
    triggered: list[DetectionRule] = []

    after_hours = float(row.get("after_hours_login_count", 0) or 0)
    avg_hour = float(row.get("avg_login_hour", 12) or 12)
    downloads = float(row.get("file_downloads", 0) or 0)
    transfer_mb = float(row.get("data_transferred_mb", 0) or 0)
    failed_logins = float(row.get("failed_login_attempts", 0) or 0)
    confidential = float(row.get("confidential_files_accessed", 0) or 0)
    usb_count = float(row.get("usb_connect_count", 0) or 0)

    if after_hours >= 2 or avg_hour < 6.0 or avg_hour >= 21.0:
        triggered.append(DEFAULT_RULES[0])
    if downloads >= 25:
        triggered.append(DEFAULT_RULES[1])
    if transfer_mb >= 150.0:
        triggered.append(DEFAULT_RULES[2])
    if failed_logins >= 4:
        triggered.append(DEFAULT_RULES[3])
    if confidential >= 8:
        triggered.append(DEFAULT_RULES[4])
    if usb_count >= 2 and (downloads >= 15 or transfer_mb >= 80.0):
        triggered.append(DEFAULT_RULES[5])

    total_weight = min(100, sum(r.weight for r in triggered))
    rule_names = [r.name for r in triggered]

    if total_weight >= 50 or len(triggered) >= 2:
        severity = "High Risk"
        pred = 1
    elif len(triggered) == 1:
        severity = "Suspicious"
        pred = 1
    else:
        severity = "Normal"
        pred = 0

    primary_category = triggered[0].category if triggered else "Normal"
    return {
        "rule_triggered_count": len(triggered),
        "triggered_rules": "; ".join(rule_names) if rule_names else "None",
        "rule_score": int(total_weight),
        "rule_prediction": pred,
        "rule_severity": severity,
        "rule_threat_category": primary_category,
    }


def apply_rule_engine(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the rule-based threat engine across an entire activity DataFrame."""
    results = [evaluate_rules_on_row(row) for _, row in df.iterrows()]
    result_df = pd.DataFrame(results, index=df.index)
    return pd.concat([df.copy(), result_df], axis=1)


def get_rule_probabilities(rule_df: pd.DataFrame) -> np.ndarray:
    """Convert deterministic rule scores (0-100) into heuristic [0, 1] confidence scores."""
    return np.clip(rule_df["rule_score"].to_numpy(dtype=float) / 100.0, 0.0, 1.0)
