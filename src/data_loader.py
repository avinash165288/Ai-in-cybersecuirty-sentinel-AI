"""Phase 1: Dataset inspection, CERT Insider Threat ingestion, and synthetic demo generation.

This module implements:
1. Inspection of `data/raw/` for CERT Insider Threat Dataset CSVs.
2. Subset loading and daily per-employee behavioural aggregation for CERT datasets
   with real ground-truth insider labels from `insiders.csv`.
3. Clearly labelled synthetic demonstration dataset generation when the CERT
   dataset is unavailable locally.
4. Schema validation, leakage-safe chronological sorting, and metadata persistence.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    BINARY_TARGET_COLUMN,
    CATEGORICAL_COLUMNS,
    CATEGORY_TARGET_COLUMN,
    CERT_OPTIONAL_FILES,
    CERT_REQUIRED_FILES,
    DATA_RAW_DIR,
    DATASET_METADATA_PATH,
    DATASET_SOURCE_CERT,
    DATASET_SOURCE_SYNTHETIC,
    IDENTIFIER_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    PREPARED_DATASET_PATH,
    PROVENANCE_COLUMNS,
    RANDOM_SEED,
    SAMPLE_CSV_PATH,
    TARGET_COLUMN,
    WORK_HOUR_END,
    WORK_HOUR_START,
    ensure_project_directories,
)

logger = logging.getLogger(__name__)

# Keywords used to identify potentially sensitive files or suspicious web domains in CERT logs
CONFIDENTIAL_KEYWORDS = (
    "confidential",
    "secret",
    "salary",
    "payroll",
    "finance",
    "merger",
    "patent",
    "hr",
    "executive",
    "restricted",
)
SUSPICIOUS_WEB_KEYWORDS = (
    "wikileaks",
    "dropbox",
    "mega.nz",
    "job",
    "career",
    "indeed",
    "monster",
    "linkedin",
    "pastebin",
    "anonfiles",
)


def inspect_cert_directory(raw_dir: Path = DATA_RAW_DIR) -> dict[str, Any]:
    """Inspect `data/raw/` for CERT Insider Threat Dataset files and report schema details."""
    raw_dir = Path(raw_dir)
    inspection: dict[str, Any] = {
        "raw_dir": str(raw_dir),
        "exists": raw_dir.exists(),
        "ready_for_cert_ingestion": False,
        "files": {},
        "answers_file": None,
        "ldap_files": [],
    }

    if not raw_dir.exists():
        return inspection

    for filename in CERT_REQUIRED_FILES + CERT_OPTIONAL_FILES:
        file_path = raw_dir / filename
        if file_path.exists() and file_path.is_file():
            try:
                sample_df = pd.read_csv(file_path, nrows=5)
                columns = list(sample_df.columns)
            except Exception as exc:  # pragma: no cover - defensive read guard
                columns = [f"Error reading header: {exc}"]
            inspection["files"][filename] = {
                "present": True,
                "size_mb": round(file_path.stat().st_size / (1024 * 1024), 3),
                "columns": columns,
            }
        else:
            inspection["files"][filename] = {"present": False, "size_mb": 0.0, "columns": []}

    # Check common locations for ground-truth insider labels
    for candidate in (raw_dir / "answers" / "insiders.csv", raw_dir / "insiders.csv"):
        if candidate.exists() and candidate.is_file():
            inspection["answers_file"] = str(candidate)
            break

    ldap_dir = raw_dir / "LDAP"
    if ldap_dir.exists() and ldap_dir.is_dir():
        inspection["ldap_files"] = [str(p) for p in sorted(ldap_dir.glob("*.csv"))[:5]]

    required_present = all(
        inspection["files"].get(req, {}).get("present", False) for req in CERT_REQUIRED_FILES
    )
    inspection["ready_for_cert_ingestion"] = required_present
    return inspection


def _parse_cert_timestamps(series: pd.Series) -> pd.Series:
    """Parse CERT timestamp strings (MM/DD/YYYY HH:MM:SS or ISO) safely."""
    parsed = pd.to_datetime(series, errors="coerce")
    return parsed


def _load_cert_ldap_profiles(raw_dir: Path) -> pd.DataFrame:
    """Load employee department and role metadata from CERT LDAP CSVs if present."""
    ldap_dir = raw_dir / "LDAP"
    if not ldap_dir.exists():
        return pd.DataFrame(columns=["employee_id", "department", "role"])

    csv_files = sorted(ldap_dir.glob("*.csv"))
    if not csv_files:
        return pd.DataFrame(columns=["employee_id", "department", "role"])

    frames = []
    for path in csv_files[:3]:
        try:
            df = pd.read_csv(path)
            user_col = "user_id" if "user_id" in df.columns else "employee_name"
            if user_col in df.columns:
                subset = pd.DataFrame(
                    {
                        "employee_id": df[user_col].astype(str),
                        "department": df["department"].astype(str)
                        if "department" in df.columns
                        else "General",
                        "role": df["role"].astype(str) if "role" in df.columns else "Employee",
                    }
                )
                frames.append(subset)
        except Exception:
            continue

    if not frames:
        return pd.DataFrame(columns=["employee_id", "department", "role"])

    combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["employee_id"])
    return combined


def _load_cert_ground_truth(raw_dir: Path) -> pd.DataFrame:
    """Load official CERT ground-truth insider intervals from answers/insiders.csv."""
    for candidate in (raw_dir / "answers" / "insiders.csv", raw_dir / "insiders.csv"):
        if candidate.exists():
            gt_df = pd.read_csv(candidate)
            # Standardize column names across CERT versions (r4.2 / r5.2 / r6.2)
            gt_df.columns = [c.strip().lower() for c in gt_df.columns]
            if "user" in gt_df.columns:
                gt_df["user"] = gt_df["user"].astype(str).str.strip()
            for date_col in ("start", "end"):
                if date_col in gt_df.columns:
                    gt_df[date_col] = pd.to_datetime(gt_df[date_col], errors="coerce")
            return gt_df
    return pd.DataFrame()


def load_cert_subset(
    raw_dir: Path = DATA_RAW_DIR,
    max_employees: int = 200,
    max_events_per_file: int = 250_000,
) -> pd.DataFrame:
    """Ingest a manageable subset of the CERT Insider Threat Dataset into daily profiles.

    Raises:
        FileNotFoundError: If required CERT CSV files are missing.
        ValueError: If required columns cannot be parsed from CERT logs.
    """
    inspection = inspect_cert_directory(raw_dir)
    if not inspection["ready_for_cert_ingestion"]:
        missing = [
            f for f in CERT_REQUIRED_FILES if not inspection["files"].get(f, {}).get("present")
        ]
        raise FileNotFoundError(
            f"CERT dataset files missing in {raw_dir}: {', '.join(missing)}"
        )

    gt_df = _load_cert_ground_truth(raw_dir)
    if gt_df.empty:
        raise ValueError(
            "CERT ground-truth file (answers/insiders.csv or insiders.csv) is missing or empty. "
            "Ground-truth labels must never be invented."
        )

    logon_df = pd.read_csv(raw_dir / "logon.csv", nrows=max_events_per_file)
    if not {"user", "date", "activity"}.issubset(logon_df.columns):
        raise ValueError("CERT logon.csv must contain 'user', 'date', and 'activity' columns.")

    logon_df["timestamp"] = _parse_cert_timestamps(logon_df["date"])
    logon_df = logon_df.dropna(subset=["timestamp", "user"]).copy()
    logon_df["employee_id"] = logon_df["user"].astype(str).str.strip()
    logon_df["event_date"] = logon_df["timestamp"].dt.strftime("%Y-%m-%d")

    # Prioritize keeping known ground-truth insiders in the subset, then sample normal users
    insider_users = set(gt_df["user"].dropna().unique()) if "user" in gt_df.columns else set()
    all_users = sorted(logon_df["employee_id"].unique())
    selected_insiders = [u for u in all_users if u in insider_users]
    remaining_slots = max(0, max_employees - len(selected_insiders))
    normal_users = [u for u in all_users if u not in insider_users][:remaining_slots]
    selected_users = set(selected_insiders + normal_users)

    logon_df = logon_df[logon_df["employee_id"].isin(selected_users)].copy()
    logon_df["hour"] = logon_df["timestamp"].dt.hour
    logon_df["is_logon"] = logon_df["activity"].astype(str).str.lower().eq("logon").astype(int)
    logon_df["is_after_hours"] = (
        (logon_df["is_logon"] == 1)
        & ((logon_df["hour"] < WORK_HOUR_START) | (logon_df["hour"] >= WORK_HOUR_END))
    ).astype(int)
    logon_df["is_weekend"] = (logon_df["timestamp"].dt.dayofweek >= 5).astype(int)

    daily = (
        logon_df.groupby(["employee_id", "event_date"], as_index=False)
        .agg(
            login_count=("is_logon", "sum"),
            after_hours_login_count=("is_after_hours", "sum"),
            weekend_activity_flag=("is_weekend", "max"),
            avg_login_hour=("hour", "mean"),
            first_ts=("timestamp", "min"),
            last_ts=("timestamp", "max"),
        )
        .rename(columns={"event_date": "date"})
    )
    daily["session_duration_hours"] = (
        (daily["last_ts"] - daily["first_ts"]).dt.total_seconds().div(3600.0).clip(lower=0.25, upper=24.0)
    )
    daily = daily.drop(columns=["first_ts", "last_ts"])
    daily["failed_login_attempts"] = 0

    # Aggregate device.csv (USB connections)
    device_df = pd.read_csv(raw_dir / "device.csv", nrows=max_events_per_file)
    if {"user", "date", "activity"}.issubset(device_df.columns):
        device_df = device_df[device_df["user"].astype(str).isin(selected_users)].copy()
        device_df["timestamp"] = _parse_cert_timestamps(device_df["date"])
        device_df = device_df.dropna(subset=["timestamp"])
        device_df["date"] = device_df["timestamp"].dt.strftime("%Y-%m-%d")
        device_df["usb_connect"] = (
            device_df["activity"].astype(str).str.lower().eq("connect").astype(int)
        )
        device_daily = (
            device_df.groupby(["user", "date"], as_index=False)["usb_connect"]
            .sum()
            .rename(columns={"user": "employee_id", "usb_connect": "usb_connect_count"})
        )
        daily = daily.merge(device_daily, on=["employee_id", "date"], how="left")
    else:
        daily["usb_connect_count"] = 0

    # Aggregate file.csv (file accesses, confidential files, downloads/copies)
    file_df = pd.read_csv(raw_dir / "file.csv", nrows=max_events_per_file)
    if {"user", "date"}.issubset(file_df.columns):
        file_df = file_df[file_df["user"].astype(str).isin(selected_users)].copy()
        file_df["timestamp"] = _parse_cert_timestamps(file_df["date"])
        file_df = file_df.dropna(subset=["timestamp"])
        file_df["date"] = file_df["timestamp"].dt.strftime("%Y-%m-%d")
        fname_series = (
            file_df["filename"].astype(str).str.lower()
            if "filename" in file_df.columns
            else pd.Series("", index=file_df.index)
        )
        content_series = (
            file_df["content"].astype(str).str.lower()
            if "content" in file_df.columns
            else pd.Series("", index=file_df.index)
        )
        combined_text = fname_series + " " + content_series
        file_df["is_confidential"] = combined_text.apply(
            lambda txt: int(any(kw in txt for kw in CONFIDENTIAL_KEYWORDS))
        )
        file_df["is_download"] = (
            file_df["activity"].astype(str).str.lower().str.contains("copy|open|write", regex=True).astype(int)
            if "activity" in file_df.columns
            else 1
        )
        file_daily = (
            file_df.groupby(["user", "date"], as_index=False)
            .agg(
                files_accessed=("date", "count"),
                confidential_files_accessed=("is_confidential", "sum"),
                file_downloads=("is_download", "sum"),
            )
            .rename(columns={"user": "employee_id"})
        )
        daily = daily.merge(file_daily, on=["employee_id", "date"], how="left")
    else:
        daily["files_accessed"] = 0
        daily["confidential_files_accessed"] = 0
        daily["file_downloads"] = 0

    # Optional email.csv aggregation
    email_path = raw_dir / "email.csv"
    if email_path.exists():
        email_df = pd.read_csv(email_path, nrows=max_events_per_file)
        if {"user", "date"}.issubset(email_df.columns):
            email_df = email_df[email_df["user"].astype(str).isin(selected_users)].copy()
            email_df["timestamp"] = _parse_cert_timestamps(email_df["date"])
            email_df = email_df.dropna(subset=["timestamp"])
            email_df["date"] = email_df["timestamp"].dt.strftime("%Y-%m-%d")
            email_df["is_external"] = (
                email_df["to"].astype(str).str.contains("@", na=False)
                & ~email_df["to"].astype(str).str.contains("dtaa.com", case=False, na=False)
            ).astype(int) if "to" in email_df.columns else 0
            email_df["attach_cnt"] = (
                pd.to_numeric(email_df["attachments"], errors="coerce").fillna(0)
                if "attachments" in email_df.columns
                else 0
            )
            email_df["size_mb"] = (
                pd.to_numeric(email_df["size"], errors="coerce").fillna(0) / (1024.0 * 1024.0)
                if "size" in email_df.columns
                else 0.0
            )
            email_daily = (
                email_df.groupby(["user", "date"], as_index=False)
                .agg(
                    external_emails_sent=("is_external", "sum"),
                    email_attachments_count=("attach_cnt", "sum"),
                    data_transferred_mb=("size_mb", "sum"),
                )
                .rename(columns={"user": "employee_id"})
            )
            daily = daily.merge(email_daily, on=["employee_id", "date"], how="left")

    # Optional http.csv aggregation
    http_path = raw_dir / "http.csv"
    if http_path.exists():
        http_df = pd.read_csv(http_path, nrows=max_events_per_file)
        if {"user", "date", "url"}.issubset(http_df.columns):
            http_df = http_df[http_df["user"].astype(str).isin(selected_users)].copy()
            http_df["timestamp"] = _parse_cert_timestamps(http_df["date"])
            http_df = http_df.dropna(subset=["timestamp"])
            http_df["date"] = http_df["timestamp"].dt.strftime("%Y-%m-%d")
            http_df["is_suspicious_url"] = (
                http_df["url"]
                .astype(str)
                .str.lower()
                .apply(lambda u: int(any(kw in u for kw in SUSPICIOUS_WEB_KEYWORDS)))
            )
            http_daily = (
                http_df.groupby(["user", "date"], as_index=False)["is_suspicious_url"]
                .sum()
                .rename(columns={"user": "employee_id", "is_suspicious_url": "http_suspicious_domain_visits"})
            )
            daily = daily.merge(http_daily, on=["employee_id", "date"], how="left")

    # Fill missing numeric columns from optional logs with 0
    for col in NUMERIC_FEATURE_COLUMNS:
        if col not in daily.columns:
            daily[col] = 0
        daily[col] = pd.to_numeric(daily[col], errors="coerce").fillna(0)

    # Merge LDAP department/role metadata
    ldap_df = _load_cert_ldap_profiles(raw_dir)
    if not ldap_df.empty:
        daily = daily.merge(ldap_df, on="employee_id", how="left")
    daily["department"] = daily.get("department", pd.Series("General", index=daily.index)).fillna("General")
    daily["role"] = daily.get("role", pd.Series("Employee", index=daily.index)).fillna("Employee")

    # Map official CERT ground-truth labels using insider active date windows
    daily["date_dt"] = pd.to_datetime(daily["date"])
    daily[TARGET_COLUMN] = "Normal"
    daily[BINARY_TARGET_COLUMN] = 0
    daily[CATEGORY_TARGET_COLUMN] = "Normal"

    scenario_map = {
        1: "Data Exfiltration",
        2: "Unusual Login Timing",
        3: "Unauthorized Confidential Access",
    }
    for _, row in gt_df.iterrows():
        user_id = str(row.get("user", "")).strip()
        start_dt = row.get("start")
        end_dt = row.get("end")
        scenario = int(row.get("scenario", 1)) if pd.notna(row.get("scenario")) else 1
        if not user_id or pd.isna(start_dt) or pd.isna(end_dt):
            continue
        mask = (
            (daily["employee_id"] == user_id)
            & (daily["date_dt"] >= start_dt.normalize())
            & (daily["date_dt"] <= end_dt.normalize())
        )
        daily.loc[mask, TARGET_COLUMN] = "High Risk"
        daily.loc[mask, BINARY_TARGET_COLUMN] = 1
        daily.loc[mask, CATEGORY_TARGET_COLUMN] = scenario_map.get(scenario, "Data Exfiltration")

    daily = daily.drop(columns=["date_dt"])
    daily["dataset_source"] = DATASET_SOURCE_CERT
    daily["is_synthetic_demo"] = False

    return _finalize_schema(daily)


def generate_synthetic_demo_dataset(
    n_employees: int = 120,
    n_days: int = 45,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a clearly labelled synthetic demonstration dataset modelled on CERT daily telemetry.

    IMPORTANT: This dataset is strictly for demonstration and pipeline verification when
    the real CERT Insider Threat Dataset is unavailable locally. Every row is tagged with
    `dataset_source = "SYNTHETIC_DEMONSTRATION"` and `is_synthetic_demo = True`.
    """
    rng = np.random.default_rng(random_state)

    departments = ["Engineering", "Finance", "HR", "IT_Admin", "Operations", "Sales"]
    roles_by_dept = {
        "Engineering": ["Software Engineer", "DevOps Engineer", "QA Analyst"],
        "Finance": ["Financial Analyst", "Accountant", "Payroll Specialist"],
        "HR": ["HR Coordinator", "Recruiter"],
        "IT_Admin": ["System Administrator", "Security Analyst"],
        "Operations": ["Operations Lead", "Support Engineer"],
        "Sales": ["Account Executive", "Sales Analyst"],
    }

    employee_profiles = []
    for idx in range(1, n_employees + 1):
        dept = departments[idx % len(departments)]
        role = rng.choice(roles_by_dept[dept])
        employee_profiles.append(
            {
                "employee_id": f"EMP_{idx:04d}",
                "department": dept,
                "role": str(role),
                "base_files": float(rng.uniform(12, 32)),
                "base_downloads": float(rng.uniform(2, 8)),
                "base_transfer_mb": float(rng.uniform(4.0, 22.0)),
            }
        )

    dates = pd.date_range(start="2025-01-06", periods=n_days, freq="D")

    # Designate a realistic minority of employees who exhibit either Suspicious or High Risk episodes
    all_emp_ids = [p["employee_id"] for p in employee_profiles]
    high_risk_emps = set(rng.choice(all_emp_ids, size=max(4, int(n_employees * 0.08)), replace=False))
    remaining_emps = [e for e in all_emp_ids if e not in high_risk_emps]
    suspicious_emps = set(rng.choice(remaining_emps, size=max(8, int(n_employees * 0.14)), replace=False))

    records: list[dict[str, Any]] = []
    for profile in employee_profiles:
        emp_id = profile["employee_id"]
        dept = profile["department"]
        role = profile["role"]

        # Assign an active episode window for threat actors so time-series/LSTM sequences are realistic
        if emp_id in high_risk_emps:
            episode_start = int(rng.integers(10, max(12, n_days - 10)))
            episode_len = int(rng.integers(4, 9))
            scenario = str(
                rng.choice(
                    [
                        "Data Exfiltration",
                        "Unauthorized Confidential Access",
                        "Credential Abuse",
                    ]
                )
            )
        elif emp_id in suspicious_emps:
            episode_start = int(rng.integers(8, max(10, n_days - 8)))
            episode_len = int(rng.integers(3, 7))
            scenario = str(
                rng.choice(
                    [
                        "Unusual Login Timing",
                        "Excessive Downloads",
                        "Unauthorized Confidential Access",
                    ]
                )
            )
        else:
            episode_start = -1
            episode_len = 0
            scenario = "Normal"

        for day_idx, dt in enumerate(dates):
            is_weekend = int(dt.dayofweek >= 5)
            # Skip most weekend days for normal employees to reflect realistic enterprise cadence
            if is_weekend and emp_id not in high_risk_emps and rng.random() < 0.85:
                continue

            in_episode = episode_start <= day_idx < (episode_start + episode_len)

            # Baseline normal behaviour
            login_count = int(rng.poisson(1.8)) + 1
            after_hours_logins = int(rng.random() < 0.06)
            failed_logins = int(rng.random() < 0.05)
            avg_login_hour = float(np.clip(rng.normal(9.3, 1.1), 7.0, 18.5))
            session_hours = float(np.clip(rng.normal(8.2, 1.0), 4.0, 11.5))
            files_accessed = int(max(1, rng.poisson(profile["base_files"])))
            confidential_files = int(rng.poisson(1.2 if dept in {"Finance", "HR", "IT_Admin"} else 0.3))
            file_downloads = int(max(0, rng.poisson(profile["base_downloads"])))
            usb_connects = int(rng.random() < 0.04)
            external_emails = int(rng.poisson(1.5 if dept == "Sales" else 0.6))
            email_attachments = int(rng.poisson(0.7))
            data_transferred_mb = float(max(0.5, rng.gamma(2.0, profile["base_transfer_mb"] / 2.0)))
            suspicious_http = int(rng.random() < 0.03)

            threat_label = "Normal"
            is_threat = 0
            threat_category = "Normal"

            if in_episode and emp_id in suspicious_emps:
                threat_label = "Suspicious"
                is_threat = 1
                threat_category = scenario
                if scenario == "Unusual Login Timing":
                    after_hours_logins += int(rng.integers(1, 3))
                    avg_login_hour = float(rng.choice([rng.uniform(0.5, 4.5), rng.uniform(21.0, 23.8)]))
                    session_hours += float(rng.uniform(1.0, 3.0))
                elif scenario == "Excessive Downloads":
                    file_downloads += int(rng.integers(18, 40))
                    files_accessed += int(rng.integers(20, 45))
                    data_transferred_mb += float(rng.uniform(45.0, 120.0))
                else:  # Unauthorized Confidential Access
                    confidential_files += int(rng.integers(5, 14))
                    files_accessed += int(rng.integers(10, 25))
                    suspicious_http += int(rng.integers(1, 3))

            elif in_episode and emp_id in high_risk_emps:
                threat_label = "High Risk"
                is_threat = 1
                threat_category = scenario
                if scenario == "Data Exfiltration":
                    after_hours_logins += int(rng.integers(2, 4))
                    avg_login_hour = float(rng.uniform(22.0, 23.9))
                    usb_connects += int(rng.integers(2, 6))
                    file_downloads += int(rng.integers(35, 85))
                    confidential_files += int(rng.integers(10, 28))
                    external_emails += int(rng.integers(4, 12))
                    email_attachments += int(rng.integers(4, 10))
                    data_transferred_mb += float(rng.uniform(220.0, 680.0))
                    suspicious_http += int(rng.integers(2, 7))
                elif scenario == "Unauthorized Confidential Access":
                    after_hours_logins += int(rng.integers(1, 3))
                    confidential_files += int(rng.integers(15, 36))
                    files_accessed += int(rng.integers(30, 75))
                    file_downloads += int(rng.integers(20, 50))
                    usb_connects += int(rng.integers(1, 4))
                    data_transferred_mb += float(rng.uniform(110.0, 320.0))
                else:  # Credential Abuse
                    login_count += int(rng.integers(4, 9))
                    failed_logins += int(rng.integers(4, 12))
                    after_hours_logins += int(rng.integers(2, 5))
                    avg_login_hour = float(rng.uniform(1.0, 4.5))
                    confidential_files += int(rng.integers(6, 18))
                    data_transferred_mb += float(rng.uniform(80.0, 240.0))

            records.append(
                {
                    "employee_id": emp_id,
                    "date": dt.strftime("%Y-%m-%d"),
                    "department": dept,
                    "role": role,
                    "login_count": login_count,
                    "after_hours_login_count": after_hours_logins,
                    "weekend_activity_flag": is_weekend,
                    "failed_login_attempts": failed_logins,
                    "avg_login_hour": round(avg_login_hour, 2),
                    "session_duration_hours": round(session_hours, 2),
                    "files_accessed": files_accessed,
                    "confidential_files_accessed": confidential_files,
                    "file_downloads": file_downloads,
                    "usb_connect_count": usb_connects,
                    "external_emails_sent": external_emails,
                    "email_attachments_count": email_attachments,
                    "data_transferred_mb": round(data_transferred_mb, 2),
                    "http_suspicious_domain_visits": suspicious_http,
                    "dataset_source": DATASET_SOURCE_SYNTHETIC,
                    "is_synthetic_demo": True,
                    TARGET_COLUMN: threat_label,
                    BINARY_TARGET_COLUMN: is_threat,
                    CATEGORY_TARGET_COLUMN: threat_category,
                }
            )

    df = pd.DataFrame(records)
    return _finalize_schema(df)


def _finalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce consistent column order, deduplicate keys, and sort chronologically."""
    ordered_columns = (
        IDENTIFIER_COLUMNS
        + CATEGORICAL_COLUMNS
        + NUMERIC_FEATURE_COLUMNS
        + PROVENANCE_COLUMNS
        + [TARGET_COLUMN, BINARY_TARGET_COLUMN, CATEGORY_TARGET_COLUMN]
    )
    for col in ordered_columns:
        if col not in df.columns:
            raise ValueError(f"Prepared dataset missing required column: {col}")

    cleaned = df[ordered_columns].copy()
    cleaned["date"] = pd.to_datetime(cleaned["date"]).dt.strftime("%Y-%m-%d")
    cleaned = cleaned.drop_duplicates(subset=IDENTIFIER_COLUMNS, keep="last")
    # Sort chronologically first, then by employee_id to prevent future-leakage in downstream splits
    cleaned = cleaned.sort_values(["date", "employee_id"]).reset_index(drop=True)
    return cleaned


def prepare_dataset(
    mode: str = "auto",
    raw_dir: Path = DATA_RAW_DIR,
    output_path: Path = PREPARED_DATASET_PATH,
    metadata_path: Path = DATASET_METADATA_PATH,
    sample_path: Path = SAMPLE_CSV_PATH,
    max_employees: int = 200,
    n_synthetic_employees: int = 120,
    n_synthetic_days: int = 45,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Prepare the Phase 1 dataset from CERT logs or clearly labelled synthetic demonstration data.

    Args:
        mode: 'auto' (use CERT if available else synthetic demo), 'cert', or 'synthetic'.
        raw_dir: Directory containing raw CERT Insider Threat CSV files.
        output_path: Destination CSV for the prepared dataset.
        metadata_path: Destination JSON storing provenance and summary stats.
        sample_path: Destination CSV for a compact uploadable test sample.
        max_employees: Maximum employees to include when subsetting CERT logs.
        n_synthetic_employees: Number of synthetic employees if generating demo data.
        n_synthetic_days: Number of days per employee if generating demo data.

    Returns:
        Tuple of (prepared DataFrame, metadata dictionary).
    """
    ensure_project_directories()
    mode = mode.lower().strip()
    if mode not in {"auto", "cert", "synthetic"}:
        raise ValueError("mode must be one of 'auto', 'cert', or 'synthetic'.")

    inspection = inspect_cert_directory(raw_dir)
    use_cert = False
    fallback_reason = None

    if mode == "cert":
        use_cert = True
    elif mode == "auto":
        if inspection["ready_for_cert_ingestion"] and inspection["answers_file"]:
            use_cert = True
        else:
            fallback_reason = (
                "CERT Insider Threat Dataset files (logon.csv, device.csv, file.csv, and "
                "answers/insiders.csv) were not found in data/raw/. Generated a clearly "
                "labelled synthetic demonstration dataset instead."
            )

    if use_cert:
        df = load_cert_subset(raw_dir=raw_dir, max_employees=max_employees)
    else:
        df = generate_synthetic_demo_dataset(
            n_employees=n_synthetic_employees,
            n_days=n_synthetic_days,
            random_state=RANDOM_SEED,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    # Create a balanced sample CSV (150 rows) for testing dashboard Threat Detection uploads
    threat_rows = df[df[BINARY_TARGET_COLUMN] == 1].head(45)
    normal_rows = df[df[BINARY_TARGET_COLUMN] == 0].head(105)
    sample_df = (
        pd.concat([normal_rows, threat_rows], ignore_index=True)
        .sort_values(["date", "employee_id"])
        .reset_index(drop=True)
    )
    sample_df.to_csv(sample_path, index=False)

    is_synthetic = bool(df["is_synthetic_demo"].iloc[0])
    class_counts = {str(k): int(v) for k, v in df[TARGET_COLUMN].value_counts().to_dict().items()}
    category_counts = {
        str(k): int(v) for k, v in df[CATEGORY_TARGET_COLUMN].value_counts().to_dict().items()
    }

    metadata: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_source": str(df["dataset_source"].iloc[0]),
        "is_synthetic_demo": is_synthetic,
        "disclaimer": (
            "SYNTHETIC DEMONSTRATION DATASET: Not real-world CERT experimental results."
            if is_synthetic
            else "CERT INSIDER THREAT DATASET SUBSET: Derived from official CERT logs and ground truth."
        ),
        "fallback_reason": fallback_reason,
        "prepared_dataset_path": str(output_path),
        "sample_csv_path": str(sample_path),
        "total_rows": int(len(df)),
        "unique_employees": int(df["employee_id"].nunique()),
        "date_range": {
            "start": str(df["date"].min()),
            "end": str(df["date"].max()),
        },
        "class_distribution": class_counts,
        "threat_category_distribution": category_counts,
        "feature_columns": CATEGORICAL_COLUMNS + NUMERIC_FEATURE_COLUMNS,
        "target_columns": [TARGET_COLUMN, BINARY_TARGET_COLUMN, CATEGORY_TARGET_COLUMN],
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return df, metadata


def load_prepared_dataset(
    dataset_path: Path = PREPARED_DATASET_PATH,
) -> pd.DataFrame:
    """Load the Phase 1 prepared dataset from disk with basic validation."""
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found at {dataset_path}. "
            "Run `python scripts/prepare_dataset.py` first."
        )
    return pd.read_csv(dataset_path)
