"""Central configuration, paths, and dataset schema constants for SENTINEL AI."""

from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_SAMPLE_DIR = DATA_DIR / "sample"
MODELS_DIR = BASE_DIR / "models"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Standard output artifacts for Phase 1
PREPARED_DATASET_PATH = DATA_PROCESSED_DIR / "activity_dataset.csv"
DATASET_METADATA_PATH = DATA_PROCESSED_DIR / "dataset_metadata.json"
SAMPLE_CSV_PATH = DATA_SAMPLE_DIR / "sample_insider_activities.csv"

# Reproducibility
RANDOM_SEED = 42

# Dataset provenance identifiers
DATASET_SOURCE_CERT = "CERT_INSIDER_THREAT_SUBSET"
DATASET_SOURCE_SYNTHETIC = "SYNTHETIC_DEMONSTRATION"

# Normal enterprise working hours (24-hour clock)
WORK_HOUR_START = 8
WORK_HOUR_END = 19

# Expected daily behavioural schema
IDENTIFIER_COLUMNS = ["employee_id", "date"]
CATEGORICAL_COLUMNS = ["department", "role"]
NUMERIC_FEATURE_COLUMNS = [
    "login_count",
    "after_hours_login_count",
    "weekend_activity_flag",
    "failed_login_attempts",
    "avg_login_hour",
    "session_duration_hours",
    "files_accessed",
    "confidential_files_accessed",
    "file_downloads",
    "usb_connect_count",
    "external_emails_sent",
    "email_attachments_count",
    "data_transferred_mb",
    "http_suspicious_domain_visits",
]
PROVENANCE_COLUMNS = ["dataset_source", "is_synthetic_demo"]
TARGET_COLUMN = "threat_label"
BINARY_TARGET_COLUMN = "is_threat"
CATEGORY_TARGET_COLUMN = "threat_category"

THREAT_LABELS = ["Normal", "Suspicious", "High Risk"]

# Risk score bands (0-100 scale, used in Phase 8 & UI)
RISK_BANDS = [
    (0, 30, "Low Risk"),
    (31, 60, "Medium Risk"),
    (61, 80, "High Risk"),
    (81, 100, "Critical Risk"),
]

# CERT raw dataset expected files
CERT_REQUIRED_FILES = ["logon.csv", "device.csv", "file.csv"]
CERT_OPTIONAL_FILES = ["http.csv", "email.csv", "psychometric.csv", "insiders.csv"]


def ensure_project_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        DATA_SAMPLE_DIR,
        MODELS_DIR,
        NOTEBOOKS_DIR,
        PLOTS_DIR,
        REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
