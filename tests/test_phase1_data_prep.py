"""Unit tests for Phase 1: Project structure, CERT inspection, and dataset preparation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    BINARY_TARGET_COLUMN,
    CATEGORICAL_COLUMNS,
    CATEGORY_TARGET_COLUMN,
    DATASET_SOURCE_CERT,
    DATASET_SOURCE_SYNTHETIC,
    IDENTIFIER_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    TARGET_COLUMN,
    THREAT_LABELS,
)
from src.data_loader import (  # noqa: E402
    generate_synthetic_demo_dataset,
    inspect_cert_directory,
    load_cert_subset,
    prepare_dataset,
)


def test_inspect_missing_cert_directory(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_raw"
    empty_dir.mkdir()
    result = inspect_cert_directory(empty_dir)
    assert result["exists"] is True
    assert result["ready_for_cert_ingestion"] is False
    assert result["answers_file"] is None


def test_synthetic_demo_dataset_schema_and_provenance() -> None:
    df = generate_synthetic_demo_dataset(n_employees=30, n_days=20, random_state=42)

    expected_cols = (
        IDENTIFIER_COLUMNS
        + CATEGORICAL_COLUMNS
        + NUMERIC_FEATURE_COLUMNS
        + ["dataset_source", "is_synthetic_demo", TARGET_COLUMN, BINARY_TARGET_COLUMN, CATEGORY_TARGET_COLUMN]
    )
    assert list(df.columns) == expected_cols
    assert not df.empty
    assert df["is_synthetic_demo"].all()
    assert (df["dataset_source"] == DATASET_SOURCE_SYNTHETIC).all()
    assert df.duplicated(subset=["employee_id", "date"]).sum() == 0
    assert set(df[TARGET_COLUMN].unique()).issubset(set(THREAT_LABELS))
    assert df[BINARY_TARGET_COLUMN].isin([0, 1]).all()
    # Ensure both normal and threat classes exist for downstream modelling
    assert (df[BINARY_TARGET_COLUMN] == 0).sum() > 0
    assert (df[BINARY_TARGET_COLUMN] == 1).sum() > 0


def test_prepare_dataset_auto_fallback_writes_artifacts(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_csv = tmp_path / "processed" / "activity.csv"
    out_meta = tmp_path / "processed" / "metadata.json"
    out_sample = tmp_path / "sample" / "sample.csv"

    df, metadata = prepare_dataset(
        mode="auto",
        raw_dir=raw_dir,
        output_path=out_csv,
        metadata_path=out_meta,
        sample_path=out_sample,
        n_synthetic_employees=25,
        n_synthetic_days=20,
    )

    assert out_csv.exists()
    assert out_meta.exists()
    assert out_sample.exists()
    assert metadata["is_synthetic_demo"] is True
    assert metadata["dataset_source"] == DATASET_SOURCE_SYNTHETIC
    assert metadata["total_rows"] == len(df)
    loaded_meta = json.loads(out_meta.read_text(encoding="utf-8"))
    assert loaded_meta["unique_employees"] == 25


def test_cert_ingestion_on_mini_cert_fixture(tmp_path: Path) -> None:
    raw_dir = tmp_path / "cert_raw"
    (raw_dir / "answers").mkdir(parents=True)
    (raw_dir / "LDAP").mkdir(parents=True)

    pd.DataFrame(
        [
            {"id": "L1", "date": "01/10/2025 08:55:00", "user": "ACM001", "pc": "PC-1", "activity": "Logon"},
            {"id": "L2", "date": "01/10/2025 17:30:00", "user": "ACM001", "pc": "PC-1", "activity": "Logoff"},
            {"id": "L3", "date": "01/11/2025 23:15:00", "user": "BAD002", "pc": "PC-2", "activity": "Logon"},
        ]
    ).to_csv(raw_dir / "logon.csv", index=False)

    pd.DataFrame(
        [
            {"id": "D1", "date": "01/11/2025 23:20:00", "user": "BAD002", "pc": "PC-2", "activity": "Connect"},
        ]
    ).to_csv(raw_dir / "device.csv", index=False)

    pd.DataFrame(
        [
            {"id": "F1", "date": "01/11/2025 23:25:00", "user": "BAD002", "pc": "PC-2", "filename": "salary_confidential.xlsx", "activity": "Copy"},
        ]
    ).to_csv(raw_dir / "file.csv", index=False)

    pd.DataFrame(
        [
            {"user_id": "ACM001", "department": "Finance", "role": "Analyst"},
            {"user_id": "BAD002", "department": "IT", "role": "SysAdmin"},
        ]
    ).to_csv(raw_dir / "LDAP" / "2025-01.csv", index=False)

    pd.DataFrame(
        [
            {"scenario": 1, "details": "usb exfil", "user": "BAD002", "start": "2025-01-11", "end": "2025-01-11"},
        ]
    ).to_csv(raw_dir / "answers" / "insiders.csv", index=False)

    df = load_cert_subset(raw_dir=raw_dir, max_employees=10)
    assert len(df) == 2
    assert not df["is_synthetic_demo"].any()
    assert (df["dataset_source"] == DATASET_SOURCE_CERT).all()

    bad_row = df[df["employee_id"] == "BAD002"].iloc[0]
    good_row = df[df["employee_id"] == "ACM001"].iloc[0]
    assert bad_row["threat_label"] == "High Risk"
    assert bad_row["usb_connect_count"] == 1
    assert bad_row["confidential_files_accessed"] == 1
    assert good_row["threat_label"] == "Normal"


def test_cert_mode_raises_if_missing(tmp_path: Path) -> None:
    empty_dir = tmp_path / "missing_cert"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        load_cert_subset(raw_dir=empty_dir)
