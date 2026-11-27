"""End-to-end tests for Phases 2 through 9 of SENTINEL AI."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import generate_synthetic_demo_dataset  # noqa: E402
from src.feature_selection import engineer_behavioural_features, select_features  # noqa: E402
from src.pipeline import (  # noqa: E402
    run_full_training_pipeline,
    score_activity_dataframe,
    validate_uploaded_activity_csv,
)
from src.preprocessing import (  # noqa: E402
    build_preprocessor,
    clean_dataframe,
    get_feature_names_from_preprocessor,
    temporal_train_val_test_split,
)
from src.risk_scoring import map_risk_level  # noqa: E402
from src.rule_engine import apply_rule_engine  # noqa: E402


def test_rule_engine_and_risk_bands() -> None:
    df = pd.DataFrame(
        [
            {
                "employee_id": "EMP_A",
                "date": "2025-01-10",
                "after_hours_login_count": 0,
                "avg_login_hour": 9.5,
                "file_downloads": 3,
                "data_transferred_mb": 10.0,
                "failed_login_attempts": 0,
                "confidential_files_accessed": 0,
                "usb_connect_count": 0,
            },
            {
                "employee_id": "EMP_B",
                "date": "2025-01-10",
                "after_hours_login_count": 3,
                "avg_login_hour": 23.1,
                "file_downloads": 50,
                "data_transferred_mb": 400.0,
                "failed_login_attempts": 5,
                "confidential_files_accessed": 20,
                "usb_connect_count": 3,
            },
        ]
    )
    ruled = apply_rule_engine(df)
    assert ruled.loc[0, "rule_prediction"] == 0
    assert ruled.loc[1, "rule_prediction"] == 1
    assert ruled.loc[1, "rule_severity"] == "High Risk"
    assert map_risk_level(15) == "Low Risk"
    assert map_risk_level(45) == "Medium Risk"
    assert map_risk_level(70) == "High Risk"
    assert map_risk_level(92) == "Critical Risk"


def test_preprocessing_and_feature_selection_no_leakage() -> None:
    df = generate_synthetic_demo_dataset(n_employees=40, n_days=25, random_state=42)
    cleaned, _ = clean_dataframe(df)
    train_df, val_df, test_df, split_info = temporal_train_val_test_split(cleaned)
    assert split_info["train_positives"] >= 2
    assert split_info["val_positives"] >= 2
    assert split_info["test_positives"] >= 2

    train_eng = engineer_behavioural_features(train_df)
    num_cols = ["login_count", "after_hours_login_count", "after_hours_ratio", "exfil_risk_composite"]
    prep = build_preprocessor(num_cols, ["department"])
    X_tr = prep.fit_transform(train_eng[num_cols + ["department"]])
    names = get_feature_names_from_preprocessor(prep, num_cols, ["department"])
    selected, ranking = select_features(
        X_tr, train_eng["is_threat"].to_numpy(), names, top_k=5, save_plot=False
    )
    assert len(selected) == 5
    assert "consensus_score" in ranking.columns


def test_csv_validation_rejects_bad_schema() -> None:
    bad_df = pd.DataFrame([{"foo": 1, "bar": 2}])
    ok, msg = validate_uploaded_activity_csv(bad_df)
    assert not ok
    assert "Missing required" in msg


def test_end_to_end_pipeline_training_and_inference(tmp_path: Path) -> None:
    df = generate_synthetic_demo_dataset(n_employees=45, n_days=30, random_state=42)
    ds_path = tmp_path / "activity.csv"
    df.to_csv(ds_path, index=False)

    models_dir = tmp_path / "models"
    proc_dir = tmp_path / "processed"
    plots_dir = tmp_path / "plots"

    summary = run_full_training_pipeline(
        dataset_path=ds_path,
        models_dir=models_dir,
        processed_dir=proc_dir,
        plots_dir=plots_dir,
        top_k_features=12,
        dl_epochs=4,
    )

    assert len(summary["all_model_metrics"]) == 7
    assert (models_dir / "rf_model.joblib").exists()
    assert (models_dir / "xgb_model.joblib").exists()
    assert (models_dir / "svm_model.joblib").exists()
    assert (models_dir / "ann_model.keras").exists()
    assert (models_dir / "lstm_model.keras").exists()
    assert (models_dir / "autoencoder_model.keras").exists()
    assert (plots_dir / "shap_summary.png").exists()
    assert (plots_dir / "model_roc_comparison.png").exists()

    # Verify scoring works on uploaded subset
    scored = score_activity_dataframe(df.head(20), models_dir=models_dir, processed_dir=proc_dir)
    assert len(scored) == 20
    assert "risk_score" in scored.columns
    assert "calibrated_threat_probability" in scored.columns
    assert "autoencoder_anomaly_score" in scored.columns
    assert scored["risk_score"].between(0, 100).all()
