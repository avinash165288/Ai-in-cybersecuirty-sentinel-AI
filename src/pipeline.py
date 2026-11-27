"""Unified training and inference pipeline orchestrating Phases 2 through 8."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

from src.anomaly_detection import (
    compute_reconstruction_mse,
    normalize_anomaly_scores,
    train_and_evaluate_autoencoder,
)
from src.config import (
    BINARY_TARGET_COLUMN,
    CATEGORICAL_COLUMNS,
    DATA_PROCESSED_DIR,
    DATASET_METADATA_PATH,
    MODELS_DIR,
    NUMERIC_FEATURE_COLUMNS,
    PLOTS_DIR,
    PREPARED_DATASET_PATH,
    ensure_project_directories,
)
from src.data_loader import load_prepared_dataset
from src.dl_models import train_and_evaluate_dl_models
from src.evaluation import (
    compute_classification_metrics,
    save_comparison_plots,
    save_evaluation_summary,
    select_best_model,
)
from src.explainability import compute_global_shap
from src.feature_selection import (
    engineer_behavioural_features,
    get_all_model_numeric_features,
    save_feature_selection_report,
    select_features,
)
from src.ml_models import train_and_evaluate_ml_models
from src.preprocessing import (
    build_preprocessor,
    clean_dataframe,
    get_feature_names_from_preprocessor,
    run_eda,
    temporal_train_val_test_split,
)
from src.risk_scoring import compute_risk_scores, summarize_employee_risk
from src.rule_engine import apply_rule_engine, get_rule_probabilities

logger = logging.getLogger(__name__)


def run_full_training_pipeline(
    dataset_path: Path = PREPARED_DATASET_PATH,
    models_dir: Path = MODELS_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    plots_dir: Path = PLOTS_DIR,
    top_k_features: int = 16,
    dl_epochs: int = 25,
) -> dict[str, Any]:
    """Execute Phases 2–8 end-to-end on the prepared dataset and persist all artifacts."""
    ensure_project_directories()
    models_dir = Path(models_dir)
    processed_dir = Path(processed_dir)
    plots_dir = Path(plots_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_prepared_dataset(dataset_path)
    is_synthetic = bool(raw_df["is_synthetic_demo"].iloc[0]) if "is_synthetic_demo" in raw_df.columns else True

    # Phase 2: Cleaning, EDA & Leakage-Free Split
    cleaned_df, cleaning_report = clean_dataframe(raw_df)
    eda_report = run_eda(cleaned_df, plots_dir=plots_dir, save_plots=True)
    train_df, val_df, test_df, split_info = temporal_train_val_test_split(cleaned_df)

    # Phase 3: Feature Engineering & Selection (fit strictly on training split)
    train_eng = engineer_behavioural_features(train_df)
    val_eng = engineer_behavioural_features(val_df)
    test_eng = engineer_behavioural_features(test_df)

    all_num_feats = get_all_model_numeric_features()
    input_cols = all_num_feats + CATEGORICAL_COLUMNS

    full_preprocessor = build_preprocessor(all_num_feats, CATEGORICAL_COLUMNS)
    X_train_all = full_preprocessor.fit_transform(train_eng[input_cols])
    X_val_all = full_preprocessor.transform(val_eng[input_cols])
    X_test_all = full_preprocessor.transform(test_eng[input_cols])

    all_feature_names = get_feature_names_from_preprocessor(
        full_preprocessor, all_num_feats, CATEGORICAL_COLUMNS
    )

    y_train = train_eng[BINARY_TARGET_COLUMN].to_numpy(dtype=int)
    y_val = val_eng[BINARY_TARGET_COLUMN].to_numpy(dtype=int)
    y_test = test_eng[BINARY_TARGET_COLUMN].to_numpy(dtype=int)

    selected_features, ranking_df = select_features(
        X_train_all,
        y_train,
        all_feature_names,
        top_k=top_k_features,
        plots_dir=plots_dir,
        save_plot=True,
    )
    save_feature_selection_report(selected_features, ranking_df, output_dir=processed_dir)

    selected_indices = [all_feature_names.index(f) for f in selected_features]
    X_train_sel = X_train_all[:, selected_indices]
    X_val_sel = X_val_all[:, selected_indices]
    X_test_sel = X_test_all[:, selected_indices]

    # Persist preprocessing + feature selection bundle
    joblib.dump(
        {
            "preprocessor": full_preprocessor,
            "input_cols": input_cols,
            "all_feature_names": all_feature_names,
            "selected_features": selected_features,
            "selected_indices": selected_indices,
            "X_train_background": X_train_sel[: min(400, len(X_train_sel))],
        },
        models_dir / "feature_pipeline.joblib",
    )

    # Phase 4: Traditional Rule-Based Detection (evaluated on test split for fair comparison)
    test_with_rules = apply_rule_engine(test_eng)
    rule_test_pred = test_with_rules["rule_prediction"].to_numpy(dtype=int)
    rule_test_score = get_rule_probabilities(test_with_rules)
    rule_metrics = compute_classification_metrics(
        y_test, rule_test_pred, rule_test_score, model_name="Rule-Based Engine"
    )
    rule_metrics["score_type"] = "heuristic_rule_score"

    # Phase 5: Supervised Machine Learning (Random Forest, XGBoost, SVM)
    ml_results = train_and_evaluate_ml_models(
        X_train_sel, y_train, X_val_sel, y_val, X_test_sel, y_test, models_dir=models_dir
    )

    # Phase 6: Deep Learning (ANN, LSTM) + Autoencoder Anomaly Detection
    dl_results = train_and_evaluate_dl_models(
        X_train_sel,
        y_train,
        train_eng,
        X_val_sel,
        y_val,
        val_eng,
        X_test_sel,
        y_test,
        test_eng,
        models_dir=models_dir,
        epochs=dl_epochs,
    )

    ae_result = train_and_evaluate_autoencoder(
        X_train_sel, y_train, X_val_sel, y_val, X_test_sel, y_test, models_dir=models_dir, epochs=dl_epochs
    )

    # Consolidate all evaluation results (Rule-Based + ML + DL + Autoencoder)
    all_outputs: dict[str, dict[str, Any]] = {
        "Rule-Based Engine": {
            "y_score": rule_test_score,
            "y_pred": rule_test_pred,
            "metrics": rule_metrics,
        }
    }
    all_outputs.update(ml_results)
    all_outputs.update(dl_results)
    all_outputs["Autoencoder (Anomaly)"] = ae_result

    metrics_list = [info["metrics"] for info in all_outputs.values()]
    best_ai_model = select_best_model(metrics_list, exclude_names={"Rule-Based Engine"})

    save_comparison_plots(y_test, all_outputs, plots_dir=plots_dir)
    save_evaluation_summary(
        metrics_list=metrics_list,
        best_model=best_ai_model,
        is_synthetic_demo=is_synthetic,
        output_dir=processed_dir,
    )

    # Phase 7: Global SHAP Explainability on best tree model (XGBoost or Random Forest)
    shap_model_name = (
        best_ai_model["model"]
        if best_ai_model["model"] in {"XGBoost", "Random Forest"}
        else "XGBoost"
    )
    shap_tree_model = ml_results[shap_model_name]["model"]
    X_shap_sample = X_test_sel[: min(300, len(X_test_sel))]
    shap_info = compute_global_shap(
        tree_model=shap_tree_model,
        X_sample=X_shap_sample,
        feature_names=selected_features,
        plots_dir=plots_dir,
        processed_dir=processed_dir,
        save_outputs=True,
    )

    # Phase 8: Score the full historical dataset for Dashboard Pages 1, 2, and 6
    scored_full = score_activity_dataframe(cleaned_df, models_dir=models_dir)
    scored_full.to_csv(processed_dir / "scored_activities.csv", index=False)

    emp_summary = summarize_employee_risk(scored_full)
    emp_summary.to_csv(processed_dir / "employee_risk_summary.csv", index=False)

    # Save phase summary report
    pipeline_summary = {
        "is_synthetic_demo": is_synthetic,
        "cleaning": cleaning_report,
        "split": split_info,
        "selected_features": selected_features,
        "best_ai_model": best_ai_model,
        "shap_model_used": shap_model_name,
        "all_model_metrics": metrics_list,
        "scored_rows": int(len(scored_full)),
        "high_risk_alerts": int((scored_full["predicted_status"] == "High Risk").sum()),
        "suspicious_alerts": int((scored_full["predicted_status"] == "Suspicious").sum()),
    }
    with open(processed_dir / "pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(pipeline_summary, f, indent=2)

    return pipeline_summary


def load_inference_bundle(models_dir: Path = MODELS_DIR, processed_dir: Path = DATA_PROCESSED_DIR) -> dict[str, Any]:
    """Load saved feature pipeline, best supervised model, and Autoencoder for scoring."""
    models_dir = Path(models_dir)
    processed_dir = Path(processed_dir)

    feat_bundle = joblib.load(models_dir / "feature_pipeline.joblib")

    # Determine primary supervised model (prefer XGBoost or best calibrated ML model)
    eval_path = processed_dir / "model_evaluation_summary.json"
    best_name = "XGBoost"
    if eval_path.exists():
        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
        candidate = eval_data.get("best_model", {}).get("model", "XGBoost")
        if candidate in {"Random Forest", "XGBoost", "SVM (RBF)"}:
            best_name = candidate

    model_file_map = {
        "Random Forest": models_dir / "rf_model.joblib",
        "XGBoost": models_dir / "xgb_model.joblib",
        "SVM (RBF)": models_dir / "svm_model.joblib",
    }
    sup_bundle = joblib.load(model_file_map.get(best_name, models_dir / "xgb_model.joblib"))

    ae_model = keras.models.load_model(models_dir / "autoencoder_model.keras")
    ae_meta = json.loads((models_dir / "autoencoder_meta.json").read_text(encoding="utf-8"))

    return {
        "feature_bundle": feat_bundle,
        "supervised_bundle": sup_bundle,
        "primary_model_name": best_name,
        "autoencoder": ae_model,
        "autoencoder_meta": ae_meta,
    }


def validate_uploaded_activity_csv(df: pd.DataFrame) -> tuple[bool, str]:
    """Validate an uploaded CSV file before running inference."""
    if df is None or df.empty:
        return False, "Uploaded CSV is empty."

    required_min = ["employee_id", "date", "login_count", "files_accessed", "file_downloads", "data_transferred_mb"]
    missing = [c for c in required_min if c not in df.columns]
    if missing:
        return (
            False,
            f"Missing required behavioural columns: {', '.join(missing)}. "
            f"Use data/sample/sample_insider_activities.csv as a template.",
        )
    return True, "Valid activity CSV schema."


def score_activity_dataframe(
    df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
) -> pd.DataFrame:
    """Score any raw or uploaded activity DataFrame using Rules + Best Supervised Model + Autoencoder."""
    bundle = load_inference_bundle(models_dir=models_dir, processed_dir=processed_dir)
    feat_bundle = bundle["feature_bundle"]
    sup_model = bundle["supervised_bundle"]["model"]
    ae_model = bundle["autoencoder"]
    ae_meta = bundle["autoencoder_meta"]

    work = df.copy()
    # Gracefully fill any optional missing columns from uploaded CSVs
    if "department" not in work.columns:
        work["department"] = "General"
    if "role" not in work.columns:
        work["role"] = "Employee"
    for col in NUMERIC_FEATURE_COLUMNS:
        if col not in work.columns:
            work[col] = 0.0

    work_clean, _ = clean_dataframe(work)
    work_eng = engineer_behavioural_features(work_clean)
    work_rules = apply_rule_engine(work_eng)

    X_all = feat_bundle["preprocessor"].transform(work_eng[feat_bundle["input_cols"]])
    X_sel = X_all[:, feat_bundle["selected_indices"]]

    calibrated_probs = sup_model.predict_proba(X_sel)[:, 1]
    mse = compute_reconstruction_mse(ae_model, X_sel)
    anomaly_scores = normalize_anomaly_scores(
        mse, ae_meta["baseline_p95"], ae_meta["max_scale"]
    )

    scored = compute_risk_scores(
        df_with_rules=work_rules,
        calibrated_probabilities=calibrated_probs,
        anomaly_scores=anomaly_scores,
        reconstruction_mse=mse,
    )
    scored["scoring_model_used"] = bundle["primary_model_name"]
    return scored
