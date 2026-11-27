"""Phase 5: Supervised Machine Learning models (Random Forest, XGBoost, SVM)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import MODELS_DIR, RANDOM_SEED
from src.evaluation import compute_classification_metrics

logger = logging.getLogger(__name__)


def _tune_threshold_on_validation(y_val: np.ndarray, y_val_prob: np.ndarray) -> float:
    """Select probability decision threshold on validation split maximizing F1-score."""
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.20, 0.80, 25):
        preds = (y_val_prob >= thresh).astype(int)
        metrics = compute_classification_metrics(y_val, preds, y_val_prob, model_name="tune")
        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_thresh = float(thresh)
    return round(best_thresh, 3)


def train_and_evaluate_ml_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    models_dir: Path = MODELS_DIR,
) -> dict[str, dict[str, Any]]:
    """Train Random Forest, XGBoost, and SVM with class-imbalance handling and tuning."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    n_neg = max(1, int((y_train == 0).sum()))
    n_pos = max(1, int((y_train == 1).sum()))
    pos_weight = round(n_neg / n_pos, 3)

    # 1. Random Forest (grid-search light tuning on validation F1)
    best_rf = None
    best_rf_val_f1 = -1.0
    for n_est, depth in [(150, 10), (250, 14)]:
        candidate = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=depth,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        candidate.fit(X_train, y_train)
        val_prob = candidate.predict_proba(X_val)[:, 1]
        val_metrics = compute_classification_metrics(y_val, (val_prob >= 0.5).astype(int), val_prob)
        if val_metrics["f1_score"] >= best_rf_val_f1:
            best_rf_val_f1 = val_metrics["f1_score"]
            best_rf = candidate

    # 2. XGBoost (with scale_pos_weight from training split)
    best_xgb = None
    best_xgb_val_f1 = -1.0
    for max_d, lr in [(4, 0.08), (6, 0.05)]:
        candidate = XGBClassifier(
            n_estimators=220,
            max_depth=max_d,
            learning_rate=lr,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        candidate.fit(X_train, y_train)
        val_prob = candidate.predict_proba(X_val)[:, 1]
        val_metrics = compute_classification_metrics(y_val, (val_prob >= 0.5).astype(int), val_prob)
        if val_metrics["f1_score"] >= best_xgb_val_f1:
            best_xgb_val_f1 = val_metrics["f1_score"]
            best_xgb = candidate

    # 3. Support Vector Machine (RBF kernel + Platt probability calibration)
    base_svm = SVC(
        C=1.5,
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=RANDOM_SEED,
    )
    calibrated_svm = CalibratedClassifierCV(base_svm, cv=3, method="sigmoid")
    calibrated_svm.fit(X_train, y_train)

    trained_specs = [
        ("Random Forest", best_rf, models_dir / "rf_model.joblib"),
        ("XGBoost", best_xgb, models_dir / "xgb_model.joblib"),
        ("SVM (RBF)", calibrated_svm, models_dir / "svm_model.joblib"),
    ]

    results: dict[str, dict[str, Any]] = {}
    for name, model, save_path in trained_specs:
        val_prob = model.predict_proba(X_val)[:, 1]
        opt_thresh = _tune_threshold_on_validation(y_val, val_prob)

        test_prob = model.predict_proba(X_test)[:, 1]
        test_pred = (test_prob >= opt_thresh).astype(int)
        metrics = compute_classification_metrics(y_test, test_pred, test_prob, model_name=name)
        metrics["decision_threshold"] = opt_thresh
        metrics["score_type"] = "calibrated_probability"

        joblib.dump({"model": model, "threshold": opt_thresh, "name": name}, save_path)

        results[name] = {
            "model": model,
            "model_path": str(save_path),
            "threshold": opt_thresh,
            "y_score": test_prob,
            "y_pred": test_pred,
            "metrics": metrics,
        }

    return results
