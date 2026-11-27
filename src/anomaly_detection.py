"""Phase 6: Autoencoder-based unsupervised anomaly detection.

Important distinction:
An Autoencoder outputs reconstruction error (an uncalibrated anomaly score), NOT a
calibrated posterior probability. This module exposes raw reconstruction MSE and
normalized anomaly scores `[0, 1]` explicitly labelled as anomaly scores.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.config import MODELS_DIR, RANDOM_SEED
from src.evaluation import compute_classification_metrics


def build_autoencoder(input_dim: int) -> keras.Model:
    """Build a symmetric dense Autoencoder for normal behavioural reconstruction."""
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(16, activation="relu"),
            layers.Dense(6, activation="relu", name="bottleneck"),
            layers.Dense(16, activation="relu"),
            layers.Dense(input_dim, activation="linear"),
        ],
        name="sentinel_autoencoder",
    )
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return model


def compute_reconstruction_mse(model: keras.Model, X: np.ndarray) -> np.ndarray:
    """Compute per-sample reconstruction Mean Squared Error (MSE)."""
    reconstructed = model.predict(X, verbose=0)
    return np.mean(np.square(X - reconstructed), axis=1)


def normalize_anomaly_scores(mse: np.ndarray, baseline_p95: float, max_scale: float) -> np.ndarray:
    """Map reconstruction MSE to a bounded [0, 1] uncalibrated anomaly score."""
    denom = max(1e-6, max_scale - 0.0)
    # Smoothly map MSE relative to normal p95 and max observed validation error
    ratio = mse / max(1e-6, baseline_p95 * 1.5)
    clipped = np.clip(ratio / max(1.0, denom / max(1e-6, baseline_p95 * 1.5)), 0.0, 1.0)
    # Use a gentle squashing curve centered near baseline_p95
    score = 1.0 - np.exp(-0.7 * (mse / max(1e-6, baseline_p95)))
    return np.clip(np.maximum(score, clipped * 0.5), 0.0, 1.0)


def train_and_evaluate_autoencoder(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    models_dir: Path = MODELS_DIR,
    epochs: int = 30,
) -> dict[str, Any]:
    """Train Autoencoder exclusively on Normal (y == 0) training records."""
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    X_train_normal = X_train[y_train == 0]
    if len(X_train_normal) == 0:
        X_train_normal = X_train

    X_val_normal = X_val[y_val == 0]
    if len(X_val_normal) == 0:
        X_val_normal = X_val

    ae = build_autoencoder(X_train.shape[1])
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    )
    ae.fit(
        X_train_normal,
        X_train_normal,
        validation_data=(X_val_normal, X_val_normal),
        epochs=epochs,
        batch_size=32,
        callbacks=[early_stop],
        verbose=0,
    )

    train_normal_mse = compute_reconstruction_mse(ae, X_train_normal)
    baseline_p95 = float(np.percentile(train_normal_mse, 95))

    # Tune MSE threshold on validation split (containing both Normal and Threat)
    val_mse = compute_reconstruction_mse(ae, X_val)
    best_mse_thresh = baseline_p95
    best_val_f1 = -1.0
    for q in np.linspace(80, 99, 20):
        cand_thresh = float(np.percentile(train_normal_mse, q))
        cand_pred = (val_mse >= cand_thresh).astype(int)
        m = compute_classification_metrics(y_val, cand_pred, val_mse)
        if m["f1_score"] > best_val_f1:
            best_val_f1 = m["f1_score"]
            best_mse_thresh = cand_thresh

    test_mse = compute_reconstruction_mse(ae, X_test)
    max_scale = float(max(np.max(val_mse), baseline_p95 * 2.0))
    test_anomaly_score = normalize_anomaly_scores(test_mse, baseline_p95, max_scale)
    test_pred = (test_mse >= best_mse_thresh).astype(int)

    metrics = compute_classification_metrics(
        y_test,
        test_pred,
        test_anomaly_score,
        model_name="Autoencoder (Anomaly)",
    )
    metrics["mse_threshold"] = round(best_mse_thresh, 5)
    metrics["baseline_normal_p95_mse"] = round(baseline_p95, 5)
    metrics["score_type"] = "uncalibrated_anomaly_score"

    ae_path = models_dir / "autoencoder_model.keras"
    ae.save(ae_path)
    with open(models_dir / "autoencoder_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "mse_threshold": best_mse_thresh,
                "baseline_p95": baseline_p95,
                "max_scale": max_scale,
            },
            f,
            indent=2,
        )

    return {
        "model": ae,
        "model_path": str(ae_path),
        "mse_threshold": best_mse_thresh,
        "baseline_p95": baseline_p95,
        "max_scale": max_scale,
        "y_score": test_anomaly_score,
        "raw_mse": test_mse,
        "y_pred": test_pred,
        "metrics": metrics,
    }
