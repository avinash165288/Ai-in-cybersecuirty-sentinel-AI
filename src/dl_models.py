"""Phase 6: Deep Learning models (Artificial Neural Network & LSTM sequence classifier)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.config import MODELS_DIR, RANDOM_SEED
from src.evaluation import compute_classification_metrics


def _set_tf_seeds() -> None:
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)


def _compute_binary_class_weights(y: np.ndarray) -> dict[int, float]:
    n_total = len(y)
    n_pos = max(1, int((y == 1).sum()))
    n_neg = max(1, int((y == 0).sum()))
    return {
        0: float(n_total / (2.0 * n_neg)),
        1: float(n_total / (2.0 * n_pos)),
    }


def _tune_threshold(y_val: np.ndarray, y_val_prob: np.ndarray) -> float:
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.20, 0.85, 27):
        preds = (y_val_prob >= thresh).astype(int)
        metrics = compute_classification_metrics(y_val, preds, y_val_prob)
        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_thresh = float(thresh)
    return round(best_thresh, 3)


def build_ann_model(input_dim: int) -> keras.Model:
    """Build a tabular Artificial Neural Network (ANN) binary classifier."""
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.30),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.20),
            layers.Dense(16, activation="relu"),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="sentinel_ann",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc")],
    )
    return model


def build_employee_sequences(
    meta_df: pd.DataFrame,
    X_features: np.ndarray,
    seq_len: int = 5,
) -> np.ndarray:
    """Build causal sliding-window sequences of shape (N, seq_len, F) per employee.

    Strict causal ordering: for row i at date t, only that employee's history <= t
    is stacked (left-padded with zeros when history < seq_len), preventing future leakage.
    """
    n_rows, n_feats = X_features.shape
    sequences = np.zeros((n_rows, seq_len, n_feats), dtype=np.float32)

    work = meta_df[["employee_id", "date"]].copy()
    work["_orig_idx"] = np.arange(n_rows)
    work = work.sort_values(["employee_id", "date"])

    for _, grp in work.groupby("employee_id", sort=False):
        idxs = grp["_orig_idx"].to_numpy()
        emp_mat = X_features[idxs]
        for pos, orig_i in enumerate(idxs):
            start = max(0, pos - seq_len + 1)
            window = emp_mat[start : pos + 1]
            sequences[orig_i, seq_len - len(window) :] = window

    return sequences


def build_lstm_model(seq_len: int, n_features: int) -> keras.Model:
    """Build an LSTM sequence classifier over multi-day employee behavioural windows."""
    model = keras.Sequential(
        [
            layers.Input(shape=(seq_len, n_features)),
            layers.LSTM(32, return_sequences=False),
            layers.Dropout(0.25),
            layers.Dense(16, activation="relu"),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="sentinel_lstm",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc")],
    )
    return model


def train_and_evaluate_dl_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_meta: pd.DataFrame,
    X_val: np.ndarray,
    y_val: np.ndarray,
    val_meta: pd.DataFrame,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_meta: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
    epochs: int = 25,
    seq_len: int = 5,
) -> dict[str, dict[str, Any]]:
    """Train and evaluate ANN and LSTM classifiers and save Keras models."""
    _set_tf_seeds()
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    class_weights = _compute_binary_class_weights(y_train)

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    )

    # 1. Artificial Neural Network (ANN)
    ann = build_ann_model(X_train.shape[1])
    ann.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=32,
        class_weight=class_weights,
        callbacks=[early_stop],
        verbose=0,
    )
    ann_val_prob = ann.predict(X_val, verbose=0).ravel()
    ann_thresh = _tune_threshold(y_val, ann_val_prob)
    ann_test_prob = ann.predict(X_test, verbose=0).ravel()
    ann_test_pred = (ann_test_prob >= ann_thresh).astype(int)
    ann_metrics = compute_classification_metrics(y_test, ann_test_pred, ann_test_prob, model_name="ANN (MLP)")
    ann_metrics["decision_threshold"] = ann_thresh
    ann_metrics["score_type"] = "model_probability"
    ann_path = models_dir / "ann_model.keras"
    ann.save(ann_path)

    # 2. Long Short-Term Memory (LSTM)
    X_train_seq = build_employee_sequences(train_meta, X_train, seq_len=seq_len)
    X_val_seq = build_employee_sequences(val_meta, X_val, seq_len=seq_len)
    X_test_seq = build_employee_sequences(test_meta, X_test, seq_len=seq_len)

    lstm = build_lstm_model(seq_len=seq_len, n_features=X_train.shape[1])
    early_stop_lstm = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    )
    lstm.fit(
        X_train_seq,
        y_train,
        validation_data=(X_val_seq, y_val),
        epochs=epochs,
        batch_size=32,
        class_weight=class_weights,
        callbacks=[early_stop_lstm],
        verbose=0,
    )
    lstm_val_prob = lstm.predict(X_val_seq, verbose=0).ravel()
    lstm_thresh = _tune_threshold(y_val, lstm_val_prob)
    lstm_test_prob = lstm.predict(X_test_seq, verbose=0).ravel()
    lstm_test_pred = (lstm_test_prob >= lstm_thresh).astype(int)
    lstm_metrics = compute_classification_metrics(y_test, lstm_test_pred, lstm_test_prob, model_name="LSTM (Sequence)")
    lstm_metrics["decision_threshold"] = lstm_thresh
    lstm_metrics["score_type"] = "model_probability"
    lstm_path = models_dir / "lstm_model.keras"
    lstm.save(lstm_path)

    with open(models_dir / "dl_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "ann_threshold": ann_thresh,
                "lstm_threshold": lstm_thresh,
                "seq_len": seq_len,
            },
            f,
            indent=2,
        )

    return {
        "ANN (MLP)": {
            "model": ann,
            "model_path": str(ann_path),
            "threshold": ann_thresh,
            "y_score": ann_test_prob,
            "y_pred": ann_test_pred,
            "metrics": ann_metrics,
        },
        "LSTM (Sequence)": {
            "model": lstm,
            "model_path": str(lstm_path),
            "threshold": lstm_thresh,
            "seq_len": seq_len,
            "y_score": lstm_test_prob,
            "y_pred": lstm_test_pred,
            "metrics": lstm_metrics,
        },
    }
