"""Phases 5 & 6: Unified model evaluation metrics, comparison plots, and best-model selection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import DATA_PROCESSED_DIR, PLOTS_DIR, ensure_project_directories  # noqa: E402


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
    model_name: str = "Model",
) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix, FPR, and FNR."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)

    roc_auc = None
    if y_score is not None and len(np.unique(y_true)) > 1:
        try:
            roc_auc = round(float(roc_auc_score(y_true, y_score)), 4)
        except Exception:
            roc_auc = None

    return {
        "model": model_name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": roc_auc,
        "false_positive_rate": round(float(fpr), 4),
        "false_negative_rate": round(float(fnr), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def save_comparison_plots(
    y_true: np.ndarray,
    model_outputs: dict[str, dict[str, Any]],
    plots_dir: Path = PLOTS_DIR,
) -> list[str]:
    """Generate and save ROC curve comparison, metric bar chart, and confusion matrices."""
    ensure_project_directories()
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    saved: list[str] = []

    # 1. ROC Curves
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for name, info in model_outputs.items():
        y_score = info.get("y_score")
        if y_score is not None and len(np.unique(y_true)) > 1:
            fpr_arr, tpr_arr, _ = roc_curve(y_true, y_score)
            auc_val = info["metrics"].get("roc_auc")
            label = f"{name} (AUC = {auc_val:.3f})" if auc_val is not None else name
            ax.plot(fpr_arr, tpr_arr, linewidth=2.0, label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curve Comparison Across Detection Engines", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    roc_path = plots_dir / "model_roc_comparison.png"
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)
    saved.append(str(roc_path))

    # 2. Confusion Matrices Grid
    n_models = len(model_outputs)
    cols = min(3, max(1, n_models))
    rows = int(np.ceil(n_models / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.8 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, (name, info) in enumerate(model_outputs.items()):
        cm_dict = info["metrics"]["confusion_matrix"]
        cm_mat = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        ax = axes_flat[idx]
        im = ax.imshow(cm_mat, cmap="Blues")
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Normal", "Threat"], fontsize=8)
        ax.set_yticklabels(["Normal", "Threat"], fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm_mat[r, c]), ha="center", va="center", color="white", fontweight="bold")
    for extra_idx in range(n_models, len(axes_flat)):
        axes_flat[extra_idx].axis("off")
    plt.suptitle("Confusion Matrices (Test Split)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    cm_path = plots_dir / "model_confusion_matrices.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    saved.append(str(cm_path))

    return saved


def select_best_model(metrics_list: list[dict[str, Any]], exclude_names: set[str] | None = None) -> dict[str, Any]:
    """Identify the best-performing AI model using F1-score, then ROC-AUC as tie-breaker."""
    exclude_names = exclude_names or set()
    candidates = [m for m in metrics_list if m["model"] not in exclude_names]
    if not candidates:
        candidates = metrics_list
    best = max(
        candidates,
        key=lambda m: (m.get("f1_score", 0.0), m.get("roc_auc") or 0.0, m.get("recall", 0.0)),
    )
    return best


def save_evaluation_summary(
    metrics_list: list[dict[str, Any]],
    best_model: dict[str, Any],
    is_synthetic_demo: bool,
    output_dir: Path = DATA_PROCESSED_DIR,
) -> Path:
    """Persist all model comparison metrics and the best-performing model identifier to JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "model_evaluation_summary.json"
    payload = {
        "is_synthetic_demo": bool(is_synthetic_demo),
        "best_model": best_model,
        "models": metrics_list,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return summary_path
