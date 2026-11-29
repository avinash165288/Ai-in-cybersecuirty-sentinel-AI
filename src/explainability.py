"""Phase 7: Explainable AI (SHAP for global/local feature importance & LIME for local alerts)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import matplotlib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import DATA_PROCESSED_DIR, PLOTS_DIR, RANDOM_SEED, ensure_project_directories  # noqa: E402


def compute_global_shap(
    tree_model: Any,
    X_sample: np.ndarray,
    feature_names: list[str],
    plots_dir: Path = PLOTS_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Compute global SHAP values using TreeExplainer and save summary/bar plots."""
    ensure_project_directories()
    X_df = pd.DataFrame(X_sample, columns=feature_names)

    explainer = _make_tree_explainer(tree_model)
    shap_values = explainer.shap_values(X_df)

    # Handle binary/multiclass return shapes across SHAP versions & RF/XGBoost
    if isinstance(shap_values, list):
        shap_arr = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0])
    else:
        shap_arr = np.asarray(shap_values)
        if shap_arr.ndim == 3:
            shap_arr = shap_arr[:, :, 1]

    mean_abs_shap = np.mean(np.abs(shap_arr), axis=0)
    importance_df = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": np.round(mean_abs_shap, 5)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    saved_plots: list[str] = []
    if save_outputs:
        plots_dir = Path(plots_dir)
        processed_dir = Path(processed_dir)
        plots_dir.mkdir(parents=True, exist_ok=True)
        processed_dir.mkdir(parents=True, exist_ok=True)

        plt.style.use("dark_background")

        # 1. SHAP Beeswarm Summary Plot
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_arr, X_df, max_display=14, show=False)
        plt.title("Global SHAP Feature Impact on Insider Threat Prediction", fontsize=12, fontweight="bold")
        plt.tight_layout()
        summary_path = plots_dir / "shap_summary.png"
        plt.savefig(summary_path, dpi=150, bbox_inches="tight")
        plt.close()
        saved_plots.append(str(summary_path))

        # 2. SHAP Mean |SHAP| Bar Chart
        top_imp = importance_df.head(14).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        ax.barh(top_imp["feature"], top_imp["mean_abs_shap"], color="#38BDF8", edgecolor="#0F172A")
        ax.set_xlabel("Mean |SHAP value| (Average Impact on Model Output)")
        ax.set_title("Global Feature Importance via SHAP", fontsize=12, fontweight="bold")
        plt.tight_layout()
        bar_path = plots_dir / "shap_bar_importance.png"
        fig.savefig(bar_path, dpi=150)
        plt.close(fig)
        saved_plots.append(str(bar_path))

        with open(processed_dir / "shap_global_importance.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "features": importance_df.to_dict(orient="records"),
                    "saved_plots": saved_plots,
                },
                f,
                indent=2,
            )

    return {
        "shap_values": shap_arr,
        "importance_df": importance_df,
        "saved_plots": saved_plots,
    }


def explain_instance_shap(
    tree_model: Any,
    X_instance: np.ndarray,
    feature_names: list[str],
    top_n: int = 8,
    background_data: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute per-feature SHAP contributions for a single employee activity row."""
    row_2d = np.asarray(X_instance, dtype=float).reshape(1, -1)
    X_df = pd.DataFrame(row_2d, columns=feature_names)
    try:
        explainer = _make_tree_explainer(tree_model)
        shap_values = explainer.shap_values(X_df)
    except ValueError:
        if background_data is None:
            raise
        # SHAP's XGBoost parser in older releases cannot read XGBoost 3's
        # vector-valued base_score. KernelExplainer avoids that parser while
        # still explaining predictions from the same fitted classifier.
        background = np.asarray(background_data, dtype=float)
        if len(background) > 100:
            background = background[np.linspace(0, len(background) - 1, 100, dtype=int)]
        explainer = shap.KernelExplainer(tree_model.predict_proba, background)
        shap_values = explainer.shap_values(row_2d)

    if isinstance(shap_values, list):
        vals = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0]).ravel()
    else:
        arr = np.asarray(shap_values)
        vals = arr[0, :, 1] if arr.ndim == 3 else arr[0]

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "shap_contribution": np.round(vals, 5),
            "abs_impact": np.round(np.abs(vals), 5),
            "direction": ["Increases Risk" if v > 0 else "Reduces Risk" for v in vals],
        }
    ).sort_values("abs_impact", ascending=False)
    return df.head(top_n).reset_index(drop=True)


def _make_tree_explainer(tree_model: Any) -> shap.TreeExplainer:
    """Build a TreeExplainer, normalizing XGBoost 3.x vector base scores for SHAP.

    XGBoost 3 serializes even a single base score as a one-element vector (for
    example ``[4.9999928E-1]``). SHAP releases that expect a scalar reject that
    representation while loading the model. Normalize only a temporary copy
    of the serialized booster; the saved model used for predictions is untouched.
    """
    get_booster = getattr(tree_model, "get_booster", None)
    if callable(get_booster):
        import xgboost as xgb

        booster = get_booster()
        model_json = json.loads(booster.save_raw(raw_format="json"))
        params = model_json.get("learner", {}).get("learner_model_param", {})
        base_score = params.get("base_score")
        if isinstance(base_score, str) and base_score.startswith("[") and base_score.endswith("]"):
            values = json.loads(base_score)
            if len(values) == 1:
                params["base_score"] = format(float(values[0]), ".17g")
                normalized_booster = xgb.Booster()
                normalized_booster.load_model(bytearray(json.dumps(model_json).encode("utf-8")))
                return shap.TreeExplainer(normalized_booster)

    return shap.TreeExplainer(tree_model)


def create_lime_explainer(
    X_train: np.ndarray,
    feature_names: list[str],
) -> LimeTabularExplainer:
    """Create a LIME Tabular explainer bound to the training feature distribution."""
    return LimeTabularExplainer(
        training_data=np.asarray(X_train, dtype=float),
        feature_names=feature_names,
        class_names=["Normal", "Threat"],
        mode="classification",
        discretize_continuous=True,
        random_state=RANDOM_SEED,
    )


def explain_instance_lime(
    lime_explainer: LimeTabularExplainer,
    predict_proba_fn: Callable[[np.ndarray], np.ndarray],
    X_instance: np.ndarray,
    num_features: int = 8,
) -> dict[str, Any]:
    """Generate a local LIME explanation and human-readable reasons for one activity row."""
    row_1d = np.asarray(X_instance, dtype=float).ravel()
    exp = lime_explainer.explain_instance(
        data_row=row_1d,
        predict_fn=predict_proba_fn,
        num_features=num_features,
    )
    local_list = exp.as_list()
    probs = predict_proba_fn(row_1d.reshape(1, -1))[0]

    contributions = [
        {
            "condition": str(cond),
            "weight": round(float(weight), 5),
            "impact": "Increases Threat Likelihood" if weight > 0 else "Supports Normal Activity",
        }
        for cond, weight in local_list
    ]

    risk_drivers = [c["condition"] for c in contributions if c["weight"] > 0][:3]
    summary_reason = (
        "Flagged primarily due to: " + "; ".join(risk_drivers)
        if risk_drivers
        else "No strong anomalous feature conditions detected by LIME."
    )

    return {
        "threat_probability": round(float(probs[1]), 4),
        "normal_probability": round(float(probs[0]), 4),
        "contributions": contributions,
        "summary_reason": summary_reason,
    }
