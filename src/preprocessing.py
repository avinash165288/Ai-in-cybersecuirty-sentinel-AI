"""Phase 2: Data preprocessing, EDA, class imbalance analysis, and leakage-free splitting."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from src.config import (  # noqa: E402
    BINARY_TARGET_COLUMN,
    CATEGORICAL_COLUMNS,
    DATA_PROCESSED_DIR,
    MODELS_DIR,
    NUMERIC_FEATURE_COLUMNS,
    PLOTS_DIR,
    RANDOM_SEED,
    TARGET_COLUMN,
    ensure_project_directories,
)

logger = logging.getLogger(__name__)


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove duplicate rows and handle missing values safely before splitting.

    Note: Statistical imputation (medians/modes) is deferred to the scikit-learn
    ColumnTransformer fit exclusively on the training split to avoid data leakage.
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)
    missing_before = {col: int(cleaned[col].isna().sum()) for col in cleaned.columns if cleaned[col].isna().any()}

    # Drop exact duplicate rows and duplicate (employee_id, date) keys
    cleaned = cleaned.drop_duplicates()
    if {"employee_id", "date"}.issubset(cleaned.columns):
        cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        cleaned = cleaned.dropna(subset=["employee_id", "date"])
        cleaned = cleaned.drop_duplicates(subset=["employee_id", "date"], keep="last")
        cleaned = cleaned.sort_values(["date", "employee_id"]).reset_index(drop=True)

    # Coerce numeric columns cleanly
    for col in NUMERIC_FEATURE_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    for col in CATEGORICAL_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna("Unknown").astype(str)

    report = {
        "initial_rows": int(initial_rows),
        "rows_after_dedup": int(len(cleaned)),
        "duplicates_removed": int(initial_rows - len(cleaned)),
        "missing_values_detected": missing_before,
    }
    return cleaned, report


def temporal_train_val_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Perform a chronological (time-aware) train/validation/test split to prevent leakage.

    If a strict chronological split fails to include at least 2 positive threat rows in
    every split, falls back cleanly to a stratified employee-grouped split.
    """
    ordered = df.sort_values(["date", "employee_id"]).reset_index(drop=True)
    unique_dates = sorted(ordered["date"].unique())

    n_dates = len(unique_dates)
    train_end_idx = max(1, int(n_dates * train_ratio))
    val_end_idx = max(train_end_idx + 1, int(n_dates * (train_ratio + val_ratio)))

    train_dates = set(unique_dates[:train_end_idx])
    val_dates = set(unique_dates[train_end_idx:val_end_idx])
    test_dates = set(unique_dates[val_end_idx:])

    train_df = ordered[ordered["date"].isin(train_dates)].copy()
    val_df = ordered[ordered["date"].isin(val_dates)].copy()
    test_df = ordered[ordered["date"].isin(test_dates)].copy()

    split_strategy = "chronological_temporal_split"
    min_positives = min(
        int(train_df[BINARY_TARGET_COLUMN].sum()),
        int(val_df[BINARY_TARGET_COLUMN].sum()),
        int(test_df[BINARY_TARGET_COLUMN].sum()),
    )

    if min_positives < 2 or len(val_df) == 0 or len(test_df) == 0:
        # Stratified employee-level fallback ensures zero employee overlap across splits
        from sklearn.model_selection import StratifiedShuffleSplit

        emp_targets = ordered.groupby("employee_id")[BINARY_TARGET_COLUMN].max()
        emp_ids = emp_targets.index.to_numpy()
        emp_y = emp_targets.to_numpy()

        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=1.0 - train_ratio, random_state=RANDOM_SEED)
        train_idx, temp_idx = next(sss1.split(emp_ids, emp_y))
        train_emps = set(emp_ids[train_idx])
        temp_emps = emp_ids[temp_idx]
        temp_y = emp_y[temp_idx]

        rel_test = (1.0 - train_ratio - val_ratio) / max(1e-6, (1.0 - train_ratio))
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=RANDOM_SEED)
        val_sub_idx, test_sub_idx = next(sss2.split(temp_emps, temp_y))
        val_emps = set(temp_emps[val_sub_idx])
        test_emps = set(temp_emps[test_sub_idx])

        train_df = ordered[ordered["employee_id"].isin(train_emps)].copy()
        val_df = ordered[ordered["employee_id"].isin(val_emps)].copy()
        test_df = ordered[ordered["employee_id"].isin(test_emps)].copy()
        split_strategy = "stratified_employee_grouped_split"

    split_info = {
        "strategy": split_strategy,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_positives": int(train_df[BINARY_TARGET_COLUMN].sum()),
        "val_positives": int(val_df[BINARY_TARGET_COLUMN].sum()),
        "test_positives": int(test_df[BINARY_TARGET_COLUMN].sum()),
        "train_date_range": [str(train_df["date"].min()), str(train_df["date"].max())],
        "val_date_range": [str(val_df["date"].min()), str(val_df["date"].max())],
        "test_date_range": [str(test_df["date"].min()), str(test_df["date"].max())],
    }
    return train_df, val_df, test_df, split_info


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Create a scikit-learn preprocessing pipeline (imputation, scaling, one-hot encoding)."""
    categorical_features = categorical_features or []

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", numeric_pipeline, numeric_features),
    ]

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_feature_names_from_preprocessor(
    preprocessor: ColumnTransformer,
    numeric_features: list[str],
    categorical_features: list[str] | None = None,
) -> list[str]:
    """Extract clean transformed feature names from a fitted ColumnTransformer."""
    names = list(numeric_features)
    if categorical_features and "cat" in preprocessor.named_transformers_:
        ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        cat_names = list(ohe.get_feature_names_out(categorical_features))
        names.extend(cat_names)
    return names


def run_eda(
    df: pd.DataFrame,
    plots_dir: Path = PLOTS_DIR,
    save_plots: bool = True,
) -> dict[str, Any]:
    """Perform Exploratory Data Analysis, class imbalance analysis, and feature correlation."""
    ensure_project_directories()
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    available_num = [c for c in NUMERIC_FEATURE_COLUMNS if c in df.columns]
    summary_stats = df[available_num].describe().round(3).to_dict()

    # Class imbalance analysis
    class_counts = df[TARGET_COLUMN].value_counts().to_dict() if TARGET_COLUMN in df.columns else {}
    binary_counts = (
        df[BINARY_TARGET_COLUMN].value_counts().to_dict()
        if BINARY_TARGET_COLUMN in df.columns
        else {}
    )
    total = max(1, len(df))
    normal_cnt = int(binary_counts.get(0, 0))
    threat_cnt = int(binary_counts.get(1, 0))
    imbalance_ratio = round(normal_cnt / max(1, threat_cnt), 2)

    # Feature correlation with binary threat target
    corr_cols = available_num + ([BINARY_TARGET_COLUMN] if BINARY_TARGET_COLUMN in df.columns else [])
    corr_matrix = df[corr_cols].corr(numeric_only=True).fillna(0.0)
    target_correlations = {}
    if BINARY_TARGET_COLUMN in corr_matrix.columns:
        target_corr_series = (
            corr_matrix[BINARY_TARGET_COLUMN]
            .drop(labels=[BINARY_TARGET_COLUMN], errors="ignore")
            .sort_values(key=lambda s: s.abs(), ascending=False)
        )
        target_correlations = {str(k): round(float(v), 4) for k, v in target_corr_series.items()}

    saved_plots: list[str] = []
    if save_plots:
        plt.style.use("dark_background")

        # 1. Class Imbalance Plot
        fig, ax = plt.subplots(figsize=(8, 4.5))
        labels = list(class_counts.keys())
        values = list(class_counts.values())
        colors = ["#00D4AA", "#FFB020", "#FF4B5C"][: len(labels)]
        bars = ax.bar(labels, values, color=colors, edgecolor="#1E293B", linewidth=1.2)
        ax.set_title("Class Imbalance Distribution (Daily Behavioural Records)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Number of Records")
        for bar, val in zip(bars, values):
            pct = (val / total) * 100.0
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + total * 0.01,
                f"{val}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        plt.tight_layout()
        p1 = plots_dir / "eda_class_imbalance.png"
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        saved_plots.append(str(p1))

        # 2. Correlation Heatmap
        fig, ax = plt.subplots(figsize=(11, 8.5))
        sns.heatmap(
            corr_matrix,
            cmap="coolwarm",
            center=0,
            annot=False,
            linewidths=0.4,
            ax=ax,
        )
        ax.set_title("Behavioural Feature Correlation Matrix", fontsize=13, fontweight="bold")
        plt.tight_layout()
        p2 = plots_dir / "eda_correlation_heatmap.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        saved_plots.append(str(p2))

        # 3. Key Feature Distributions by Threat Status
        key_cols = [
            c
            for c in [
                "after_hours_login_count",
                "confidential_files_accessed",
                "file_downloads",
                "data_transferred_mb",
            ]
            if c in df.columns
        ]
        if key_cols and BINARY_TARGET_COLUMN in df.columns:
            fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
            for ax_i, col in zip(axes.flat, key_cols):
                normal_vals = df.loc[df[BINARY_TARGET_COLUMN] == 0, col]
                threat_vals = df.loc[df[BINARY_TARGET_COLUMN] == 1, col]
                ax_i.hist(normal_vals, bins=25, alpha=0.65, label="Normal", color="#00D4AA", density=True)
                ax_i.hist(threat_vals, bins=25, alpha=0.65, label="Threat", color="#FF4B5C", density=True)
                ax_i.set_title(col.replace("_", " ").title(), fontsize=10, fontweight="bold")
                ax_i.legend(fontsize=8)
            plt.suptitle("Normal vs. Threat Behavioural Feature Distributions", fontsize=13, fontweight="bold")
            plt.tight_layout()
            p3 = plots_dir / "eda_feature_distributions.png"
            fig.savefig(p3, dpi=150)
            plt.close(fig)
            saved_plots.append(str(p3))

    eda_report = {
        "total_records": int(len(df)),
        "unique_employees": int(df["employee_id"].nunique()) if "employee_id" in df.columns else 0,
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "binary_class_counts": {str(k): int(v) for k, v in binary_counts.items()},
        "imbalance_ratio_normal_to_threat": imbalance_ratio,
        "threat_percentage": round((threat_cnt / total) * 100.0, 2),
        "target_correlations": target_correlations,
        "summary_statistics": summary_stats,
        "saved_plots": saved_plots,
    }
    return eda_report


def run_phase2_preprocessing(
    df: pd.DataFrame,
    processed_dir: Path = DATA_PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    plots_dir: Path = PLOTS_DIR,
) -> dict[str, Any]:
    """Execute full Phase 2 pipeline: clean, run EDA, split, and save preprocessing artifacts."""
    ensure_project_directories()
    cleaned_df, cleaning_report = clean_dataframe(df)
    eda_report = run_eda(cleaned_df, plots_dir=plots_dir, save_plots=True)
    train_df, val_df, test_df, split_info = temporal_train_val_test_split(cleaned_df)

    # Save leakage-free raw splits for downstream phases
    processed_dir = Path(processed_dir)
    models_dir = Path(models_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(processed_dir / "train_raw.csv", index=False)
    val_df.to_csv(processed_dir / "val_raw.csv", index=False)
    test_df.to_csv(processed_dir / "test_raw.csv", index=False)

    # Fit baseline preprocessor strictly on training split
    preprocessor = build_preprocessor(NUMERIC_FEATURE_COLUMNS, CATEGORICAL_COLUMNS)
    preprocessor.fit(train_df[NUMERIC_FEATURE_COLUMNS + CATEGORICAL_COLUMNS])
    joblib.dump(preprocessor, models_dir / "base_preprocessor.joblib")

    report = {
        "cleaning": cleaning_report,
        "eda": eda_report,
        "split": split_info,
    }
    with open(processed_dir / "eda_and_split_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
