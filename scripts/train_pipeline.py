"""CLI script to execute Phases 2 through 8 (preprocessing, training, XAI, and risk scoring)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import run_full_training_pipeline  # noqa: E402


def main() -> None:
    print("Starting SENTINEL AI Training & Evaluation Pipeline (Phases 2–8)...")
    summary = run_full_training_pipeline()
    print("\n=== Pipeline Completed ===")
    print(f"Synthetic Demo Data : {summary['is_synthetic_demo']}")
    print(f"Split Strategy      : {summary['split']['strategy']}")
    print(
        f"Split Sizes         : Train={summary['split']['train_rows']}, "
        f"Val={summary['split']['val_rows']}, Test={summary['split']['test_rows']}"
    )
    print(f"Selected Features   : {len(summary['selected_features'])} features")
    print(
        f"Best AI Model       : {summary['best_ai_model']['model']} "
        f"(F1={summary['best_ai_model']['f1_score']}, ROC-AUC={summary['best_ai_model']['roc_auc']})"
    )
    print(
        f"Alerts Scored       : High Risk={summary['high_risk_alerts']}, "
        f"Suspicious={summary['suspicious_alerts']} across {summary['scored_rows']} rows"
    )
    print("\nModel Comparison Table:")
    print(json.dumps(summary["all_model_metrics"], indent=2))


if __name__ == "__main__":
    main()
