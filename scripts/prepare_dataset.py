"""CLI entry point for Phase 1: Inspect raw CERT files and prepare the dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running directly as `python scripts/prepare_dataset.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import inspect_cert_directory, prepare_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SENTINEL AI Phase 1: CERT Dataset Inspection & Preparation"
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "cert", "synthetic"],
        default="auto",
        help="Dataset mode: 'auto' uses CERT if present, else clearly labelled synthetic demo.",
    )
    parser.add_argument(
        "--max-employees",
        type=int,
        default=200,
        help="Maximum employees to sample when ingesting CERT logs.",
    )
    parser.add_argument(
        "--employees",
        type=int,
        default=120,
        help="Number of synthetic employees when generating synthetic demonstration data.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=45,
        help="Number of days per employee when generating synthetic demonstration data.",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Only inspect data/raw/ for CERT files and print status without writing output.",
    )
    args = parser.parse_args()

    inspection = inspect_cert_directory()
    print("=== CERT Raw Directory Inspection ===")
    print(json.dumps(inspection, indent=2))

    if args.inspect_only:
        return

    df, metadata = prepare_dataset(
        mode=args.mode,
        max_employees=args.max_employees,
        n_synthetic_employees=args.employees,
        n_synthetic_days=args.days,
    )

    print("\n=== Phase 1 Dataset Preparation Summary ===")
    print(f"Dataset Source     : {metadata['dataset_source']}")
    print(f"Synthetic Demo?    : {metadata['is_synthetic_demo']}")
    print(f"Disclaimer         : {metadata['disclaimer']}")
    print(f"Total Daily Rows   : {metadata['total_rows']}")
    print(f"Unique Employees   : {metadata['unique_employees']}")
    print(f"Date Range         : {metadata['date_range']['start']} to {metadata['date_range']['end']}")
    print(f"Class Distribution : {metadata['class_distribution']}")
    print(f"Prepared CSV       : {metadata['prepared_dataset_path']}")
    print(f"Sample CSV         : {metadata['sample_csv_path']}")
    print(f"Metadata JSON      : {PROJECT_ROOT / 'data' / 'processed' / 'dataset_metadata.json'}")
    print("\nFirst 3 rows preview:")
    print(df.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
