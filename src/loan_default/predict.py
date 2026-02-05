"""Run predictions using a trained model."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd


def predict(model_path: Path, input_path: Path, output_path: Path | None = None) -> pd.DataFrame:
    """Generate predictions from a model and input CSV."""
    model = joblib.load(model_path)
    input_data = pd.read_csv(input_path)
    predictions = model.predict(input_data)
    probabilities = model.predict_proba(input_data)[:, 1]

    results = input_data.copy()
    results["default_prediction"] = predictions
    results["default_probability"] = probabilities

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_path, index=False)
        print(f"Predictions saved to {output_path}")
    else:
        print(results)

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict loan default probability.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/loan_default_model.joblib"),
        help="Path to trained model.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/sample_loans.csv"),
        help="Path to input CSV (features only or with target column).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save predictions CSV.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predict(args.model, args.input, args.output)
