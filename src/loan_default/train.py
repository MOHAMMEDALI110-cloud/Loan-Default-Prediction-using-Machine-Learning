"""Model training entry point."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from loan_default.data_utils import load_dataset, train_test_split_dataset


NUMERIC_FEATURES = ["age", "income", "loan_amount", "credit_score"]


def build_pipeline() -> Pipeline:
    """Create the model pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), NUMERIC_FEATURES)],
        remainder="drop",
    )
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def train_model(data_path: Path, model_path: Path) -> None:
    """Train the model and save it to disk."""
    dataset = load_dataset(data_path)
    x_train, x_test, y_train, y_test = train_test_split_dataset(dataset)

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)
    report = classification_report(y_test, y_pred)
    print("Model evaluation report:\n")
    print(report)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"Model saved to {model_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train loan default model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/sample_loans.csv"),
        help="Path to CSV dataset.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/loan_default_model.joblib"),
        help="Path to save trained model.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(args.data, args.model)
