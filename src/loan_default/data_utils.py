"""Data loading and preprocessing utilities."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Dataset:
    features: pd.DataFrame
    target: pd.Series


def load_dataset(csv_path: str | Path, target_column: str = "default") -> Dataset:
    """Load dataset from CSV and split into features/target."""
    data = pd.read_csv(csv_path)
    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")
    features = data.drop(columns=[target_column])
    target = data[target_column]
    return Dataset(features=features, target=target)


def train_test_split_dataset(
    dataset: Dataset,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split dataset into train/test partitions."""
    return train_test_split(
        dataset.features,
        dataset.target,
        test_size=test_size,
        random_state=random_state,
        stratify=dataset.target,
    )
