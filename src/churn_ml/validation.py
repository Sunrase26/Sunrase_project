"""Input dataset schema, type, target, and missingness validation."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from churn_ml.config import ExperimentConfig


class DataValidationError(ValueError):
    """Raised when the input CSV violates schema or data integrity rules."""


@dataclass(frozen=True)
class ColumnQualitySummary:
    """Summary of data type and missing values for a single column."""

    column: str
    role: str
    dtype: str
    missing_count: int
    missing_pct: float


@dataclass(frozen=True)
class DatasetSummary:
    """Validated dataset metadata and missing-value overview."""

    n_rows: int
    n_columns: int
    target_column: str
    positive_count: int
    negative_count: int
    positive_rate: float
    total_missing_cells: int
    dataset_sha256: str
    columns: list[ColumnQualitySummary]

    def to_dict(self) -> dict[str, Any]:
        """Serialize dataset summary to a JSON-friendly dictionary."""
        return {
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "target_column": self.target_column,
            "positive_count": self.positive_count,
            "negative_count": self.negative_count,
            "positive_rate": round(self.positive_rate, 6),
            "total_missing_cells": self.total_missing_cells,
            "dataset_sha256": self.dataset_sha256,
            "columns": [asdict(col) for col in self.columns],
        }


def compute_file_sha256(file_path: Path) -> str:
    """Calculate hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_numeric_column(df: pd.DataFrame, col: str) -> pd.Series:
    raw = df[col]
    non_null_mask = raw.notna()
    if int(non_null_mask.sum()) == 0:
        raise DataValidationError(
            f"Numeric column '{col}' contains only missing values"
        )

    coerced = pd.to_numeric(raw, errors="coerce")
    bad_mask = non_null_mask & coerced.isna()
    if bool(bad_mask.any()):
        sample = raw[bad_mask].iloc[0]
        raise DataValidationError(
            f"Numeric column '{col}' has {int(bad_mask.sum())} non-numeric "
            f"value(s), e.g. {sample!r}"
        )

    numeric_values = coerced.astype(float)
    if bool(np.isinf(numeric_values.dropna()).any()):
        raise DataValidationError(f"Numeric column '{col}' contains +/-inf values")
    return numeric_values


def _validate_categorical_column(df: pd.DataFrame, col: str) -> pd.Series:
    raw = df[col]
    non_null_mask = raw.notna()
    if int(non_null_mask.sum()) == 0:
        raise DataValidationError(
            f"Categorical column '{col}' contains only missing values"
        )
    cleaned = raw.where(~non_null_mask, raw.astype(str).str.strip())
    empty_str_mask = non_null_mask & (cleaned == "")
    return cleaned.mask(empty_str_mask, np.nan)


def _validate_binary_target(df: pd.DataFrame, target_col: str) -> pd.Series:
    raw = df[target_col]
    missing_count = int(raw.isna().sum())
    if missing_count > 0:
        raise DataValidationError(
            f"Target column '{target_col}' contains {missing_count} missing value(s)"
        )

    coerced = pd.to_numeric(raw, errors="coerce")
    if bool(coerced.isna().any()):
        bad_val = raw[coerced.isna()].iloc[0]
        raise DataValidationError(
            f"Target column '{target_col}' contains non-numeric label: {bad_val!r}"
        )

    if bool(np.isinf(coerced).any()) or not bool(np.all(np.isfinite(coerced))):
        raise DataValidationError(f"Target column '{target_col}' has non-finite values")

    rounded = coerced.round()
    if not bool((coerced == rounded).all()):
        raise DataValidationError(
            f"Target column '{target_col}' must contain integer labels 0 or 1"
        )

    labels = rounded.astype(int)
    unique_labels = set(labels.unique().tolist())
    if not unique_labels.issubset({0, 1}):
        raise DataValidationError(
            f"Target column '{target_col}' must contain only {{0, 1}}, "
            f"found {sorted(unique_labels)}"
        )
    if unique_labels != {0, 1}:
        raise DataValidationError(
            f"Target column '{target_col}' must contain both classes 0 and 1, "
            f"found {sorted(unique_labels)}"
        )
    return labels


def load_and_validate_dataset(
    dataset_path: Path,
    config: ExperimentConfig,
) -> tuple[pd.DataFrame, DatasetSummary]:
    """Load CSV dataset, validate schema/types/target, and summarize missingness."""
    if not dataset_path.is_file():
        raise DataValidationError(f"Dataset file not found: {dataset_path}")

    if dataset_path.stat().st_size == 0:
        raise DataValidationError(f"Dataset file is empty: {dataset_path}")

    try:
        df = pd.read_csv(dataset_path)
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
        OSError,
    ) as exc:
        raise DataValidationError(
            f"Failed to read CSV dataset {dataset_path}: {exc}"
        ) from exc

    if df.empty or len(df) == 0:
        raise DataValidationError(f"Dataset contains 0 data rows: {dataset_path}")

    required_columns = [*config.feature_columns, config.target_column]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise DataValidationError(
            f"Missing required column(s): {', '.join(missing_columns)}"
        )

    validated = df[required_columns].copy()
    for col in config.numeric_features:
        validated[col] = _validate_numeric_column(validated, col)

    for col in config.categorical_features:
        validated[col] = _validate_categorical_column(validated, col)

    validated[config.target_column] = _validate_binary_target(
        validated, config.target_column
    )

    counts = validated[config.target_column].value_counts().to_dict()
    neg_count = int(counts.get(0, 0))
    pos_count = int(counts.get(1, 0))
    min_class_count = min(neg_count, pos_count)

    min_required_per_class = config.cv_folds + 2
    if min_class_count < min_required_per_class:
        raise DataValidationError(
            f"Insufficient samples in minority class ({min_class_count}) for "
            f"stratified split + {config.cv_folds}-fold CV "
            f"(need >= {min_required_per_class} per class)"
        )

    n_rows = int(len(validated))
    column_summaries: list[ColumnQualitySummary] = []
    total_missing = 0
    for col in required_columns:
        if col == config.target_column:
            role = "target"
        elif col in config.numeric_features:
            role = "numeric"
        else:
            role = "categorical"
        missing_count = int(validated[col].isna().sum())
        total_missing += missing_count
        column_summaries.append(
            ColumnQualitySummary(
                column=col,
                role=role,
                dtype=str(validated[col].dtype),
                missing_count=missing_count,
                missing_pct=round(100.0 * missing_count / n_rows, 2),
            )
        )

    summary = DatasetSummary(
        n_rows=n_rows,
        n_columns=len(required_columns),
        target_column=config.target_column,
        positive_count=pos_count,
        negative_count=neg_count,
        positive_rate=pos_count / n_rows,
        total_missing_cells=total_missing,
        dataset_sha256=compute_file_sha256(dataset_path),
        columns=column_summaries,
    )
    return validated, summary
