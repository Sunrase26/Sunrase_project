"""Tests for experiment config and CSV dataset validation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from churn_ml.config import ConfigValidationError, load_experiment_config
from churn_ml.validation import DataValidationError, load_and_validate_dataset

REPO_CONFIG = Path("configs/experiment.json")
REPO_DATA = Path("data/customer_churn.csv")


def test_repo_config_and_dataset_are_valid() -> None:
    config = load_experiment_config(REPO_CONFIG)
    df, summary = load_and_validate_dataset(REPO_DATA, config)

    assert 800 <= summary.n_rows <= 1500
    assert len(df) == summary.n_rows
    assert summary.positive_count > 0
    assert summary.negative_count > 0
    assert summary.total_missing_cells > 0
    assert len(summary.dataset_sha256) == 64


def test_empty_file_and_header_only_csv_fail(tmp_path: Path) -> None:
    config = load_experiment_config(REPO_CONFIG)

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(DataValidationError, match="empty"):
        load_and_validate_dataset(empty_csv, config)

    header_only = tmp_path / "header_only.csv"
    cols = [*config.feature_columns, config.target_column]
    header_only.write_text(",".join(cols) + "\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="0 data rows"):
        load_and_validate_dataset(header_only, config)


def test_missing_file_and_non_numeric_value_fail(tmp_path: Path) -> None:
    config = load_experiment_config(REPO_CONFIG)

    with pytest.raises(DataValidationError, match="not found"):
        load_and_validate_dataset(tmp_path / "missing.csv", config)

    sample = pd.read_csv(REPO_DATA).head(40).copy()
    sample["monthly_charges"] = sample["monthly_charges"].astype(object)
    sample.loc[0, "monthly_charges"] = "not_a_number"
    bad_csv = tmp_path / "bad_numeric.csv"
    sample.to_csv(bad_csv, index=False)

    with pytest.raises(DataValidationError, match="non-numeric"):
        load_and_validate_dataset(bad_csv, config)


def test_missing_required_columns_fails(tmp_path: Path) -> None:
    config = load_experiment_config(REPO_CONFIG)
    sample = pd.read_csv(REPO_DATA).head(40).drop(columns=["tenure_months"])
    bad_csv = tmp_path / "missing_col.csv"
    sample.to_csv(bad_csv, index=False)

    with pytest.raises(DataValidationError, match="tenure_months"):
        load_and_validate_dataset(bad_csv, config)


def test_invalid_target_values_fail(tmp_path: Path) -> None:
    config = load_experiment_config(REPO_CONFIG)

    single_class = pd.read_csv(REPO_DATA).head(40).copy()
    single_class[config.target_column] = 0
    single_csv = tmp_path / "single_class.csv"
    single_class.to_csv(single_csv, index=False)
    with pytest.raises(DataValidationError, match="both classes"):
        load_and_validate_dataset(single_csv, config)

    bad_label = pd.read_csv(REPO_DATA).head(40).copy()
    bad_label.loc[0, config.target_column] = 2
    bad_label_csv = tmp_path / "bad_label.csv"
    bad_label.to_csv(bad_label_csv, index=False)
    with pytest.raises(DataValidationError, match="only \\{0, 1\\}"):
        load_and_validate_dataset(bad_label_csv, config)


def test_invalid_experiment_config_fails(tmp_path: Path) -> None:
    raw = json.loads(REPO_CONFIG.read_text(encoding="utf-8"))
    raw["test_size"] = 0.95
    bad_cfg = tmp_path / "bad_cfg.json"
    bad_cfg.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ConfigValidationError, match="test_size"):
        load_experiment_config(bad_cfg)
