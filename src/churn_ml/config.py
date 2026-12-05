"""Configuration loading and schema validation for ML experiments."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class ConfigValidationError(ValueError):
    """Raised when experiment configuration is missing or invalid."""


@dataclass(frozen=True)
class QualityGateConfig:
    """Minimum quality thresholds required for model acceptance."""

    min_roc_auc: float
    min_margin_over_dummy: float
    max_p_value_vs_dummy: float


@dataclass(frozen=True)
class ExperimentConfig:
    """Validated parameters controlling dataset loading, CV, and gating."""

    dataset_path: Path
    target_column: str
    numeric_features: list[str]
    categorical_features: list[str]
    test_size: float
    cv_folds: int
    random_seed: int
    primary_metric: str
    quality_gate: QualityGateConfig

    @property
    def feature_columns(self) -> list[str]:
        """Return ordered list of all model input features."""
        return [*self.numeric_features, *self.categorical_features]

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-friendly dictionary."""
        raw = asdict(self)
        raw["dataset_path"] = self.dataset_path.as_posix()
        return raw


def _require_non_empty_str(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigValidationError(f"Config field '{key}' must be a non-empty string")
    return value.strip()


def _require_str_list(payload: dict[str, Any], key: str) -> list[str]:
    value = payload.get(key)
    if not isinstance(value, list) or not value:
        raise ConfigValidationError(
            f"Config field '{key}' must be a non-empty list of strings"
        )
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ConfigValidationError(
                f"Config field '{key}' contains an invalid column name: {item!r}"
            )
        cleaned.append(item.strip())
    if len(set(cleaned)) != len(cleaned):
        raise ConfigValidationError(f"Config field '{key}' contains duplicate entries")
    return cleaned


def _require_number(payload: dict[str, Any], key: str) -> float:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigValidationError(f"Config field '{key}' must be a numeric value")
    return float(value)


def _require_int(payload: dict[str, Any], key: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigValidationError(f"Config field '{key}' must be an integer")
    return value


def load_experiment_config(
    config_path: Path,
    *,
    dataset_path_override: Path | None = None,
    cv_folds_override: int | None = None,
    test_size_override: float | None = None,
) -> ExperimentConfig:
    """Load and validate an experiment JSON configuration file."""
    if not config_path.is_file():
        raise ConfigValidationError(f"Configuration file not found: {config_path}")

    try:
        raw_text = config_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigValidationError(
            f"Failed to parse JSON config {config_path}: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise ConfigValidationError("Experiment config root must be a JSON object")

    dataset_path = (
        dataset_path_override
        if dataset_path_override is not None
        else Path(_require_non_empty_str(payload, "dataset_path"))
    )
    target_column = _require_non_empty_str(payload, "target_column")
    numeric_features = _require_str_list(payload, "numeric_features")
    categorical_features = _require_str_list(payload, "categorical_features")

    overlap = set(numeric_features).intersection(categorical_features)
    if overlap:
        raise ConfigValidationError(
            f"Features cannot be both numeric and categorical: {sorted(overlap)}"
        )
    if target_column in numeric_features or target_column in categorical_features:
        raise ConfigValidationError(
            f"Target column '{target_column}' must not appear in feature lists"
        )

    test_size = (
        float(test_size_override)
        if test_size_override is not None
        else _require_number(payload, "test_size")
    )
    if not (0.05 <= test_size <= 0.5):
        raise ConfigValidationError(
            f"test_size must be between 0.05 and 0.5, got {test_size}"
        )

    cv_folds = (
        cv_folds_override
        if cv_folds_override is not None
        else _require_int(payload, "cv_folds")
    )
    if isinstance(cv_folds, bool) or not (2 <= cv_folds <= 20):
        raise ConfigValidationError(
            f"cv_folds must be an integer between 2 and 20, got {cv_folds}"
        )

    random_seed = _require_int(payload, "random_seed")
    if random_seed < 0:
        raise ConfigValidationError(
            f"random_seed must be non-negative, got {random_seed}"
        )

    primary_metric = _require_non_empty_str(payload, "primary_metric")
    if primary_metric not in {"roc_auc", "f1"}:
        raise ConfigValidationError(
            f"primary_metric must be 'roc_auc' or 'f1', got '{primary_metric}'"
        )

    gate_raw = payload.get("quality_gate")
    if not isinstance(gate_raw, dict):
        raise ConfigValidationError("Config field 'quality_gate' must be an object")

    min_roc_auc = _require_number(gate_raw, "min_roc_auc")
    min_margin = _require_number(gate_raw, "min_margin_over_dummy")
    max_p_value = _require_number(gate_raw, "max_p_value_vs_dummy")

    if not (0.5 < min_roc_auc <= 1.0):
        raise ConfigValidationError(
            f"quality_gate.min_roc_auc must be in (0.5, 1.0], got {min_roc_auc}"
        )
    if not (0.0 <= min_margin <= 0.5):
        raise ConfigValidationError(
            f"quality_gate.min_margin_over_dummy must be in [0.0, 0.5], got {min_margin}"
        )
    if not (0.0 < max_p_value <= 1.0):
        raise ConfigValidationError(
            f"quality_gate.max_p_value_vs_dummy must be in (0.0, 1.0], got {max_p_value}"
        )

    return ExperimentConfig(
        dataset_path=dataset_path,
        target_column=target_column,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        test_size=test_size,
        cv_folds=cv_folds,
        random_seed=random_seed,
        primary_metric=primary_metric,
        quality_gate=QualityGateConfig(
            min_roc_auc=min_roc_auc,
            min_margin_over_dummy=min_margin,
            max_p_value_vs_dummy=max_p_value,
        ),
    )
