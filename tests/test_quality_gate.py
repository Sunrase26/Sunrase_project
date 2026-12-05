"""Domain ML tests verifying superiority over DummyClassifier and quality gate."""

from __future__ import annotations

import json
from pathlib import Path

from churn_ml.config import load_experiment_config
from churn_ml.evaluate import evaluate_models
from churn_ml.validation import load_and_validate_dataset

REPO_CONFIG = Path("configs/experiment.json")
REPO_DATA = Path("data/customer_churn.csv")


def test_best_model_beats_dummy_and_passes_quality_gate() -> None:
    config = load_experiment_config(REPO_CONFIG)
    df, _ = load_and_validate_dataset(REPO_DATA, config)
    result = evaluate_models(df, config)

    model_names = {m.model_name for m in result.model_metrics}
    assert model_names == {
        "DummyClassifier",
        "LogisticRegression",
        "RandomForestClassifier",
        "HistGradientBoostingClassifier",
    }

    dummy = next(m for m in result.model_metrics if m.model_name == "DummyClassifier")
    assert abs(dummy.test_roc_auc - 0.5) < 1e-6

    assert result.best_model_name != "DummyClassifier"
    assert result.quality_gate.passed is True
    assert result.quality_gate.best_test_roc_auc >= config.quality_gate.min_roc_auc
    assert (
        result.quality_gate.margin_over_dummy
        >= config.quality_gate.min_margin_over_dummy
    )
    assert (
        result.quality_gate.p_value_vs_dummy <= config.quality_gate.max_p_value_vs_dummy
    )


def test_quality_gate_fails_when_threshold_not_met(tmp_path: Path) -> None:
    raw = json.loads(REPO_CONFIG.read_text(encoding="utf-8"))
    raw["quality_gate"]["min_roc_auc"] = 0.999
    strict_cfg_path = tmp_path / "strict.json"
    strict_cfg_path.write_text(json.dumps(raw), encoding="utf-8")

    config = load_experiment_config(strict_cfg_path)
    df, _ = load_and_validate_dataset(REPO_DATA, config)
    result = evaluate_models(df, config)

    assert result.quality_gate.passed is False
    assert any("min_roc_auc" in reason for reason in result.quality_gate.reasons)
