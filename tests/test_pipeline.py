"""Tests for preprocessing leakage isolation and deterministic reproducibility."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from churn_ml.config import load_experiment_config
from churn_ml.evaluate import evaluate_models
from churn_ml.pipeline import build_model_pipeline, split_train_test
from churn_ml.validation import load_and_validate_dataset

REPO_CONFIG = Path("configs/experiment.json")
REPO_DATA = Path("data/customer_churn.csv")


def test_preprocessing_has_no_data_leakage_and_handles_unseen_categories() -> None:
    config = load_experiment_config(REPO_CONFIG)
    df, _ = load_and_validate_dataset(REPO_DATA, config)
    x_train, x_test, y_train, _ = split_train_test(df, config)

    # Create a poisoned test copy with an extreme numeric outlier and unseen category.
    x_test_poisoned = x_test.copy()
    x_test_poisoned.iloc[0, x_test_poisoned.columns.get_loc("monthly_charges")] = (
        1_000_000.0
    )
    x_test_poisoned.iloc[0, x_test_poisoned.columns.get_loc("contract_type")] = (
        "Lifetime_VIP_Unseen"
    )

    from sklearn.linear_model import LogisticRegression

    pipe_clean = build_model_pipeline(
        config.numeric_features,
        config.categorical_features,
        LogisticRegression(max_iter=1000, random_state=config.random_seed),
    )
    pipe_clean.fit(x_train, y_train)

    prep = pipe_clean.named_steps["preprocessor"]
    num_pipe = prep.named_transformers_["num"]
    scaler = num_pipe.named_steps["scaler"]
    imputer = num_pipe.named_steps["imputer"]

    # Statistics must match x_train strictly and never include poisoned test values.
    expected_medians = x_train[config.numeric_features].median().to_numpy()
    np.testing.assert_allclose(imputer.statistics_, expected_medians, rtol=1e-6)
    assert float(scaler.mean_[1]) < 200.0

    # Transforming poisoned test set with unseen category must succeed cleanly.
    transformed_test = prep.transform(x_test_poisoned)
    assert transformed_test.shape[0] == len(x_test_poisoned)
    assert np.isfinite(transformed_test).all()

    probs = pipe_clean.predict_proba(x_test_poisoned)
    assert probs.shape == (len(x_test_poisoned), 2)


def test_reproducibility_with_same_random_seed() -> None:
    config = load_experiment_config(REPO_CONFIG)
    df, _ = load_and_validate_dataset(REPO_DATA, config)
    subset = df.head(400).copy()

    res_a = evaluate_models(subset, config)
    res_b = evaluate_models(subset, config)

    assert res_a.best_model_name == res_b.best_model_name
    assert res_a.quality_gate.best_test_roc_auc == res_b.quality_gate.best_test_roc_auc
    for m_a, m_b in zip(res_a.model_metrics, res_b.model_metrics, strict=True):
        assert m_a.model_name == m_b.model_name
        assert m_a.cv_roc_auc_mean == m_b.cv_roc_auc_mean
        assert m_a.test_roc_auc == m_b.test_roc_auc

    _, x_test, _, _ = split_train_test(subset, config)
    probs_a = res_a.best_pipeline.predict_proba(x_test)
    probs_b = res_b.best_pipeline.predict_proba(x_test)
    np.testing.assert_allclose(probs_a, probs_b, atol=1e-12)
