"""Cross-validation, held-out test evaluation, model selection, and quality gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from churn_ml.config import ExperimentConfig
from churn_ml.pipeline import (
    build_candidate_estimators,
    build_model_pipeline,
    split_train_test,
)


@dataclass(frozen=True)
class ModelMetrics:
    """Cross-validation and held-out test metrics for a single model."""

    model_name: str
    is_baseline: bool
    cv_roc_auc_mean: float
    cv_roc_auc_std: float
    cv_f1_mean: float
    cv_f1_std: float
    cv_accuracy_mean: float
    cv_roc_auc_folds: list[float]
    test_roc_auc: float
    test_pr_auc: float
    test_f1: float
    test_accuracy: float
    test_precision: float
    test_recall: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize model metrics to a JSON-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class QualityGateResult:
    """Result of checking whether the winning model beats baseline and thresholds."""

    passed: bool
    best_model_name: str
    best_test_roc_auc: float
    dummy_test_roc_auc: float
    margin_over_dummy: float
    p_value_vs_dummy: float
    min_roc_auc_threshold: float
    min_margin_threshold: float
    max_p_value_threshold: float
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize quality gate diagnostics."""
        return asdict(self)


@dataclass(frozen=True)
class FeatureImportanceItem:
    """Permutation importance statistics for one raw input feature."""

    feature: str
    importance_mean: float
    importance_std: float


@dataclass
class EvaluationResult:
    """Complete evaluation bundle used for serialization and HTML reporting."""

    model_metrics: list[ModelMetrics]
    best_model_name: str
    best_pipeline: Pipeline
    quality_gate: QualityGateResult
    roc_curves: dict[str, dict[str, list[float]]]
    best_confusion_matrix: list[list[int]]
    feature_importances: list[FeatureImportanceItem]
    train_rows: int
    test_rows: int


def _paired_significance_vs_dummy(
    candidate_folds: list[float],
    dummy_folds: list[float],
) -> float:
    """Run one-sided paired t-test on CV ROC-AUC fold scores against Dummy."""
    diffs = np.asarray(candidate_folds, dtype=float) - np.asarray(
        dummy_folds, dtype=float
    )
    if np.allclose(diffs, diffs[0]):
        return 0.0 if float(diffs[0]) > 0.0 else 1.0
    _, p_val = stats.ttest_rel(candidate_folds, dummy_folds, alternative="greater")
    if np.isnan(p_val):
        return 1.0
    return float(p_val)


def evaluate_models(
    df: pd.DataFrame,
    config: ExperimentConfig,
) -> EvaluationResult:
    """Run StratifiedKFold CV, fit all models on train, and evaluate on test."""
    x_train, x_test, y_train, y_test = split_train_test(df, config)
    cv = StratifiedKFold(
        n_splits=config.cv_folds,
        shuffle=True,
        random_state=config.random_seed,
    )
    estimators = build_candidate_estimators(config.random_seed)

    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "accuracy": "accuracy",
    }

    all_metrics: list[ModelMetrics] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    roc_curves_data: dict[str, dict[str, list[float]]] = {}
    test_predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for model_name, estimator in estimators.items():
        cv_pipe = build_model_pipeline(
            config.numeric_features,
            config.categorical_features,
            estimator,
        )
        cv_scores = cross_validate(
            cv_pipe,
            x_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=1,
        )

        fitted_pipe = build_model_pipeline(
            config.numeric_features,
            config.categorical_features,
            estimator,
        )
        fitted_pipe.fit(x_train, y_train)
        fitted_pipelines[model_name] = fitted_pipe

        y_prob = np.asarray(fitted_pipe.predict_proba(x_test)[:, 1], dtype=float)
        y_pred = np.asarray(fitted_pipe.predict(x_test), dtype=int)
        test_predictions[model_name] = (y_pred, y_prob)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_curves_data[model_name] = {
            "fpr": [round(float(v), 6) for v in fpr],
            "tpr": [round(float(v), 6) for v in tpr],
        }

        cv_roc_folds = [round(float(v), 6) for v in cv_scores["test_roc_auc"]]
        all_metrics.append(
            ModelMetrics(
                model_name=model_name,
                is_baseline=(model_name == "DummyClassifier"),
                cv_roc_auc_mean=round(float(np.mean(cv_scores["test_roc_auc"])), 6),
                cv_roc_auc_std=round(float(np.std(cv_scores["test_roc_auc"])), 6),
                cv_f1_mean=round(float(np.mean(cv_scores["test_f1"])), 6),
                cv_f1_std=round(float(np.std(cv_scores["test_f1"])), 6),
                cv_accuracy_mean=round(float(np.mean(cv_scores["test_accuracy"])), 6),
                cv_roc_auc_folds=cv_roc_folds,
                test_roc_auc=round(float(roc_auc_score(y_test, y_prob)), 6),
                test_pr_auc=round(float(average_precision_score(y_test, y_prob)), 6),
                test_f1=round(float(f1_score(y_test, y_pred, zero_division=0)), 6),
                test_accuracy=round(float(accuracy_score(y_test, y_pred)), 6),
                test_precision=round(
                    float(precision_score(y_test, y_pred, zero_division=0)), 6
                ),
                test_recall=round(
                    float(recall_score(y_test, y_pred, zero_division=0)), 6
                ),
            )
        )

    candidates = [m for m in all_metrics if not m.is_baseline]
    metric_attr = (
        "cv_roc_auc_mean" if config.primary_metric == "roc_auc" else "cv_f1_mean"
    )
    best_metrics = max(
        candidates,
        key=lambda m: (getattr(m, metric_attr), m.cv_f1_mean, m.model_name),
    )
    dummy_metrics = next(m for m in all_metrics if m.is_baseline)

    p_value = _paired_significance_vs_dummy(
        best_metrics.cv_roc_auc_folds,
        dummy_metrics.cv_roc_auc_folds,
    )
    margin = round(best_metrics.test_roc_auc - dummy_metrics.test_roc_auc, 6)

    reasons: list[str] = []
    if best_metrics.test_roc_auc < config.quality_gate.min_roc_auc:
        reasons.append(
            f"test_roc_auc={best_metrics.test_roc_auc:.4f} < "
            f"min_roc_auc={config.quality_gate.min_roc_auc:.4f}"
        )
    if margin < config.quality_gate.min_margin_over_dummy:
        reasons.append(
            f"margin_over_dummy={margin:.4f} < "
            f"min_margin={config.quality_gate.min_margin_over_dummy:.4f}"
        )
    if p_value > config.quality_gate.max_p_value_vs_dummy:
        reasons.append(
            f"p_value_vs_dummy={p_value:.6f} > "
            f"max_p_value={config.quality_gate.max_p_value_vs_dummy:.6f}"
        )

    gate_result = QualityGateResult(
        passed=len(reasons) == 0,
        best_model_name=best_metrics.model_name,
        best_test_roc_auc=best_metrics.test_roc_auc,
        dummy_test_roc_auc=dummy_metrics.test_roc_auc,
        margin_over_dummy=margin,
        p_value_vs_dummy=round(p_value, 8),
        min_roc_auc_threshold=config.quality_gate.min_roc_auc,
        min_margin_threshold=config.quality_gate.min_margin_over_dummy,
        max_p_value_threshold=config.quality_gate.max_p_value_vs_dummy,
        reasons=reasons,
    )

    best_pipeline = fitted_pipelines[best_metrics.model_name]
    best_y_pred, _ = test_predictions[best_metrics.model_name]
    cm = confusion_matrix(y_test, best_y_pred, labels=[0, 1]).tolist()

    perm = permutation_importance(
        best_pipeline,
        x_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=config.random_seed,
        n_jobs=1,
    )
    importances = [
        FeatureImportanceItem(
            feature=feat,
            importance_mean=round(float(mean_val), 6),
            importance_std=round(float(std_val), 6),
        )
        for feat, mean_val, std_val in zip(
            config.feature_columns,
            perm.importances_mean,
            perm.importances_std,
            strict=True,
        )
    ]
    importances.sort(key=lambda item: item.importance_mean, reverse=True)

    return EvaluationResult(
        model_metrics=all_metrics,
        best_model_name=best_metrics.model_name,
        best_pipeline=best_pipeline,
        quality_gate=gate_result,
        roc_curves=roc_curves_data,
        best_confusion_matrix=cm,
        feature_importances=importances,
        train_rows=int(len(x_train)),
        test_rows=int(len(x_test)),
    )
