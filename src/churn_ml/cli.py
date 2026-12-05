"""CLI entry point for validating data/config and running the ML benchmark."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import joblib

from churn_ml.config import ConfigValidationError, load_experiment_config
from churn_ml.evaluate import evaluate_models
from churn_ml.report import build_metrics_payload, write_html_report
from churn_ml.validation import DataValidationError, load_and_validate_dataset


def _resolve_git_commit(explicit_commit: str | None) -> str:
    if explicit_commit and explicit_commit.strip():
        return explicit_commit.strip()
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode == 0 and completed.stdout.strip():
        return completed.stdout.strip()
    return "unknown"


def _cmd_validate(args: argparse.Namespace) -> int:
    try:
        config = load_experiment_config(
            args.config,
            dataset_path_override=args.data,
        )
        _, summary = load_and_validate_dataset(config.dataset_path, config)
    except (ConfigValidationError, DataValidationError) as exc:
        print(f"[VALIDATION ERROR] {exc}", file=sys.stderr)
        return 1

    print("[VALIDATION OK]")
    print(f"  config: {args.config}")
    print(f"  dataset: {config.dataset_path} (sha256={summary.dataset_sha256[:12]}...)")
    print(
        f"  rows={summary.n_rows}, cols={summary.n_columns}, "
        f"positive_rate={summary.positive_rate:.3f}, "
        f"missing_cells={summary.total_missing_cells}"
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        config = load_experiment_config(
            args.config,
            dataset_path_override=args.data,
            cv_folds_override=args.cv_folds,
            test_size_override=args.test_size,
        )
        df, summary = load_and_validate_dataset(config.dataset_path, config)
    except (ConfigValidationError, DataValidationError) as exc:
        print(f"[INPUT ERROR] {exc}", file=sys.stderr)
        return 1

    result = evaluate_models(df, config)
    metadata = {
        "git_commit": _resolve_git_commit(args.git_commit),
        "run_timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_sha256": summary.dataset_sha256,
        "dataset_path": config.dataset_path.as_posix(),
        "cv_folds": config.cv_folds,
        "test_size": config.test_size,
        "random_seed": config.random_seed,
        "primary_metric": config.primary_metric,
    }

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    report_path = output_dir / "report.html"
    model_path = output_dir / "best_model.joblib"

    payload = build_metrics_payload(config, summary, result, metadata)
    metrics_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_html_report(report_path, config, summary, result, metadata)
    joblib.dump(result.best_pipeline, model_path)

    print("Model comparison results:")
    for m in result.model_metrics:
        tag = " [BEST]" if m.model_name == result.best_model_name else ""
        print(
            f"  - {m.model_name}{tag}: "
            f"cv_roc_auc={m.cv_roc_auc_mean:.4f}+/-{m.cv_roc_auc_std:.4f}, "
            f"test_roc_auc={m.test_roc_auc:.4f}, test_f1={m.test_f1:.4f}"
        )

    gate = result.quality_gate
    status = "PASS" if gate.passed else "FAIL"
    print(
        f"Quality Gate: {status} "
        f"(best={gate.best_model_name}, test_roc_auc={gate.best_test_roc_auc:.4f}, "
        f"margin_vs_dummy={gate.margin_over_dummy:.4f}, "
        f"p_value={gate.p_value_vs_dummy:.2e})"
    )
    print(f"Outputs written to: {output_dir}")

    if not gate.passed:
        print(
            f"[QUALITY GATE FAILED] {'; '.join(gate.reasons)}",
            file=sys.stderr,
        )
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="churn-ml",
        description="Reproducible tabular ML model evaluation pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_p = subparsers.add_parser(
        "validate",
        help="Validate dataset and experiment configuration",
    )
    validate_p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiment.json"),
    )
    validate_p.add_argument("--data", type=Path, default=None)

    run_p = subparsers.add_parser(
        "run",
        help="Run cross-validation, model comparison, and report generation",
    )
    run_p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiment.json"),
    )
    run_p.add_argument("--data", type=Path, default=None)
    run_p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    run_p.add_argument("--cv-folds", type=int, default=None)
    run_p.add_argument("--test-size", type=float, default=None)
    run_p.add_argument("--git-commit", type=str, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "validate":
        return _cmd_validate(args)
    if args.command == "run":
        return _cmd_run(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
