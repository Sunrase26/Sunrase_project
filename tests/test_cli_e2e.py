"""End-to-end CLI tests writing all temporary artifacts strictly into tmp_path."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from churn_ml.cli import main

REPO_CONFIG = Path("configs/experiment.json")
REPO_DATA = Path("data/customer_churn.csv")


def test_cli_run_e2e_on_slice_in_tmp_path(tmp_path: Path) -> None:
    slice_df = pd.read_csv(REPO_DATA).head(320)
    slice_csv = tmp_path / "churn_slice.csv"
    slice_df.to_csv(slice_csv, index=False)

    cfg_payload = json.loads(REPO_CONFIG.read_text(encoding="utf-8"))
    cfg_payload["dataset_path"] = str(slice_csv)
    cfg_path = tmp_path / "experiment.json"
    cfg_path.write_text(json.dumps(cfg_payload), encoding="utf-8")

    out_dir = tmp_path / "outputs"
    exit_code = main(
        [
            "run",
            "--config",
            str(cfg_path),
            "--output-dir",
            str(out_dir),
            "--cv-folds",
            "3",
            "--test-size",
            "0.25",
            "--git-commit",
            "testsha123456",
        ]
    )
    assert exit_code == 0

    metrics_file = out_dir / "metrics.json"
    report_file = out_dir / "report.html"
    model_file = out_dir / "best_model.joblib"

    assert metrics_file.is_file() and metrics_file.stat().st_size > 0
    assert report_file.is_file() and report_file.stat().st_size > 0
    assert model_file.is_file() and model_file.stat().st_size > 0

    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert metrics["metadata"]["git_commit"] == "testsha123456"
    assert metrics["metadata"]["cv_folds"] == 3
    assert metrics["metadata"]["test_size"] == 0.25
    assert len(metrics["metadata"]["dataset_sha256"]) == 64
    assert metrics["quality_gate"]["passed"] is True
    assert len(metrics["models"]) == 4

    report_html = report_file.read_text(encoding="utf-8")
    assert "testsha123456" in report_html
    assert report_html.count("data:image/png;base64,") >= 3
    assert "Model Comparison Metrics" in report_html
    assert "Data Quality" in report_html

    loaded_pipeline = joblib.load(model_file)
    feature_cols = [
        *cfg_payload["numeric_features"],
        *cfg_payload["categorical_features"],
    ]
    sample_probs = loaded_pipeline.predict_proba(slice_df[feature_cols].head(5))
    assert sample_probs.shape == (5, 2)
    assert ((sample_probs >= 0.0) & (sample_probs <= 1.0)).all()


def test_cli_validate_fails_cleanly_on_bad_csv(tmp_path: Path) -> None:
    bad_csv = tmp_path / "empty.csv"
    bad_csv.write_text("", encoding="utf-8")

    exit_code = main(
        [
            "validate",
            "--config",
            str(REPO_CONFIG),
            "--data",
            str(bad_csv),
        ]
    )
    assert exit_code == 1
