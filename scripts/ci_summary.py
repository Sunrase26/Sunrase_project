"""Verify generated Project CI outputs and render GitHub Step Summary."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib

REQUIRED_OUTPUTS = ("report.html", "metrics.json", "best_model.joblib")


def build_markdown_summary(payload: dict) -> str:
    """Format metrics.json payload into a Markdown summary table."""
    meta = payload["metadata"]
    gate = payload["quality_gate"]
    split = payload["split_summary"]
    status = "PASS" if gate["passed"] else "FAIL"

    lines = [
        "## Customer Churn ML Benchmark — Project CI Summary",
        "",
        "### Run Metadata & Provenance",
        f"- **Git Commit:** `{meta['git_commit']}`",
        f"- **Timestamp (UTC):** `{meta['run_timestamp_utc']}`",
        f"- **Dataset:** `{meta['dataset_path']}` (SHA-256: `{meta['dataset_sha256']}`)",
        (
            f"- **Parameters:** `cv_folds={meta['cv_folds']}`, "
            f"`test_size={meta['test_size']}`, `random_seed={meta['random_seed']}`, "
            f"`primary_metric={meta['primary_metric']}`"
        ),
        (
            f"- **Split Rows:** `train={split['train_rows']}`, "
            f"`test={split['test_rows']}`"
        ),
        "",
        "### Quality Gate & Winning Model",
        (f"- **Status:** **{status}** | **Best Model:** `{gate['best_model_name']}`"),
        (
            f"- **Test ROC-AUC:** `{gate['best_test_roc_auc']:.4f}` "
            f"(threshold `>= {gate['min_roc_auc_threshold']:.2f}`)"
        ),
        (
            f"- **Margin over DummyClassifier:** `+{gate['margin_over_dummy']:.4f}` "
            f"(paired CV t-test `p={gate['p_value_vs_dummy']:.2e}`)"
        ),
        "",
        "### Model Comparison Table",
        "",
        (
            "| Model | CV ROC-AUC | CV F1 | Test ROC-AUC | Test PR-AUC | "
            "Test F1 | Test Accuracy |"
        ),
        "|---|---|---|---|---|---|---|",
    ]

    for m in payload["models"]:
        name = m["model_name"]
        if name == payload["best_model"]:
            name = f"**{name} (Best)**"
        elif m["is_baseline"]:
            name = f"{name} (Baseline)"
        lines.append(
            f"| {name} | {m['cv_roc_auc_mean']:.4f} +/- {m['cv_roc_auc_std']:.4f} | "
            f"{m['cv_f1_mean']:.4f} +/- {m['cv_f1_std']:.4f} | "
            f"{m['test_roc_auc']:.4f} | {m['test_pr_auc']:.4f} | "
            f"{m['test_f1']:.4f} | {m['test_accuracy']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Generated Artifacts",
            "- `outputs/report.html` — self-contained HTML report with embedded plots",
            "- `outputs/metrics.json` — structured metrics, config, and metadata",
            "- `outputs/best_model.joblib` — serialized winning scikit-learn Pipeline",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify outputs/ artifacts and write CI summary"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--expected-sha", type=str, default=None)
    parser.add_argument("--notes-out", type=Path, default=None)
    args = parser.parse_args()

    for filename in REQUIRED_OUTPUTS:
        path = args.output_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing required output file: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Output file is empty: {path}")

    metrics_path = args.output_dir / "metrics.json"
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))

    if args.expected_sha and payload["metadata"]["git_commit"] != args.expected_sha:
        raise ValueError(
            "git_commit mismatch in metrics.json: "
            f"expected {args.expected_sha}, got {payload['metadata']['git_commit']}"
        )

    if not payload["quality_gate"]["passed"]:
        raise RuntimeError(f"Quality gate failed: {payload['quality_gate']['reasons']}")

    report_html = (args.output_dir / "report.html").read_text(encoding="utf-8")
    if "data:image/png;base64," not in report_html:
        raise ValueError("report.html is missing embedded base64 plots")

    model = joblib.load(args.output_dir / "best_model.joblib")
    if not hasattr(model, "predict_proba"):
        raise ValueError("Loaded best_model.joblib does not support predict_proba")

    summary_md = build_markdown_summary(payload)
    print(summary_md)

    step_summary_env = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary_env:
        summary_file = Path(step_summary_env)
        with summary_file.open("a", encoding="utf-8") as handle:
            handle.write(summary_md + "\n")

    if args.notes_out is not None:
        args.notes_out.parent.mkdir(parents=True, exist_ok=True)
        args.notes_out.write_text(summary_md, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
