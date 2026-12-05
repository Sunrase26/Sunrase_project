"""Matplotlib base64 visualization and self-contained HTML report builder."""

from __future__ import annotations

import base64
import html
import io
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from churn_ml.config import ExperimentConfig  # noqa: E402
from churn_ml.evaluate import EvaluationResult  # noqa: E402
from churn_ml.validation import DatasetSummary  # noqa: E402


def _figure_to_base64(fig: plt.Figure) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("ascii")


def _render_roc_chart(result: EvaluationResult) -> str:
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    palette = ["#94a3b8", "#2563eb", "#16a34a", "#ea580c"]
    for idx, model in enumerate(result.model_metrics):
        curve = result.roc_curves[model.model_name]
        color = palette[idx % len(palette)]
        linestyle = "--" if model.is_baseline else "-"
        linewidth = 1.6 if model.is_baseline else 2.2
        ax.plot(
            curve["fpr"],
            curve["tpr"],
            label=f"{model.model_name} (AUC = {model.test_roc_auc:.3f})",
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
        )
    ax.plot([0, 1], [0, 1], color="#cbd5e1", linestyle=":", linewidth=1.2)
    ax.set_title("Test ROC Curves Comparison")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    return _figure_to_base64(fig)


def _render_confusion_matrix_chart(result: EvaluationResult) -> str:
    cm = np.asarray(result.best_confusion_matrix, dtype=int)
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = ["Retained (0)", "Churned (1)"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — {result.best_model_name}")

    total = max(int(cm.sum()), 1)
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            count = int(cm[i, j])
            pct = 100.0 * count / total
            text_color = "white" if count > thresh else "#0f172a"
            ax.text(
                j,
                i,
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=11,
                fontweight="bold",
            )
    return _figure_to_base64(fig)


def _render_feature_importance_chart(result: EvaluationResult) -> str:
    items = list(reversed(result.feature_importances))
    names = [item.feature for item in items]
    means = [item.importance_mean for item in items]
    stds = [item.importance_std for item in items]

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    y_pos = np.arange(len(names))
    ax.barh(y_pos, means, xerr=stds, color="#0284c7", alpha=0.88, capsize=3)
    ax.set_yticks(y_pos, labels=names)
    ax.axvline(0.0, color="#64748b", linewidth=1.0)
    ax.set_xlabel("Permutation Importance (ROC-AUC Drop on Test Set)")
    ax.set_title(f"Feature Importance — {result.best_model_name}")
    ax.grid(axis="x", alpha=0.25)
    return _figure_to_base64(fig)


def build_metrics_payload(
    config: ExperimentConfig,
    dataset_summary: DatasetSummary,
    result: EvaluationResult,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Assemble structured metrics.json payload."""
    return {
        "metadata": metadata,
        "experiment_config": config.to_dict(),
        "dataset_summary": dataset_summary.to_dict(),
        "split_summary": {
            "train_rows": result.train_rows,
            "test_rows": result.test_rows,
        },
        "best_model": result.best_model_name,
        "quality_gate": result.quality_gate.to_dict(),
        "models": [m.to_dict() for m in result.model_metrics],
        "feature_importances": [asdict(item) for item in result.feature_importances],
    }


def write_html_report(
    output_path: Path,
    config: ExperimentConfig,
    dataset_summary: DatasetSummary,
    result: EvaluationResult,
    metadata: dict[str, Any],
) -> None:
    """Render and write a self-contained HTML evaluation report."""
    roc_b64 = _render_roc_chart(result)
    cm_b64 = _render_confusion_matrix_chart(result)
    fi_b64 = _render_feature_importance_chart(result)

    gate = result.quality_gate
    gate_badge_class = "badge-pass" if gate.passed else "badge-fail"
    gate_label = "PASS" if gate.passed else "FAIL"

    model_rows_html = []
    for m in result.model_metrics:
        highlight = (
            ' class="best-row"' if m.model_name == result.best_model_name else ""
        )
        model_rows_html.append(
            f"<tr{highlight}>"
            f"<td>{html.escape(m.model_name)}"
            f"{' (Best)' if m.model_name == result.best_model_name else ''}"
            f"{' (Baseline)' if m.is_baseline else ''}</td>"
            f"<td>{m.cv_roc_auc_mean:.4f} &plusmn; {m.cv_roc_auc_std:.4f}</td>"
            f"<td>{m.cv_f1_mean:.4f} &plusmn; {m.cv_f1_std:.4f}</td>"
            f"<td>{m.test_roc_auc:.4f}</td>"
            f"<td>{m.test_pr_auc:.4f}</td>"
            f"<td>{m.test_f1:.4f}</td>"
            f"<td>{m.test_accuracy:.4f}</td>"
            f"<td>{m.test_precision:.4f}</td>"
            f"<td>{m.test_recall:.4f}</td>"
            "</tr>"
        )

    column_rows_html = []
    for col in dataset_summary.columns:
        column_rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(col.column)}</code></td>"
            f"<td>{html.escape(col.role)}</td>"
            f"<td>{html.escape(col.dtype)}</td>"
            f"<td>{col.missing_count}</td>"
            f"<td>{col.missing_pct:.2f}%</td>"
            "</tr>"
        )

    reasons_html = (
        ""
        if not gate.reasons
        else "<p><strong>Gate failures:</strong> "
        + html.escape("; ".join(gate.reasons))
        + "</p>"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Customer Churn ML Benchmark Report</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      margin: 0 auto;
      max-width: 1120px;
      padding: 28px 24px 48px;
      color: #0f172a;
      background: #f8fafc;
      line-height: 1.5;
    }}
    h1, h2 {{ color: #0f172a; margin-top: 28px; }}
    .subtitle {{ color: #475569; margin-top: -8px; }}
    .card {{
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      padding: 18px 20px;
      margin-top: 16px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .meta-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px;
    }}
    .meta-item {{
      background: #f1f5f9;
      padding: 10px 12px;
      border-radius: 8px;
      font-size: 0.9rem;
      overflow-wrap: anywhere;
    }}
    .meta-label {{ color: #475569; font-size: 0.78rem; text-transform: uppercase; }}
    .badge-pass {{
      display: inline-block;
      background: #dcfce7;
      color: #166534;
      padding: 2px 10px;
      border-radius: 999px;
      font-weight: 700;
    }}
    .badge-fail {{
      display: inline-block;
      background: #fee2e2;
      color: #991b1b;
      padding: 2px 10px;
      border-radius: 999px;
      font-weight: 700;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 12px;
      font-size: 0.92rem;
    }}
    th, td {{
      border: 1px solid #e2e8f0;
      padding: 8px 10px;
      text-align: left;
    }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    .best-row {{ background: #eff6ff; font-weight: 600; }}
    .charts {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
      gap: 18px;
      margin-top: 14px;
    }}
    .chart-box {{
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      padding: 14px;
      text-align: center;
    }}
    .chart-box img {{ max-width: 100%; height: auto; }}
  </style>
</head>
<body>
  <h1>Customer Churn ML Model Comparison Report</h1>
  <p class="subtitle">Reproducible tabular classification benchmark via scikit-learn Pipeline &amp; ColumnTransformer</p>

  <div class="card">
    <h2>Run Metadata &amp; Provenance</h2>
    <div class="meta-grid">
      <div class="meta-item"><div class="meta-label">Git Commit</div><code>{html.escape(str(metadata["git_commit"]))}</code></div>
      <div class="meta-item"><div class="meta-label">Run Timestamp (UTC)</div><code>{html.escape(str(metadata["run_timestamp_utc"]))}</code></div>
      <div class="meta-item"><div class="meta-label">Dataset SHA-256</div><code>{html.escape(str(metadata["dataset_sha256"]))}</code></div>
      <div class="meta-item"><div class="meta-label">Parameters</div><code>cv_folds={config.cv_folds}, test_size={config.test_size}, seed={config.random_seed}</code></div>
      <div class="meta-item"><div class="meta-label">Primary Metric</div><code>{html.escape(config.primary_metric)}</code></div>
      <div class="meta-item"><div class="meta-label">Split Rows</div><code>train={result.train_rows}, test={result.test_rows}</code></div>
    </div>
  </div>

  <div class="card">
    <h2>Quality Gate &amp; Best Model</h2>
    <p>
      <strong>Status:</strong> <span class="{gate_badge_class}">{gate_label}</span>
      &nbsp;|&nbsp; <strong>Best Model:</strong> {html.escape(gate.best_model_name)}
      &nbsp;|&nbsp; <strong>Test ROC-AUC:</strong> {gate.best_test_roc_auc:.4f} (threshold &ge; {gate.min_roc_auc_threshold:.2f})
      &nbsp;|&nbsp; <strong>Margin over Dummy:</strong> +{gate.margin_over_dummy:.4f}
      &nbsp;|&nbsp; <strong>Paired CV p-value vs Dummy:</strong> {gate.p_value_vs_dummy:.2e}
    </p>
    {reasons_html}
  </div>

  <div class="card">
    <h2>Model Comparison Metrics</h2>
    <table>
      <thead>
        <tr>
          <th>Model</th>
          <th>CV ROC-AUC</th>
          <th>CV F1</th>
          <th>Test ROC-AUC</th>
          <th>Test PR-AUC</th>
          <th>Test F1</th>
          <th>Test Accuracy</th>
          <th>Test Precision</th>
          <th>Test Recall</th>
        </tr>
      </thead>
      <tbody>
        {"".join(model_rows_html)}
      </tbody>
    </table>
  </div>

  <h2>Diagnostic Plots</h2>
  <div class="charts">
    <div class="chart-box">
      <img src="data:image/png;base64,{roc_b64}" alt="ROC curves comparison">
    </div>
    <div class="chart-box">
      <img src="data:image/png;base64,{cm_b64}" alt="Best model confusion matrix">
    </div>
    <div class="chart-box" style="grid-column: 1 / -1;">
      <img src="data:image/png;base64,{fi_b64}" alt="Feature permutation importance">
    </div>
  </div>

  <div class="card">
    <h2>Data Quality &amp; Missing Values Summary</h2>
    <p>
      <strong>Rows:</strong> {dataset_summary.n_rows} &nbsp;|&nbsp;
      <strong>Columns:</strong> {dataset_summary.n_columns} &nbsp;|&nbsp;
      <strong>Target ({html.escape(dataset_summary.target_column)}):</strong>
      churn=1: {dataset_summary.positive_count} ({dataset_summary.positive_rate:.1%}),
      churn=0: {dataset_summary.negative_count} &nbsp;|&nbsp;
      <strong>Total missing cells:</strong> {dataset_summary.total_missing_cells}
    </p>
    <table>
      <thead>
        <tr>
          <th>Column</th>
          <th>Role</th>
          <th>Dtype</th>
          <th>Missing Count</th>
          <th>Missing %</th>
        </tr>
      </thead>
      <tbody>
        {"".join(column_rows_html)}
      </tbody>
    </table>
  </div>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
