"""Evaluation figures: one function per chart, each writes a PNG and returns its path.

Kept apart from the metric code in ``evaluate`` so metrics can be computed and
tested without matplotlib, and so a new chart is a new function here rather than
another block inside ``evaluate.main``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)

DPI = 120


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def save_roc_curve(y_true, y_prob, auc: float, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax)
    ax.set_title(f"ROC Curve (AUC={auc:.3f})")
    return _save(fig, out_dir / "roc_curve.png")


def save_confusion_matrix(y_true, y_pred, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, cmap="Blues")
    ax.set_title("Confusion Matrix (threshold=0.5)")
    return _save(fig, out_dir / "confusion_matrix.png")


def save_pr_curve(y_true, y_prob, ap: float, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_true, y_prob, ax=ax)
    ax.set_title(f"Precision–Recall (AP={ap:.3f})")
    return _save(fig, out_dir / "pr_curve.png")


def save_reliability_diagram(y_true, y_prob_raw, y_prob, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, probs, style in [
        ("raw", y_prob_raw, "o-"),
        ("calibrated", y_prob, "s-"),
    ]:
        frac_pos, mean_pred = calibration_curve(
            y_true, probs, n_bins=10, strategy="quantile"
        )
        ax.plot(mean_pred, frac_pos, style, label=label)
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Reliability diagram")
    ax.legend(loc="best")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return _save(fig, out_dir / "calibration_curve.png")


def save_threshold_plot(val_rows: list[dict], test_rows: list[dict], tau: float, out_dir: Path) -> Path:
    ts = [r["threshold"] for r in val_rows]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ts, [r["precision"] for r in val_rows], label="precision (val)")
    ax.plot(ts, [r["recall"] for r in val_rows], label="recall (val)")
    ax.plot(ts, [r["f1"] for r in val_rows], label="f1 (val)", linewidth=2)
    ax.plot(ts, [r["f1"] for r in test_rows], ":", color="black", label="f1 (test, read-only)")
    ax.axvline(tau, color="gray", linestyle="--", label=f"τ = {tau:.2f} (val best F1)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Threshold chosen on validation (business action)")
    ax.legend(loc="best")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    return _save(fig, out_dir / "threshold_f1.png")
