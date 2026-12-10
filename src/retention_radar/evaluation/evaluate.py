"""Evaluate saved model: ROC, PR, calibration, threshold analysis.

The operating threshold τ (``best_f1_threshold``) is chosen by a best-F1 sweep
on the calibrated **validation** probabilities and then frozen; test metrics are
reported once at that τ (``best_f1_at_threshold`` = test F1 at τ). Choosing τ on
test would leak the holdout into a serving decision.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from retention_radar import config
from retention_radar.data.ingest import load_users
from retention_radar.evaluation import plots
from retention_radar.evaluation.slices import (
    print_slice_report,
    slice_metrics_by_plan_tier,
)
from retention_radar.features.transform import prepare_xy
from retention_radar.training.calibrate import load_calibrator
from retention_radar.training.split import stratified_train_val_test


def load_model(path: Path | None = None):
    payload = joblib.load(path or config.MODEL_PATH)
    return payload["model"], payload["feature_names"]


def threshold_sweep(y_true, y_prob, n_steps: int = 99) -> dict:
    thresholds = np.linspace(0.01, 0.99, n_steps)
    rows = []
    best_f1 = -1.0
    best_t = 0.5
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        p = float(precision_score(y_true, pred, zero_division=0))
        r = float(recall_score(y_true, pred, zero_division=0))
        f = float(f1_score(y_true, pred, zero_division=0))
        rows.append({"threshold": float(t), "precision": p, "recall": r, "f1": f})
        if f > best_f1:
            best_f1 = f
            best_t = float(t)
    return {"rows": rows, "best_threshold": best_t, "best_f1": best_f1}


@dataclass(frozen=True)
class SplitScores:
    """Raw and (when a calibrator exists) calibrated probabilities for one split."""

    raw: np.ndarray
    prob: np.ndarray
    calibrated: bool


def score_split(model, calibrator, X) -> SplitScores:
    """Score ``X``; apply the calibrator when there is one, else pass raw through."""
    raw = model.predict_proba(X)[:, 1]
    if calibrator is None:
        return SplitScores(raw=raw, prob=raw, calibrated=False)
    return SplitScores(raw=raw, prob=calibrator.transform(raw), calibrated=True)


def classification_metrics(y_true, test: SplitScores, cutoff: float = 0.5) -> dict:
    """Ranking, calibration and fixed-cutoff metrics on the test split."""
    y_pred = (test.prob >= cutoff).astype(int)
    return {
        "test_roc_auc": float(roc_auc_score(y_true, test.prob)),
        "test_average_precision": float(average_precision_score(y_true, test.prob)),
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "test_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "test_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "test_brier_raw": float(brier_score_loss(y_true, test.raw)),
        "test_brier_calibrated": float(brier_score_loss(y_true, test.prob)),
        "used_calibrated_probs": test.calibrated,
    }


@dataclass(frozen=True)
class ThresholdChoice:
    """τ picked on validation, plus the read-only test view at that τ."""

    tau: float
    val_f1: float
    test_f1: float
    val_rows: list[dict]
    test_rows: list[dict]


def choose_threshold(y_val, y_val_prob, y_test, y_test_prob) -> ThresholdChoice:
    """Pick τ by best F1 on validation, then read test once at that τ."""
    sweep = threshold_sweep(y_val, y_val_prob)
    tau = sweep["best_threshold"]
    return ThresholdChoice(
        tau=tau,
        val_f1=sweep["best_f1"],
        test_f1=float(f1_score(y_test, (y_test_prob >= tau).astype(int), zero_division=0)),
        val_rows=sweep["rows"],
        test_rows=threshold_sweep(y_test, y_test_prob)["rows"],
    )


def top_decile_metrics(y_true, y_prob, share: float = 0.10) -> dict:
    """What a retention team reads: of everyone who lapsed, how many sit in the top
    10% of scores, and how often a top-10% subscriber actually lapses."""
    y = np.asarray(y_true)
    order = np.argsort(-y_prob, kind="mergesort")
    k = max(1, int(round(share * len(order))))
    top = y[order[:k]]
    return {
        "capture_at_top_10pct": float(top.sum() / max(1, int(y.sum()))),
        "precision_at_top_10pct": float(top.mean()),
        "base_rate_test": float(y.mean()),
    }


Decide = Callable[[float, float, str, dict | None], dict[str, Any]]
Band = Callable[[float], str]


def policy_summary(
    records: list[dict], probs: Iterable[float], tau: float, decide: Decide, band: Band
) -> dict:
    """Run a decision policy over scored records (assumption-based EV; see config.PLAYBOOKS).

    ``decide`` and ``band`` are injected so another policy can be evaluated the
    same way, and so tests can use a stub.
    """
    actions: dict[str, int] = {}
    ev_total = 0.0
    for rec, p in zip(records, probs):
        d = decide(float(p), tau, band(float(p)), rec)
        actions[d["action"]] = actions.get(d["action"], 0) + 1
        ev_total += float(d["expected_value_usd"] or 0.0)
    return {
        "n": len(records),
        "actions": dict(sorted(actions.items())),
        "contacted_share": round(
            sum(v for a, v in actions.items() if a not in ("no_action", "holdout")) / len(records), 4
        ),
        "expected_value_usd_total": round(ev_total, 2),
        "note": "Expected value uses assumed playbook effects; a holdout must measure them.",
    }


TOP_LEVEL_COPIES = ("capture_at_top_10pct", "precision_at_top_10pct", "base_rate_test", "policy_on_test")


def merge_evaluation(existing: dict, metrics: dict, slice_block: dict) -> dict:
    """Fold the evaluate block into the metrics written by training (pure, no I/O)."""
    out = dict(existing)
    out["evaluate_test"] = metrics
    out["brier_raw_test"] = metrics["test_brier_raw"]
    out["brier_calibrated_test"] = metrics["test_brier_calibrated"]
    out["average_precision_test"] = metrics["test_average_precision"]
    for key in ("best_f1_threshold", "best_f1_threshold_source", "val_f1_at_threshold", "best_f1_at_threshold"):
        out[key] = metrics[key]
    out["slice_metrics_by_plan_tier"] = slice_block
    for key in TOP_LEVEL_COPIES:
        out[key] = metrics[key]
    return out


def print_metrics(metrics: dict) -> None:
    print("Test metrics:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")


def save_figures(y_test, test: SplitScores, metrics: dict, choice: ThresholdChoice, out_dir: Path) -> None:
    y_pred = (test.prob >= 0.5).astype(int)
    for path in (
        plots.save_roc_curve(y_test, test.prob, metrics["test_roc_auc"], out_dir),
        plots.save_confusion_matrix(y_test, y_pred, out_dir),
        plots.save_pr_curve(y_test, test.prob, metrics["test_average_precision"], out_dir),
        plots.save_reliability_diagram(y_test, test.raw, test.prob, out_dir),
        plots.save_threshold_plot(choice.val_rows, choice.test_rows, choice.tau, out_dir),
    ):
        print(f"Saved {path}")


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    """Composition root: load data, model and calibrator, then run each stage."""
    from retention_radar.docs_gen import write_model_card
    from retention_radar.serving.policy import decide, risk_band

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_users()
    X, y = prepare_xy(df)
    _, X_val, X_test, _, y_val, y_test = stratified_train_val_test(X, y)

    model, feature_names = load_model()
    X_test = X_test[feature_names]
    X_val = X_val[feature_names]
    calibrator = load_calibrator(config.CALIBRATOR_PATH)
    test = score_split(model, calibrator, X_test)
    val = score_split(model, calibrator, X_val)

    metrics = classification_metrics(y_test, test)
    print_metrics(metrics)
    print("\nClassification report (calibrated probs @ 0.5):")
    print(classification_report(y_test, (test.prob >= 0.5).astype(int), digits=3))

    # τ is chosen on validation, then frozen; test is only read at that τ.
    choice = choose_threshold(y_val, val.prob, y_test, test.prob)
    save_figures(y_test, test, metrics, choice, config.ARTIFACTS_DIR)

    metrics["best_f1_threshold"] = choice.tau
    metrics["best_f1_threshold_source"] = "validation"
    metrics["val_f1_at_threshold"] = choice.val_f1
    metrics["best_f1_at_threshold"] = choice.test_f1

    prec, _, _ = precision_recall_curve(y_test, test.prob)
    metrics["pr_curve_points"] = int(len(prec))
    metrics.update(top_decile_metrics(y_test, test.prob))

    records = df.loc[X_test.index].to_dict(orient="records")
    metrics["policy_on_test"] = policy_summary(records, test.prob, choice.tau, decide, risk_band)

    slice_block = slice_metrics_by_plan_tier(
        y_test, test.prob, df.loc[X_test.index, "plan_tier"], threshold=0.5
    )
    print_slice_report(slice_block)

    out = merge_evaluation(_read_json(config.METRICS_PATH), metrics, slice_block)
    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Updated {config.METRICS_PATH}")

    # Refresh model card *after* evaluate_test / τ land in metrics
    # (train writes the card earlier, before these keys exist).
    write_model_card(out)
    print(f"Refreshed model card → {config.MODEL_CARD_PATH}")


if __name__ == "__main__":
    main()
