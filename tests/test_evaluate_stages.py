"""Unit tests for the evaluate and train stages split out of their ``main`` functions."""

from __future__ import annotations

import numpy as np
import pytest

from retention_radar.evaluation import evaluate as ev
from retention_radar.evaluation import plots
from retention_radar.training import train as tr


class _FakeModel:
    def __init__(self, probs):
        self._p = np.asarray(probs, dtype=float)

    def predict_proba(self, X):
        return np.column_stack([1 - self._p, self._p])


class _HalvingCalibrator:
    def transform(self, p):
        return np.asarray(p) / 2


def test_score_split_without_calibrator_passes_raw_through():
    s = ev.score_split(_FakeModel([0.2, 0.8]), None, X=[[0], [1]])
    assert not s.calibrated
    assert np.array_equal(s.raw, s.prob)


def test_score_split_applies_injected_calibrator():
    s = ev.score_split(_FakeModel([0.2, 0.8]), _HalvingCalibrator(), X=[[0], [1]])
    assert s.calibrated
    assert s.prob.tolist() == pytest.approx([0.1, 0.4])


def test_classification_metrics_perfect_ranking():
    y = np.array([0, 0, 1, 1])
    s = ev.SplitScores(raw=np.array([0.1, 0.2, 0.8, 0.9]), prob=np.array([0.1, 0.2, 0.8, 0.9]), calibrated=False)
    m = ev.classification_metrics(y, s)
    assert m["test_roc_auc"] == 1.0
    assert m["test_f1"] == 1.0
    assert m["used_calibrated_probs"] is False
    assert m["test_brier_raw"] == m["test_brier_calibrated"]


def test_choose_threshold_uses_validation_not_test():
    y_val = np.array([0, 0, 1, 1])
    val_prob = np.array([0.1, 0.2, 0.3, 0.4])  # best val tau is in (0.2, 0.3]
    y_test = np.array([0, 1])
    test_prob = np.array([0.9, 0.95])
    c = ev.choose_threshold(y_val, val_prob, y_test, test_prob)
    assert 0.2 < c.tau <= 0.3
    assert c.val_f1 == 1.0
    assert len(c.val_rows) == len(c.test_rows) == 99


def test_top_decile_metrics():
    y = np.array([1] + [0] * 9)
    probs = np.linspace(1.0, 0.1, 10)
    m = ev.top_decile_metrics(y, probs)
    assert m == {"capture_at_top_10pct": 1.0, "precision_at_top_10pct": 1.0, "base_rate_test": 0.1}


def test_policy_summary_with_injected_policy():
    def decide(p, tau, band, rec):
        if p < tau:
            return {"action": "no_action", "expected_value_usd": None}
        return {"action": f"call_{band}", "expected_value_usd": 2.5}

    out = ev.policy_summary([{}, {}, {}], [0.1, 0.6, 0.9], 0.5, decide, lambda p: "high" if p > 0.8 else "mid")
    assert out["actions"] == {"call_high": 1, "call_mid": 1, "no_action": 1}
    assert out["contacted_share"] == round(2 / 3, 4)
    assert out["expected_value_usd_total"] == 5.0


def test_merge_evaluation_keeps_training_keys_and_copies_headlines():
    metrics = {
        "test_brier_raw": 0.2,
        "test_brier_calibrated": 0.1,
        "test_average_precision": 0.5,
        "best_f1_threshold": 0.3,
        "best_f1_threshold_source": "validation",
        "val_f1_at_threshold": 0.4,
        "best_f1_at_threshold": 0.35,
        "capture_at_top_10pct": 0.3,
        "precision_at_top_10pct": 0.6,
        "base_rate_test": 0.2,
        "policy_on_test": {"n": 1},
    }
    existing = {"tuned_val": {"roc_auc": 0.8}}
    out = ev.merge_evaluation(existing, metrics, {"tiers": []})
    assert out["tuned_val"] == {"roc_auc": 0.8}
    assert out["evaluate_test"] is metrics
    assert out["brier_calibrated_test"] == 0.1
    assert out["best_f1_threshold"] == 0.3
    assert out["policy_on_test"] == {"n": 1}
    assert existing == {"tuned_val": {"roc_auc": 0.8}}  # input not mutated


def test_plots_write_pngs(tmp_path):
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0, 0, 1] * 2)
    p = np.linspace(0.05, 0.95, len(y))
    assert plots.save_roc_curve(y, p, 0.5, tmp_path).exists()
    assert plots.save_pr_curve(y, p, 0.5, tmp_path).exists()
    assert plots.save_confusion_matrix(y, (p >= 0.5).astype(int), tmp_path).exists()


def test_baseline_report_lines_format():
    m = {f"{k}_val": {"roc_auc": 0.5, "f1": 0.25} for k, _ in tr.BASELINE_REPORT}
    lines = tr.baseline_report_lines(m)
    assert lines[0] == "  Dummy   val AUC=0.5000 F1=0.2500"
    assert lines[3] == "  LightGBM val AUC=0.5000 F1=0.2500"
    assert len(lines) == len(tr.BASELINE_REPORT)


def test_build_metrics_key_order_is_stable():
    base = {f"{k}_{s}": {"roc_auc": 0.5} for k, _ in tr.BASELINE_REPORT for s in ("val", "test")}
    m = tr.build_metrics(
        base,
        xgb_default=({"a": 1}, {"a": 2}),
        tuned=({}, {}),
        calibrated=({}, {}),
        brier_scores={"brier_raw_val": 0.1, "brier_raw_test": 0.2, "brier_calibrated_val": 0.1, "brier_calibrated_test": 0.2},
        best_value=0.8,
        best_params={"max_depth": 3},
        n_trials=2,
        splits=([1, 2, 3], [1], [1, 2]),
        churn_rate_train=0.25,
    )
    keys = list(m)
    assert keys[:3] == ["dummy_val", "dummy_test", "logreg_val"]
    assert keys[10:13] == ["baseline_val", "xgb_default_val", "xgb_default_test"]
    assert (m["n_train"], m["n_val"], m["n_test"]) == (3, 1, 2)
    assert keys[-1] == "random_seed"
