import pytest

from gate_calibration import auc, best_threshold_youden, gate_report, roc_points


PERFECT_SCORES = [5.0, 4.0, 3.5, -2.0, -3.0]
PERFECT_LABELS = [1, 1, 1, 0, 0]


def test_roc_points_perfect_separation():
    points = roc_points(PERFECT_SCORES, PERFECT_LABELS)
    assert points[0].tpr == 0.0 and points[0].fpr == 0.0
    assert points[-1].tpr == 1.0 and points[-1].fpr == 1.0
    # some threshold answers every in-scope query with zero leakage
    assert any(p.tpr == 1.0 and p.fpr == 0.0 for p in points)


def test_auc_perfect_and_random():
    assert auc(roc_points(PERFECT_SCORES, PERFECT_LABELS)) == pytest.approx(1.0)
    # identical scores for both classes -> chance-level 0.5
    assert auc(roc_points([1.0, 1.0], [1, 0])) == pytest.approx(0.5)


def test_youden_picks_separating_threshold():
    best = best_threshold_youden(roc_points(PERFECT_SCORES, PERFECT_LABELS))
    assert best.tpr == 1.0 and best.fpr == 0.0
    # strictest threshold that still answers all in-scope = lowest in-scope score
    assert best.threshold == pytest.approx(3.5)


def test_youden_with_overlap_prefers_stricter_threshold_on_ties():
    scores = [5.0, 1.0, -1.0, 1.0, -3.0]
    labels = [1, 1, 1, 0, 0]
    best = best_threshold_youden(roc_points(scores, labels))
    # J is maximized at both 5.0 (1/3, 0) and 1.0 (2/3, 1/2)... compute:
    # threshold 5.0: J=1/3; 1.0: 2/3-1/2=1/6; -1.0: 1-1/2=1/2; -3.0: 1-1=0
    assert best.threshold == pytest.approx(-1.0)


def test_gate_report_current_gate_rates():
    report = gate_report(PERFECT_SCORES, PERFECT_LABELS, current_gate=0.0)
    assert report["current_gate"]["tpr"] == 1.0
    assert report["current_gate"]["fpr"] == 0.0
    assert report["separation_margin"] == pytest.approx(3.5 - (-2.0))
    assert report["in_scope"]["count"] == 3
    assert report["out_of_scope"]["count"] == 2


def test_roc_points_requires_both_classes():
    with pytest.raises(ValueError):
        roc_points([1.0, 2.0], [1, 1])
    with pytest.raises(ValueError):
        roc_points([1.0], [1, 0])
