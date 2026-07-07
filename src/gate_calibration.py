"""Pure math for calibrating the rerank confidence gate.

Convention: a case is *positive* when it is in-scope (the assistant should
answer) and *negative* when it is out-of-scope (the assistant should abstain).
The gate answers when `best_rerank_score >= threshold`, so:

  TPR = answered in-scope / all in-scope      (want high)
  FPR = answered out-of-scope / all out-of-scope  (want low)

No numpy/sklearn dependency: the eval sets are tiny and this keeps the module
importable in any environment.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RocPoint:
    threshold: float
    tpr: float
    fpr: float


def roc_points(scores: list[float], labels: list[int]) -> list[RocPoint]:
    """ROC sweep over every distinct score used as the gate threshold.

    `labels[i]` is 1 for in-scope, 0 for out-of-scope. Points are returned in
    increasing-FPR order (thresholds from strictest to loosest), bracketed by
    the degenerate answer-nothing / answer-everything points.
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must be the same length")
    positives = sum(1 for label in labels if label == 1)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("need at least one in-scope and one out-of-scope score")

    points = [RocPoint(threshold=float("inf"), tpr=0.0, fpr=0.0)]
    for threshold in sorted(set(scores), reverse=True):
        answered_pos = sum(
            1 for score, label in zip(scores, labels) if label == 1 and score >= threshold
        )
        answered_neg = sum(
            1 for score, label in zip(scores, labels) if label == 0 and score >= threshold
        )
        points.append(
            RocPoint(
                threshold=threshold,
                tpr=answered_pos / positives,
                fpr=answered_neg / negatives,
            )
        )
    return points


def auc(points: list[RocPoint]) -> float:
    """Trapezoidal area under the ROC curve."""
    ordered = sorted(points, key=lambda p: (p.fpr, p.tpr))
    area = 0.0
    for previous, current in zip(ordered, ordered[1:]):
        area += (current.fpr - previous.fpr) * (current.tpr + previous.tpr) / 2.0
    return area


def best_threshold_youden(points: list[RocPoint]) -> RocPoint:
    """Threshold maximizing Youden's J (TPR - FPR); prefers the stricter
    (higher) threshold on ties so out-of-scope leakage stays minimal."""
    finite = [p for p in points if p.threshold != float("inf")]
    return max(finite, key=lambda p: (p.tpr - p.fpr, p.threshold))


def gate_report(
    scores: list[float],
    labels: list[int],
    current_gate: float,
) -> dict:
    """Score distributions + ROC summary + how the current gate performs."""
    in_scope = sorted(s for s, label in zip(scores, labels) if label == 1)
    out_scope = sorted(s for s, label in zip(scores, labels) if label == 0)
    points = roc_points(scores, labels)
    best = best_threshold_youden(points)
    answered_pos = sum(1 for s in in_scope if s >= current_gate)
    answered_neg = sum(1 for s in out_scope if s >= current_gate)
    return {
        "in_scope": {
            "count": len(in_scope),
            "min": in_scope[0],
            "max": in_scope[-1],
            "mean": sum(in_scope) / len(in_scope),
        },
        "out_of_scope": {
            "count": len(out_scope),
            "min": out_scope[0],
            "max": out_scope[-1],
            "mean": sum(out_scope) / len(out_scope),
        },
        "separation_margin": in_scope[0] - out_scope[-1],
        "auc": auc(points),
        "best_threshold": {
            "threshold": best.threshold,
            "tpr": best.tpr,
            "fpr": best.fpr,
            "youden_j": best.tpr - best.fpr,
        },
        "current_gate": {
            "threshold": current_gate,
            "tpr": answered_pos / len(in_scope),
            "fpr": answered_neg / len(out_scope),
        },
        "roc": [
            {"threshold": p.threshold, "tpr": p.tpr, "fpr": p.fpr} for p in points
        ],
    }
