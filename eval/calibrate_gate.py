"""Calibrate the rerank confidence gate from the labeled retrieval eval set.

Runs the full retrieval pipeline (dense + BM25 + RRF + cross-encoder rerank)
for every case in eval/eval_set.json, collects the best rerank score per
query, and reports how well a threshold separates in-scope from out-of-scope:
score distributions, ROC curve + AUC, the Youden-optimal threshold, and the
currently configured RERANK_GATE for comparison.

Outputs:
  * console summary
  * eval/gate_calibration.json  (full report, gitignored)
  * eval/gate_calibration.png   (distribution + ROC plot, needs matplotlib)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from foundry_setup import initialize_manager, load_model_with_webgpu_fallback  # noqa: E402
from config import APP_NAME, EMBEDDING_MODEL  # noqa: E402
from gate_calibration import gate_report  # noqa: E402
from retrieval import (  # noqa: E402
    INDEX_PATH,
    RERANK_GATE,
    build_bm25,
    load_index,
    retrieve_reranked,
    tokenize,
)

EVAL_SET_PATH = REPO_ROOT / "eval" / "eval_set.json"
REPORT_PATH = REPO_ROOT / "eval" / "gate_calibration.json"
PLOT_PATH = REPO_ROOT / "eval" / "gate_calibration.png"


def collect_scores() -> tuple[list[float], list[int], list[dict]]:
    records = load_index()
    bm25_index = build_bm25(records)
    with EVAL_SET_PATH.open(encoding="utf-8") as handle:
        cases = json.load(handle)

    manager = initialize_manager(APP_NAME)
    model, status = load_model_with_webgpu_fallback(manager, EMBEDDING_MODEL, lambda _p: None)
    print(f"Embedding model loaded: {status.model_id} ({status.execution_provider})")
    client = model.get_embedding_client()

    scores: list[float] = []
    labels: list[int] = []
    rows: list[dict] = []
    try:
        for case in cases:
            query = str(case["query"])
            response = client.generate_embedding(query)
            _results, best_score = retrieve_reranked(
                query,
                response.data[0].embedding,
                tokenize(query),
                records,
                bm25_index=bm25_index,
            )
            label = 0 if case.get("out_of_scope") else 1
            scores.append(best_score)
            labels.append(label)
            rows.append(
                {
                    "id": case.get("id", query),
                    "lang": case.get("lang", "en"),
                    "in_scope": bool(label),
                    "category": case.get("category"),
                    "best_rerank_score": best_score,
                }
            )
            print(f"  {case.get('id', query):<28} in_scope={label}  score={best_score:.3f}")
    finally:
        model.unload()

    return scores, labels, rows


def write_plot(report: dict, rows: list[dict]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot (pip install matplotlib)")
        return

    in_scores = [r["best_rerank_score"] for r in rows if r["in_scope"]]
    out_scores = [r["best_rerank_score"] for r in rows if not r["in_scope"]]
    best = report["best_threshold"]["threshold"]
    current = report["current_gate"]["threshold"]

    figure, (ax_hist, ax_roc) = plt.subplots(1, 2, figsize=(11, 4.2))

    bins = 20
    ax_hist.hist(in_scores, bins=bins, alpha=0.65, label="in-scope", color="#2b8a3e")
    ax_hist.hist(out_scores, bins=bins, alpha=0.65, label="out-of-scope", color="#c92a2a")
    ax_hist.axvline(current, color="#1971c2", linestyle="--", label=f"gate={current:g}")
    ax_hist.axvline(best, color="#e8590c", linestyle=":", label=f"Youden={best:.2f}")
    ax_hist.set_xlabel("best rerank score")
    ax_hist.set_ylabel("queries")
    ax_hist.set_title("Rerank score distribution")
    ax_hist.legend()

    fprs = [p["fpr"] for p in report["roc"]]
    tprs = [p["tpr"] for p in report["roc"]]
    ax_roc.plot(fprs, tprs, marker="o", markersize=3, color="#1971c2")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#adb5bd")
    ax_roc.scatter(
        [report["current_gate"]["fpr"]],
        [report["current_gate"]["tpr"]],
        color="#e8590c",
        zorder=5,
        label=f"gate={current:g}",
    )
    ax_roc.set_xlabel("FPR (out-of-scope answered)")
    ax_roc.set_ylabel("TPR (in-scope answered)")
    ax_roc.set_title(f"Answer/abstain ROC (AUC={report['auc']:.3f})")
    ax_roc.legend(loc="lower right")

    figure.tight_layout()
    figure.savefig(PLOT_PATH, dpi=150)
    print(f"Plot written: {PLOT_PATH.as_posix()}")


def main() -> None:
    if not INDEX_PATH.exists():
        raise SystemExit(
            f"Missing index: {INDEX_PATH.as_posix()}. Run `python src/ingest.py` first."
        )

    scores, labels, rows = collect_scores()
    report = gate_report(scores, labels, RERANK_GATE)

    print()
    print("=== Gate calibration ===")
    in_scope = report["in_scope"]
    out_scope = report["out_of_scope"]
    print(
        f"in-scope   ({in_scope['count']:>2}): "
        f"min={in_scope['min']:.3f} mean={in_scope['mean']:.3f} max={in_scope['max']:.3f}"
    )
    print(
        f"out-scope  ({out_scope['count']:>2}): "
        f"min={out_scope['min']:.3f} mean={out_scope['mean']:.3f} max={out_scope['max']:.3f}"
    )
    print(f"separation margin: {report['separation_margin']:.3f}")
    print(f"AUC: {report['auc']:.3f}")
    best = report["best_threshold"]
    print(
        f"Youden-optimal threshold: {best['threshold']:.3f} "
        f"(TPR={best['tpr']:.2f}, FPR={best['fpr']:.2f}, J={best['youden_j']:.2f})"
    )
    current = report["current_gate"]
    print(
        f"current RERANK_GATE={current['threshold']:g}: "
        f"TPR={current['tpr']:.2f}, FPR={current['fpr']:.2f}"
    )

    report_with_rows = {**report, "cases": rows}
    with REPORT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(report_with_rows, handle, ensure_ascii=False, indent=2)
    print(f"Report written: {REPORT_PATH.as_posix()}")

    write_plot(report, rows)


if __name__ == "__main__":
    main()
