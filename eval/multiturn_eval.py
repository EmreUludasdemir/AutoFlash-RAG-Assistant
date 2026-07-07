"""Multi-turn eval: does history-aware query rewriting keep retrieval working?

Each case is an elliptical follow-up ("What does it return exactly?") plus the
conversation history that gives it meaning. For every case this script:

  1. rewrites the follow-up with the chat model (same code path as the
     Streamlit UI: chat_history.rewrite_query_with_history),
  2. checks the rewritten query recovered the referenced topic
     (any expected_rewrite_terms substring, case-insensitive),
  3. runs hybrid+rerank retrieval with the rewritten query and scores
     hit@TOP_K against relevant_substrings,
  4. compares against retrieval with the RAW follow-up, to show what the
     rewrite step is worth.

Writes eval/multiturn_eval_report.json (gitignored).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from foundry_setup import initialize_manager, load_model_with_webgpu_fallback  # noqa: E402
from chat_history import rewrite_query_with_history  # noqa: E402
from config import APP_NAME, CHAT_MODEL, EMBEDDING_MODEL  # noqa: E402
from retrieval import (  # noqa: E402
    INDEX_PATH,
    RERANK_GATE,
    TOP_K,
    build_bm25,
    load_index,
    retrieve_reranked,
    tokenize,
)

EVAL_SET_PATH = REPO_ROOT / "eval" / "multiturn_eval_set.json"
REPORT_PATH = REPO_ROOT / "eval" / "multiturn_eval_report.json"


def hit_at_k(results, relevant_substrings: list[str]) -> bool:
    fragments = [fragment.lower() for fragment in relevant_substrings]
    for result in results[:TOP_K]:
        text = str(result.record.get("text", "")).lower()
        if any(fragment in text for fragment in fragments):
            return True
    return False


def retrieve(query: str, records, bm25_index, client):
    response = client.generate_embedding(query)
    return retrieve_reranked(
        query,
        response.data[0].embedding,
        tokenize(query),
        records,
        bm25_index=bm25_index,
    )


def main() -> None:
    if not INDEX_PATH.exists():
        raise SystemExit(
            f"Missing index: {INDEX_PATH.as_posix()}. Run `python src/ingest.py` first."
        )

    with EVAL_SET_PATH.open(encoding="utf-8") as handle:
        cases: list[dict[str, Any]] = json.load(handle)

    records = load_index()
    bm25_index = build_bm25(records)
    manager = initialize_manager(APP_NAME)

    embedding_model = None
    chat_model = None
    rows: list[dict[str, Any]] = []
    try:
        embedding_model, embedding_status = load_model_with_webgpu_fallback(
            manager, EMBEDDING_MODEL, lambda _p: None
        )
        print(f"Embedding model loaded: {embedding_status.model_id}")
        embedding_client = embedding_model.get_embedding_client()

        chat_model, chat_status = load_model_with_webgpu_fallback(
            manager, CHAT_MODEL, lambda _p: None
        )
        print(f"Chat model loaded: {chat_status.model_id}")
        chat_client = chat_model.get_chat_client()

        for case in cases:
            follow_up = str(case["follow_up"])
            history = list(case["history"])

            rewritten = rewrite_query_with_history(chat_client, follow_up, history)
            rewrite_lower = rewritten.lower()
            rewrite_ok = any(
                str(term).lower() in rewrite_lower
                for term in case["expected_rewrite_terms"]
            )

            rewritten_results, rewritten_score = retrieve(
                rewritten, records, bm25_index, embedding_client
            )
            raw_results, raw_score = retrieve(
                follow_up, records, bm25_index, embedding_client
            )

            row = {
                "id": case["id"],
                "lang": case.get("lang", "en"),
                "follow_up": follow_up,
                "rewritten_query": rewritten,
                "rewrite_ok": rewrite_ok,
                "rewritten": {
                    "hit": hit_at_k(rewritten_results, case["relevant_substrings"]),
                    "best_rerank_score": rewritten_score,
                    "above_gate": rewritten_score >= RERANK_GATE,
                },
                "raw": {
                    "hit": hit_at_k(raw_results, case["relevant_substrings"]),
                    "best_rerank_score": raw_score,
                    "above_gate": raw_score >= RERANK_GATE,
                },
            }
            rows.append(row)
            print(f"{case['id']}")
            print(f"  follow-up : {follow_up}")
            print(f"  rewritten : {rewritten}  (topic recovered? {'yes' if rewrite_ok else 'no'})")
            print(
                f"  rewritten retrieval: hit@{TOP_K}={'yes' if row['rewritten']['hit'] else 'no'} "
                f"score={rewritten_score:.3f}  |  raw follow-up: "
                f"hit@{TOP_K}={'yes' if row['raw']['hit'] else 'no'} score={raw_score:.3f}"
            )
            print()
    finally:
        if embedding_model is not None:
            embedding_model.unload()
        if chat_model is not None:
            chat_model.unload()

    total = len(rows)
    summary = {
        "total": total,
        "rewrite_topic_recovered": sum(1 for row in rows if row["rewrite_ok"]),
        "rewritten_hits": sum(1 for row in rows if row["rewritten"]["hit"]),
        "rewritten_above_gate": sum(1 for row in rows if row["rewritten"]["above_gate"]),
        "raw_hits": sum(1 for row in rows if row["raw"]["hit"]),
        "raw_above_gate": sum(1 for row in rows if row["raw"]["above_gate"]),
    }
    print("=== Multi-turn rewrite eval ===")
    print(f"Topic recovered in rewrite: {summary['rewrite_topic_recovered']}/{total}")
    print(
        f"Retrieval hit@{TOP_K}: rewritten {summary['rewritten_hits']}/{total} "
        f"vs raw follow-up {summary['raw_hits']}/{total}"
    )
    print(
        f"Above gate: rewritten {summary['rewritten_above_gate']}/{total} "
        f"vs raw follow-up {summary['raw_above_gate']}/{total}"
    )

    with REPORT_PATH.open("w", encoding="utf-8") as handle:
        json.dump({"summary": summary, "cases": rows}, handle, ensure_ascii=False, indent=2)
    print(f"Report written: {REPORT_PATH.as_posix()}")


if __name__ == "__main__":
    main()
