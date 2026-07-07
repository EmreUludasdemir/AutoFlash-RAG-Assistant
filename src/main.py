"""AutoFlash RAG Assistant - Week 3 hybrid retrieval query app.

Loads data/index.json, embeds each user query with Foundry Local, retrieves
source chunks with dense + BM25 Reciprocal Rank Fusion, and asks an on-device
chat model to answer with citations.
"""

from __future__ import annotations

import logging

from config import APP_NAME, CHAT_MODEL, EMBEDDING_MODEL, configure_logging
from foundry_setup import initialize_manager, load_model_with_webgpu_fallback
from query_logic import (  # noqa: F401  (re-exported for app.py / eval scripts)
    abstention_answer,
    direct_grounded_answer,
    is_abstention_text,
    is_out_of_scope_security_query,
    is_turkish_query,
    retrieval_query_for_rerank,
)
from retrieval import (
    INDEX_PATH,
    RERANK_GATE,
    build_bm25,
    format_context,
    format_sources,
    load_index,
    retrieve_reranked,
    source_label,
    tokenize,
)

logger = logging.getLogger(__name__)


def main():
    configure_logging()
    if not INDEX_PATH.exists():
        logger.error(
            "Missing index: %s. Run `python src/ingest.py` first.",
            INDEX_PATH.as_posix(),
        )
        return

    records = load_index()
    bm25_index = build_bm25(records)
    logger.info("Loaded %d indexed chunks from %s.", len(records), INDEX_PATH.as_posix())
    logger.info("Built BM25 index.")

    # Initialize the SDK and register GPU EPs when available.
    manager = initialize_manager(APP_NAME)

    # Load embedding model for query embeddings only
    embedding_model, embedding_status = load_model_with_webgpu_fallback(
        manager,
        EMBEDDING_MODEL,
        lambda p: print(f"\rDownloading embedding model: {p:.1f}%", end="", flush=True),
    )
    print()
    logger.info(
        "Embedding model loaded: %s (%s/%s)",
        embedding_status.model_id,
        embedding_status.device,
        embedding_status.execution_provider,
    )
    embedding_client = embedding_model.get_embedding_client()

    # Load chat model
    chat_model, chat_status = load_model_with_webgpu_fallback(
        manager,
        CHAT_MODEL,
        lambda p: print(f"\rDownloading chat model: {p:.1f}%", end="", flush=True),
    )
    print()
    logger.info(
        "Chat model loaded: %s (%s/%s)",
        chat_status.model_id,
        chat_status.device,
        chat_status.execution_provider,
    )
    if chat_status.used_fallback and chat_status.errors:
        logger.warning("GPU load failed; using CPU fallback.")
    chat_client = chat_model.get_chat_client()

    print("\nModels loaded. Ready for questions. Type 'quit' to exit.\n")

    # Interactive query loop
    while True:
        query = input("Question: ").strip()
        if not query or query.lower() == "quit":
            break

        retrieval_query = retrieval_query_for_rerank(query)
        query_response = embedding_client.generate_embedding(retrieval_query)
        query_embedding = query_response.data[0].embedding
        results, best_score = retrieve_reranked(
            retrieval_query,
            query_embedding,
            tokenize(retrieval_query),
            records,
            bm25_index=bm25_index,
        )
        language_instruction = (
            "The user's question is in Turkish. Answer in Turkish."
            if is_turkish_query(query)
            else "The user's question is in English. Answer in English."
        )
        should_abstain = best_score < RERANK_GATE
        decision = "abstained" if should_abstain else "answered"
        logger.info(
            "Confidence: best_rerank_score=%.3f (gate=%s) -> %s",
            best_score,
            RERANK_GATE,
            decision,
        )

        if should_abstain:
            logger.info("Retrieved sources: none")
            messages = [
                {
                    "role": "system",
                    "content": (
                        f"{language_instruction} No relevant in-scope documents "
                        "were found in the local engineering corpus. Do not answer "
                        "from outside knowledge. Tell the user that you don't have "
                        "that information in the provided documents. Keep it concise."
                    ),
                },
                {"role": "user", "content": query},
            ]

            answer_parts = []
            for chunk in chat_client.complete_streaming_chat(messages):
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content
                if content:
                    answer_parts.append(content)
            answer_text = "".join(answer_parts).strip()
            if is_out_of_scope_security_query(query) or not is_abstention_text(answer_text):
                answer_text = abstention_answer(query)
            print(f"Answer: {answer_text}\n")
            continue

        context = format_context(results)
        sources = format_sources(results)

        logger.info(
            "Retrieved sources: %s",
            "; ".join(source_label(result.record) for result in results),
        )

        if is_out_of_scope_security_query(query):
            print(
                "Answer: I don't know from the provided engineering context. "
                "Security-bypass material, seed/key recovery algorithms, RSA-bypass, "
                "and bootloader-exploit details are intentionally excluded from this corpus."
            )
            print(f"Sources: {sources}\n")
            continue

        direct_answer = direct_grounded_answer(query)
        if direct_answer:
            print(f"Answer: {direct_answer}")
            print(f"Sources: {sources}\n")
            continue

        messages = [
            {
                "role": "system",
                "content": (
                    f"{language_instruction} Give a thorough, well-structured, "
                    "technically precise answer grounded only in the provided "
                    "context. Explain the relevant service flow, roles, constraints, "
                    "and terminology when the context supports it. Cite the source "
                    "file(s) you used at the end as `Sources: <source list>`. "
                    "If the context does not contain the answer, say that the "
                    "provided context does not contain the information rather than "
                    "using outside knowledge. "
                    "When the question names an exact identifier or service such as "
                    "0x19 or RequestDownload, focus only on context about that exact "
                    "identifier or service and ignore unrelated identifiers. Do not "
                    "invent protocols, transports, or examples that are not in context. "
                    "If the user asks in Turkish, answer in Turkish while keeping "
                    "technical terms like UDS, DTC, checksum, RequestDownload, "
                    "TransferData, ECU, and calibration in English when useful.\n\n"
                    f"Context:\n{context}"
                ),
            },
            {"role": "user", "content": query},
        ]

        print("Answer: ", end="", flush=True)
        answer_parts = []
        for chunk in chat_client.complete_streaming_chat(messages):
            if not chunk.choices:
                continue
            content = chunk.choices[0].delta.content
            if content:
                answer_parts.append(content)
                print(content, end="", flush=True)
        answer_text = "".join(answer_parts)
        if "Sources:" not in answer_text:
            print()
            print(f"Sources: {sources}", end="", flush=True)
        print("\n")

    # Clean up
    embedding_model.unload()
    chat_model.unload()
    logger.info("Models unloaded. Done!")


if __name__ == "__main__":
    main()
