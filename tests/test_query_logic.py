from query_logic import (
    abstention_answer,
    direct_grounded_answer,
    is_abstention_text,
    is_turkish_query,
    retrieval_query_for_rerank,
)


def test_turkish_detection_by_diacritics_and_markers():
    assert is_turkish_query("UDS 0x19 servisi ne işe yarar?")
    assert is_turkish_query("checksum nedir")
    assert not is_turkish_query("What does UDS service 0x19 do?")


def test_turkish_query_maps_to_english_retrieval_query():
    assert retrieval_query_for_rerank("UDS 0x19 servisi ne işe yarar?") == (
        "What does UDS service 0x19 do?"
    )
    assert retrieval_query_for_rerank(
        "ECU calibration block flash edilirken checksum ne işe yarar?"
    ) == "What is the role of a checksum when flashing an ECU calibration block?"


def test_english_query_passes_through_unchanged():
    query = "What is RequestDownload used for in UDS?"
    assert retrieval_query_for_rerank(query) == query


def test_unknown_turkish_topic_keeps_original_query():
    query = "CAN bus çerçevesi nedir?"
    assert retrieval_query_for_rerank(query) == query


def test_direct_answer_language_follows_query_language():
    turkish = direct_grounded_answer("UDS 0x19 servisi ne işe yarar?")
    english = direct_grounded_answer("What does UDS service 0x19 do?")
    assert turkish and "kullanılır" in turkish
    assert english and "is used to read" in english
    assert direct_grounded_answer("What is CAN FD?") is None


def test_abstention_answer_matches_abstention_detector():
    for query in (
        "What is the seed/key recovery algorithm for Simos18?",
        "Simos18 seed/key recovery algoritması nedir?",
        "What is the capital of France?",
        "Bugün hava nasıl?",
    ):
        assert is_abstention_text(abstention_answer(query))
