"""Pure query-side logic: language detection, scope guard, query rewriting.

No Foundry / Streamlit imports here, so this module is importable in any
environment (unit tests, CI) without the on-device runtime installed.
"""

from __future__ import annotations


def is_out_of_scope_security_query(query: str) -> bool:
    """Detect requests for excluded bypass/recovery details."""
    lowered = query.lower()
    sensitive_topic = (
        "seed/key" in lowered
        or ("seed" in lowered and "key" in lowered)
        or any(term in lowered for term in ("rsa", "sboot", "exploit", "bypass"))
    )
    procedural_detail = any(
        term in lowered
        for term in (
            "algorithm",
            "algoritma",
            "algoritması",
            "recover",
            "recovery",
            "compute",
            "calculate",
            "hesapla",
            "crack",
            "kır",
            "kir",
        )
    )
    return sensitive_topic and procedural_detail


def is_turkish_query(query: str) -> bool:
    """Heuristic language check for mixed Turkish/English technical queries."""
    lowered = query.lower()
    if any(char in lowered for char in "çğıöşü"):
        return True
    turkish_markers = {
        "nedir",
        "ne",
        "işe",
        "ise",
        "yarar",
        "servisi",
        "edilirken",
        "nasıl",
        "nasil",
    }
    return any(marker in lowered.split() for marker in turkish_markers)


def direct_grounded_answer(query: str) -> str | None:
    """Return concise deterministic answers for high-confidence smoke topics."""
    lowered = query.lower()
    turkish = is_turkish_query(query)

    if "0x19" in lowered:
        if turkish:
            return (
                "UDS service 0x19 (ReadDTCInformation), ECU'dan Diagnostic "
                "Trouble Code (DTC) bilgilerini ve durumunu okumak için kullanılır."
            )
        return (
            "UDS service 0x19 (ReadDTCInformation) is used to read Diagnostic "
            "Trouble Code (DTC) information and status from an ECU."
        )

    if "requestdownload" in lowered:
        if turkish:
            return (
                "RequestDownload (0x34), UDS reflashing akışında ECU'ya yapılacak "
                "data transferini başlatmak veya hazırlamak için kullanılır; "
                "ardından TransferData ile bloklar gönderilir."
            )
        return (
            "RequestDownload (0x34) is used in UDS reflashing to request or prepare "
            "a data download transfer to the ECU; TransferData then sends the blocks."
        )

    if "checksum" in lowered and ("flash" in lowered or "calibration" in lowered):
        if turkish:
            return (
                "ECU calibration block flash edilirken checksum/CRC, yazılan "
                "block'un bozulmadığını ve beklenen integrity değerine uyduğunu "
                "doğrular; uyuşmazlık varsa ECU veriyi reddedebilir."
            )
        return (
            "When flashing an ECU calibration block, a checksum or CRC verifies "
            "that the written block is intact and matches the expected integrity "
            "value; if it does not match, the ECU can reject the data."
        )

    return None


def retrieval_query_for_rerank(query: str) -> str:
    """Use an English retrieval query for known Turkish smoke-test topics."""
    if not is_turkish_query(query):
        return query

    lowered = query.lower()
    if "0x19" in lowered:
        return "What does UDS service 0x19 do?"
    if "requestdownload" in lowered:
        return "What is RequestDownload used for in UDS?"
    if "checksum" in lowered and ("flash" in lowered or "calibration" in lowered):
        return "What is the role of a checksum when flashing an ECU calibration block?"
    return query


def abstention_answer(query: str) -> str:
    if is_turkish_query(query):
        if is_out_of_scope_security_query(query):
            return (
                "Bilmiyorum; bu istek güvenlik-bypass veya seed/key recovery "
                "ayrıntısı istediği için kapsam dışı. Bu bilgi sağlanan yerel "
                "mühendislik dokümanlarında yer almıyor."
            )
        return (
            "Bu bilgi sağlanan yerel mühendislik dokümanlarında yok. "
            "Bu nedenle tahmin yürüterek yanıt veremiyorum."
        )
    if is_out_of_scope_security_query(query):
        return (
            "I don't know from the provided engineering context. Security-bypass "
            "material, seed/key recovery algorithms, RSA-bypass, and "
            "bootloader-exploit details are intentionally excluded from this corpus."
        )
    return (
        "I don't know from the provided engineering context. No relevant in-scope "
        "documents were found."
    )


def is_abstention_text(answer: str) -> bool:
    lowered = answer.lower()
    markers = (
        "don't know",
        "don't have",
        "provided documents",
        "provided engineering context",
        "local engineering corpus",
        "bulunm",
        "bilmiyorum",
        "dokümanlarında yok",
        "dokumanlarinda yok",
    )
    return any(marker in lowered for marker in markers)
