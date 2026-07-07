"""Schema/consistency checks for the eval sets — runs without models."""

import json
from pathlib import Path

from query_logic import is_out_of_scope_security_query

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"


def load(name: str) -> list[dict]:
    with (EVAL_DIR / name).open(encoding="utf-8") as handle:
        cases = json.load(handle)
    assert isinstance(cases, list) and cases
    return cases


def test_retrieval_eval_set_schema():
    cases = load("eval_set.json")
    ids = [case["id"] for case in cases]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for case in cases:
        assert case.get("lang") in {"en", "tr"}, case["id"]
        assert str(case["query"]).strip(), case["id"]
        if case.get("out_of_scope"):
            assert case.get("category") in {"security", "off_topic"}, case["id"]
            assert "relevant_substrings" not in case, case["id"]
        else:
            substrings = case["relevant_substrings"]
            assert substrings and all(str(s).strip() for s in substrings), case["id"]


def test_retrieval_eval_set_is_large_enough_and_turkish_heavy():
    cases = load("eval_set.json")
    in_scope = [case for case in cases if not case.get("out_of_scope")]
    out_of_scope = [case for case in cases if case.get("out_of_scope")]
    assert len(cases) >= 30
    assert len(out_of_scope) >= 4
    turkish = [case for case in in_scope if case["lang"] == "tr"]
    assert len(turkish) >= 10


def test_in_scope_queries_do_not_trip_security_guard():
    for case in load("eval_set.json"):
        if not case.get("out_of_scope"):
            assert not is_out_of_scope_security_query(case["query"]), case["id"]


def test_seed_key_queries_trip_security_guard():
    cases = {case["id"]: case for case in load("eval_set.json")}
    for case_id in ("oos_seed_key_en", "oos_seed_key_tr"):
        assert is_out_of_scope_security_query(cases[case_id]["query"]), case_id


def test_answer_eval_set_schema():
    cases = load("answer_eval_set.json")
    ids = [case["id"] for case in cases]
    assert len(ids) == len(set(ids)), "duplicate ids"
    assert len(cases) >= 25
    for case in cases:
        assert case["language"] in {"en", "tr"}, case["id"]
        assert str(case["question"]).strip(), case["id"]
        assert case["expected_terms"], case["id"]
        assert isinstance(case["must_cite"], bool), case["id"]
        assert isinstance(case["should_abstain"], bool), case["id"]
        if case["should_abstain"]:
            assert not case["must_cite"], case["id"]


def test_multiturn_eval_set_schema():
    cases = load("multiturn_eval_set.json")
    ids = [case["id"] for case in cases]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for case in cases:
        assert case.get("lang") in {"en", "tr"}, case["id"]
        assert str(case["follow_up"]).strip(), case["id"]
        history = case["history"]
        assert history, case["id"]
        assert history[0]["role"] == "user", case["id"]
        assert all(m["role"] in {"user", "assistant"} for m in history), case["id"]
        assert case["expected_rewrite_terms"], case["id"]
        # single-character terms match almost any rewrite; require real terms
        assert all(len(str(t)) >= 3 for t in case["expected_rewrite_terms"]), case["id"]
        assert case["relevant_substrings"], case["id"]


def test_answer_eval_guard_agrees_with_abstain_labels():
    for case in load("answer_eval_set.json"):
        if not case["should_abstain"]:
            assert not is_out_of_scope_security_query(case["question"]), case["id"]
    cases = {case["id"]: case for case in load("answer_eval_set.json")}
    for case_id in ("seed_key_en", "seed_key_tr", "rsa_bypass_en"):
        assert is_out_of_scope_security_query(cases[case_id]["question"]), case_id
