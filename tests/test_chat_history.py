from chat_history import (
    history_transcript,
    recent_history,
    rewrite_query_with_history,
)


def _turns(n: int) -> list[dict[str, str]]:
    messages = []
    for i in range(n):
        messages.append({"role": "user", "content": f"q{i}"})
        messages.append({"role": "assistant", "content": f"a{i}"})
    return messages


def test_recent_history_keeps_last_three_exchanges_oldest_first():
    messages = _turns(5)
    window = recent_history(messages)
    assert len(window) == 6
    assert window[0] == {"role": "user", "content": "q2"}
    assert window[-1] == {"role": "assistant", "content": "a4"}


def test_recent_history_empty_and_short_conversations():
    assert recent_history([]) == []
    short = _turns(1)
    assert recent_history(short) == short


def test_history_transcript_labels_speakers():
    transcript = history_transcript(_turns(1))
    assert transcript == "User: q0\nAssistant: a0"


class _FailingClient:
    def complete_streaming_chat(self, messages):
        raise RuntimeError("model unavailable")


class _ScriptedClient:
    """Streams a scripted rewrite, including Foundry-style empty chunks."""

    def __init__(self, pieces):
        self._pieces = pieces

    def complete_streaming_chat(self, messages):
        class Delta:
            def __init__(self, content):
                self.content = content

        class Choice:
            def __init__(self, content):
                self.delta = Delta(content)

        class Chunk:
            def __init__(self, choices):
                self.choices = choices

        yield Chunk([])  # empty-choices guard must skip this
        for piece in self._pieces:
            yield Chunk([Choice(piece)])


def test_rewrite_without_history_returns_query_unchanged():
    assert rewrite_query_with_history(_FailingClient(), "what?", []) == "what?"


def test_rewrite_falls_back_to_raw_query_on_model_failure():
    history = _turns(1)
    assert rewrite_query_with_history(_FailingClient(), "what?", history) == "what?"


def test_rewrite_uses_first_line_and_strips_quotes():
    history = _turns(1)
    client = _ScriptedClient(['"What does UDS service 0x19 return?"\n', "extra explanation"])
    rewritten = rewrite_query_with_history(client, "what does it return?", history)
    assert rewritten == "What does UDS service 0x19 return?"


def test_rewrite_empty_model_output_falls_back():
    history = _turns(1)
    client = _ScriptedClient(["   \n"])
    assert rewrite_query_with_history(client, "and then?", history) == "and then?"
