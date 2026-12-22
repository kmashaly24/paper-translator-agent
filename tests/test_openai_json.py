from types import SimpleNamespace

from helpers.config import Settings
from stores.llm.providers.OpenAIProvider import OpenAIProvider, extract_json_payload


def test_extract_json_payload_from_fenced_text() -> None:
    raw = """```json
{"name": "GRU", "ok": true}
```"""
    assert extract_json_payload(raw) == '{"name": "GRU", "ok": true}'


class _FakeCompletions:
    def __init__(self) -> None:
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        message = SimpleNamespace(content="OK")
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])


class _FakeClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions())


def test_openai_provider_disables_reasoning() -> None:
    client = _FakeClient()
    provider = OpenAIProvider(
        Settings(
            openai_api_key="ollama",
            openai_base_url="https://example.test/v1",
            openai_disable_reasoning=True,
        ),
        client=client,
    )
    assert provider.generate_text("Reply with OK") == "OK"
    assert client.chat.completions.kwargs["reasoning_effort"] == "none"
    assert client.chat.completions.kwargs["extra_body"] == {"think": False}
