"""Ретраи/таймаут complete_once на моках (без сети): 429/5xx, on_retry, LLM_TIMEOUT."""

import pytest

from src.analysis import llm


class _FakeResponse:
    def __init__(self, content: str):
        message = type("Msg", (), {"content": content})()
        self.choices = [type("Choice", (), {"message": message})()]


class _FakeCompletions:
    def __init__(self, outcomes):
        self._outcomes = list(outcomes)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _FakeClient:
    def __init__(self, outcomes):
        self.chat = type("Chat", (), {"completions": _FakeCompletions(outcomes)})()


def _patch_llm(monkeypatch, outcomes):
    monkeypatch.setattr(
        llm, "load_raw",
        lambda: {"api_key": "k", "model": "m", "base_url": "", "provider": "Custom"},
    )
    client = _FakeClient(outcomes)
    monkeypatch.setattr(llm, "_client_and_model", lambda: (client, "m"))
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: sleeps.append(seconds))
    return client, sleeps


def test_complete_once_retries_transient_error_with_callback(monkeypatch):
    outcomes = [RuntimeError("429 rate limit exceeded"), _FakeResponse("ok")]
    client, sleeps = _patch_llm(monkeypatch, outcomes)
    retries: list[tuple] = []
    result = llm.complete_once(
        "prompt", on_retry=lambda *args: retries.append(args), timeout=5,
    )
    assert result == "ok"
    assert sleeps == [1.0]
    assert retries == [(1, 3, 1.0, "429 rate limit")]
    calls = client.chat.completions.calls
    assert len(calls) == 2
    assert calls[0]["timeout"] == 5  # таймаут передан в SDK


def test_complete_once_retries_twice_with_backoff_then_fails(monkeypatch):
    outcomes = [RuntimeError("503 service unavailable")] * 3
    client, sleeps = _patch_llm(monkeypatch, outcomes)
    retries: list[tuple] = []
    with pytest.raises(RuntimeError):
        llm.complete_once("prompt", on_retry=lambda *args: retries.append(args))
    assert sleeps == [1.0, 3.0]
    assert [r[0] for r in retries] == [1, 2]
    assert all(r[1] == 3 for r in retries)
    assert len(client.chat.completions.calls) == 3


def test_complete_once_does_not_retry_client_error(monkeypatch):
    client, sleeps = _patch_llm(monkeypatch, [RuntimeError("400 bad request")])
    with pytest.raises(RuntimeError):
        llm.complete_once("prompt")
    assert sleeps == []
    assert len(client.chat.completions.calls) == 1


def test_resolve_timeout_default_and_env(monkeypatch):
    monkeypatch.delenv("LLM_TIMEOUT", raising=False)
    assert llm._resolve_timeout(None) == 60.0
    monkeypatch.setenv("LLM_TIMEOUT", "12.5")
    assert llm._resolve_timeout(None) == 12.5
    assert llm._resolve_timeout(3) == 3.0
