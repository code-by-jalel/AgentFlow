
import pytest

from app.models.exceptions import ModelRequestError
from app.models.registry import (
    MODELS,
    ModelConfig,
    get_model,
)


def test_known_model():
    provider = get_model("local_fast")

    assert provider.model == "ollama_chat/qwen3.5:4b"
    assert provider.thinking is False


def test_unknown_model():
    with pytest.raises(ModelRequestError):
        get_model("unknown_model")


def test_paid_model_is_blocked(monkeypatch):
    monkeypatch.setitem(
        MODELS,
        "paid_test",
        ModelConfig(
            provider="gemini",
            model_id="gemini/paid-test-model",
            free=False,
        ),
    )

    with pytest.raises(ModelRequestError):
        get_model("paid_test", free_only=True)


def test_paid_model_requires_explicit_permission(monkeypatch):
    monkeypatch.setitem(
        MODELS,
        "paid_test",
        ModelConfig(
            provider="gemini",
            model_id="gemini/paid-test-model",
            free=False,
        ),
    )

    provider = get_model("paid_test", free_only=False)

    assert provider.model == "gemini/paid-test-model"
