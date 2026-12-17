from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.models.litellm_provider import LiteLLMProvider
from app.models.schemas import Message, ModelRequest

SCHEMA = {
    "type": "object",
    "properties": {
        "severity": {
            "type": "string",
            "enum": ["low", "high"],
        },
    },
    "required": ["severity"],
    "additionalProperties": False,
}


def make_response():
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"severity": "high"}'
                ),
                finish_reason="stop",
            ),
        ],
        usage=SimpleNamespace(
            prompt_tokens=20,
            completion_tokens=10,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [True, False])
async def test_native_json_parameter(native):
    provider = LiteLLMProvider(
        model="ollama_chat/qwen3.5:4b",
        native_json_schema=native,
        thinking=False,
    )

    request = ModelRequest(
        messages=[
            Message(role="user", content="Classify this finding")
        ],
        response_schema=SCHEMA,
    )

    with patch(
        "app.models.litellm_provider.acompletion",
        new_callable=AsyncMock,
    ) as mock_completion:
        mock_completion.return_value = make_response()

        await provider.generate(request)

        kwargs = mock_completion.await_args.kwargs

        if native:
            assert kwargs["response_format"]["type"] == "json_schema"
            assert kwargs["response_format"]["json_schema"]["schema"] == SCHEMA
        else:
            assert "response_format" not in kwargs
