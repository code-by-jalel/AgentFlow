from unittest.mock import AsyncMock, patch

import pytest
from litellm.exceptions import RateLimitError

from app.models.exceptions import (
    ModelRateLimitError,
)
from app.models.litellm_provider import LiteLLMProvider
from app.models.schemas import Message, ModelRequest


@pytest.mark.asyncio
async def test_rate_limit_is_normalized():
    provider = LiteLLMProvider(
        model="ollama_chat/qwen3.5:4b",
    )

    request = ModelRequest(
        messages=[
            Message(role="user", content="Hello")
        ]
    )

    error = RateLimitError(
        message="Too many requests",
        model="qwen3.5:4b",
        llm_provider="ollama",
    )

    with patch(
        "app.models.litellm_provider.acompletion",
        new_callable=AsyncMock,
    ) as mock_completion:
        mock_completion.side_effect = error

        with pytest.raises(ModelRateLimitError) as exc_info:
            await provider.generate(request)

    assert exc_info.value.retryable is True
    assert mock_completion.await_count == 1
