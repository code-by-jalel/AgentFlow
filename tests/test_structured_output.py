
from unittest.mock import AsyncMock

import pytest

from app.models.exceptions import ModelStructuredOutputError
from app.models.schemas import (
    Message,
    ModelRequest,
    ModelResponse,
    ModelUsage,
)
from app.models.structured_output import generate_structured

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


def make_response(content: str) -> ModelResponse:
    return ModelResponse(
        content=content,
        model="test-response",
        usage=ModelUsage(
            input_tokens=10,
            output_tokens=20,
        ),
        finish_reason="stop",
    )


def make_request() -> ModelRequest:
    return ModelRequest(
        messages=[
            Message(role="user", content="Classify a finding")
        ],
        response_schema=SCHEMA,
    )


@pytest.mark.asyncio
async def test_valid_json_needs_one_call():
    provider = AsyncMock()
    provider.generate.return_value = make_response(
        '{"severity": "high"}'
    )

    data, _ = await generate_structured(provider, make_request())

    assert data == {"severity": "high"}
    assert provider.generate.await_count == 1


@pytest.mark.asyncio
async def test_invalid_json_is_repaired():
    provider = AsyncMock()
    provider.generate.side_effect = [
        make_response('{"severity": "extreme"}'),
        make_response('{"severity": "low"}'),
    ]

    data, _ = await generate_structured(provider, make_request())

    assert data == {"severity": "low"}
    assert provider.generate.await_count == 2


@pytest.mark.asyncio
async def test_repair_fails_after_two_calls():
    provider = AsyncMock()
    provider.generate.return_value = make_response(
        '{"severity": "extreme"}'
    )

    with pytest.raises(ModelStructuredOutputError):
        await generate_structured(provider, make_request())

    assert provider.generate.await_count == 2

@pytest.mark.asyncio
async def test_repair_aggregates_usage():
    provider = AsyncMock()
    provider.generate.side_effect = [
        make_response('{"severity": "invalid"}'),
        make_response('{"severity": "high"}'),
    ]

    data, response = await generate_structured(
        provider,
        make_request(),
    )

    assert data == {"severity": "high"}
    assert provider.generate.await_count == 2

    # make_response() uses 10 input and 20 output tokens
    assert response.usage.input_tokens == 20
    assert response.usage.output_tokens == 40


@pytest.mark.asyncio
async def test_failed_repair_preserves_usage():
    provider = AsyncMock()

    provider.generate.side_effect = [
        make_response('{"severity": "invalid"}'),
        make_response('{"severity": "still_invalid"}'),
    ]

    with pytest.raises(
        ModelStructuredOutputError
    ) as exc_info:
        await generate_structured(
            provider,
            make_request(),
        )

    error = exc_info.value

    assert error.attempts == 2
    assert error.usage.input_tokens == 20
    assert error.usage.output_tokens == 40
    assert provider.generate.await_count == 2
