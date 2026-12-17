
import json
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from app.models.base import ModelProvider
from app.models.exceptions import (
    ModelRequestError,
    ModelStructuredOutputError,
)
from app.models.schemas import Message, ModelRequest, ModelResponse, ModelUsage


def parse_and_validate(
    content: str,
    validator: Draft202012Validator,
) -> Any:
    """Parse model output and validate its JSON structure."""
    data = json.loads(content)
    validator.validate(data)
    return data
def build_total_usage(
    input_tokens: int,
    output_tokens: int,
    input_known: bool,
    output_known: bool,
) -> ModelUsage:
    return ModelUsage(
        input_tokens=(
            input_tokens if input_known else None
        ),
        output_tokens=(
            output_tokens if output_known else None
        ),
    )


async def generate_structured(
    provider: ModelProvider,
    request: ModelRequest,
) -> tuple[Any, ModelResponse]:
    """Generate validated JSON, allowing one repair attempt."""

    if request.response_schema is None:
        raise ModelRequestError(
            "A response_schema is required"
        )

    schema = request.response_schema

    # Reject invalid schemas before spending API tokens.
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ModelRequestError("Invalid JSON Schema") from exc
    validator = Draft202012Validator(schema)

    instructions = (
        "Return ONLY a valid JSON value matching this schema. "
        "Do not include Markdown fences or explanations.\n"
        f"{json.dumps(schema)}"
    )

    messages = [
        Message(role="system", content=instructions),
        *request.messages,
    ]
    total_input_tokens = 0
    total_output_tokens = 0
    input_usage_known = True
    output_usage_known = True
    for attempt in range(2):
        current_request = request.model_copy(
            update={"messages": messages}
        )

        response = await provider.generate(current_request)
        
        if response.usage.input_tokens is None:
            input_usage_known = False
        else:
            total_input_tokens += response.usage.input_tokens

        if response.usage.output_tokens is None:
            output_usage_known = False
        else:
            total_output_tokens += response.usage.output_tokens


        try:
            data = parse_and_validate(
                response.content,
                validator,
            )
            total_usage = ModelUsage(
                    input_tokens=(
                        total_input_tokens if input_usage_known else None
                    ),
                    output_tokens=(
                        total_output_tokens if output_usage_known else None
                    ),
                )

            final_response = response.model_copy(
                update={"usage": total_usage}
            )

            return data, final_response

        except (json.JSONDecodeError, ValidationError) as exc:
            if attempt == 1:
                total_usage = build_total_usage(
                    total_input_tokens,
                    total_output_tokens,
                    input_usage_known,
                    output_usage_known,
                )

                raise ModelStructuredOutputError(
                    "Model returned invalid JSON after one repair attempt",
                    usage=total_usage,
                    attempts=attempt + 1,
                ) from exc


            # Ask the model to correct its previous response.
            messages = [
                *messages,
                Message(
                    role="assistant",
                    content=response.content[:2000],
                ),
                Message(
                    role="user",
                    content=(
                        "Your previous response was invalid.\n"
                        f"Validation error: {str(exc)[:500]}\n"
                        "Return the corrected JSON only. "
                        "Follow the original schema exactly."
                    ),
                ),
            ]

    raise ModelStructuredOutputError(
        "Structured output generation failed"
    )
