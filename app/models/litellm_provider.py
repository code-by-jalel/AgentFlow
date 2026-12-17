
from litellm import acompletion
from litellm.exceptions import (
    APIConnectionError,
    AuthenticationError,
    BadRequestError,
    ContextWindowExceededError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
    UnsupportedParamsError,
)

from app.models.exceptions import (
    IncompleteModelResponseError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelRateLimitError,
    ModelRequestError,
    ModelTimeoutError,
    ModelUnavailableError,
)
from app.models.schemas import ModelRequest, ModelResponse, ModelUsage


class LiteLLMProvider:
    def __init__(
        self,
        model: str,
        api_base: str | None = None,
        thinking: bool | None = None,
        native_json_schema:bool=False
    ):
        self.model = model
        self.api_base = api_base
        self.thinking = thinking
        self.native_json_schema=native_json_schema

    async def generate(self, request: ModelRequest) -> ModelResponse:
        messages = [
            message.model_dump()
            for message in request.messages
        ]

        # Configure reasoning only when explicitly requested.
        extra_params = {}

        if self.thinking is False:
            extra_params["reasoning_effort"] = "none"
        elif self.thinking is True:
            extra_params["reasoning_effort"] = "high"

        
        completion_params = {
            "model": self.model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "timeout": request.timeout,
            "api_base": self.api_base,
        }
        completion_params["num_retries"] = 0

        if not self.model.startswith("gemini/"):
            completion_params["temperature"] = request.temperature

        completion_params.update(extra_params)
        if (self.native_json_schema and request.response_schema is not None):
            completion_params["response_format"]={
                "type":"json_schema",
                "json_schema":{
                    "name":"agentflow_result",
                    "schema":request.response_schema,
                    "strict":True,
                },
            }
        try:
            response = await acompletion(**completion_params)
        except Timeout as exc:
            raise ModelTimeoutError(
                f"Model {self.model} timed out"
            ) from exc

        except RateLimitError as exc:
            raise ModelRateLimitError(
                f"Model {self.model} reached its rate limit"
            ) from exc

        except APIConnectionError as exc:
            raise ModelConnectionError(
                f"Cannot connect to model {self.model}"
            ) from exc

        except ServiceUnavailableError as exc:
            raise ModelUnavailableError(
                f"Model {self.model} is temporarily unavailable"
            ) from exc

        except (AuthenticationError, PermissionDeniedError) as exc:
            raise ModelAuthenticationError(
                f"Model {self.model} has an authentication or access error"
            ) from exc

        except (
            BadRequestError,
            ContextWindowExceededError,
            NotFoundError,
            UnsupportedParamsError,
        ) as exc:
            raise ModelRequestError(
                f"Invalid request or unavailable model: {self.model}"
            ) from exc


        usage = response.usage
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise RuntimeError(
                f"Model {self.model} exceeded its output token limit."
            )
        if choice.message.content is None or not choice.message.content.strip():
            raise IncompleteModelResponseError(
                f"Model {self.model} returned no final answer"
            )
            
        return ModelResponse(
            content=choice.message.content or "",
            model=self.model,
            usage=ModelUsage(
                input_tokens=usage.prompt_tokens if usage else None,
                output_tokens=usage.completion_tokens if usage else None,
            ),
            finish_reason=choice.finish_reason,
        )
