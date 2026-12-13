
from litellm import acompletion

from app.models.schemas import ModelRequest, ModelResponse, ModelUsage


class LiteLLMProvider:
    def __init__(
        self,
        model: str,
        api_base: str | None = None,
        thinking: bool | None = None,
    ):
        self.model = model
        self.api_base = api_base
        self.thinking = thinking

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

        if not self.model.startswith("gemini/"):
            completion_params["temperature"] = request.temperature

        completion_params.update(extra_params)

        response = await acompletion(**completion_params)


        usage = response.usage
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise RuntimeError(
                f"Model {self.model} exceeded its output token limit."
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
