from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.models.exceptions import ModelRequestError
from app.models.litellm_provider import LiteLLMProvider


class ModelConfig(BaseModel):
    model_config=ConfigDict(frozen=True)
    provider:Literal[
        "ollama",
        "gemini",
        "groq",
        "openrouter",
    ]
    model_id:str
    free:bool
    api_base:str|None=None
    thinking:bool|None=None
    native_json_schema: bool = False
MODELS={
    "local_fast":ModelConfig(
        provider="ollama",
        model_id="ollama_chat/qwen3.5:4b",
        free=True,
        api_base="http://localhost:11434",
        thinking=False
    ),
    "cloud_analysis":ModelConfig(
        provider="gemini",
        model_id="gemini/gemini-3.5-flash-lite",
        free=True
    ),
    "cloud_fast":ModelConfig(
        provider="groq",
        model_id="groq/openai/gpt-oss-20b",
        free=True
    ),
    "cloud_qwen":ModelConfig(
        provider="groq",
        model_id="groq/qwen/qwen3.8-27b",
        free=True
    ),
    "cloud_fallback":ModelConfig(
        provider="openrouter",
        model_id="openrouter/openrouter/free",
        free=True
    )
}
def get_model(
    name:str,
    free_only: bool=True,
)->LiteLLMProvider:
    config=MODELS.get(name)
    if config is None:
        raise ModelRequestError(
            f"Unknown model configuration: {name}"
        )
    if free_only and not config.free:
        raise ModelRequestError(
            f"Model {name} is not approved for free-only mode"
        )
    return LiteLLMProvider(
        model=config.model_id,
        api_base=config.api_base,
        thinking=config.thinking,
        native_json_schema=config.native_json_schema
    )