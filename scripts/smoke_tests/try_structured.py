
import asyncio

from app.models.registry import get_model
from app.models.schemas import Message, ModelRequest
from app.models.structured_output import generate_structured

FINDING_SCHEMA = {
    "type": "object",
    "properties": {
        "file": {"type": "string"},
        "line": {"type": "integer", "minimum": 1},
        "severity": {
            "type": "string",
            "enum": ["low", "medium", "high", "critical"],
        },
        "description": {"type": "string"},
    },
    "required": ["file", "line", "severity", "description"],
    "additionalProperties": False,
}


async def main():
    """provider = LiteLLMProvider(
        model="ollama_chat/qwen3.5:4b",
        api_base="http://localhost:11434",
        thinking=False,
        native_json_schema=True,
    )"""
    #provider=get_model("cloud_analysis")
    
    provider=get_model("cloud_fast")
    provider.native_json_schema=False
    """provider=get_model("cloud_qwen")
    provider=get_model("cloud_fallback")"""
    

    request = ModelRequest(
        messages=[
            Message(
                role="user",
                content=(
                    "Create one illustrative security finding "
                    "for app/main.py at line 42 involving eval(). "
                    "This is synthetic test data, not a real audit."
                ),
            )
        ],
        response_schema=FINDING_SCHEMA,
        max_tokens=512,
        timeout=120.0,
    )

    data, response = await generate_structured(
        provider,
        request,
    )

    print("VALIDATED FINDING:", data)
    print("MODEL:", response.model)
    print("USAGE:", response.usage)
    print("FINISH REASON:", response.finish_reason)


if __name__ == "__main__":
    asyncio.run(main())
