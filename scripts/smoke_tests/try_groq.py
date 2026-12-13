
import asyncio
import os

from dotenv import load_dotenv

from app.models.litellm_provider import LiteLLMProvider
from app.models.schemas import Message, ModelRequest


async def main():
    load_dotenv()

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is missing")

    provider = LiteLLMProvider(
        model="groq/qwen/qwen3.8-27b",
    )

    request = ModelRequest(
        messages=[
            Message(
                role="system",
                content="You are a concise Python code reviewer.",
            ),
            Message(
                role="user",
                content=(
                    "Explain the security risk of using "
                    "eval() on untrusted input in two sentences."
                ),
            ),
        ],
        temperature=0.0,
        max_tokens=1024,
        timeout=60.0,
    )

    response = await provider.generate(request)

    print("MODEL:", response.model)
    print("ANSWER:", response.content)
    print("USAGE:", response.usage)
    print("FINISH REASON:", response.finish_reason)


if __name__ == "__main__":
    asyncio.run(main())
