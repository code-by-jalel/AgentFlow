import asyncio
import os

from dotenv import load_dotenv

from app.models.litellm_provider import LiteLLMProvider
from app.models.schemas import Message, ModelRequest


async def main():
    load_dotenv()
    
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is missing")
    provider = LiteLLMProvider(model="gemini/gemini-3.5-flash-lite")
    request = ModelRequest(
        messages=[
            Message(role="system",
                    content="You are a concise Python code reviewer"
                    ),
            Message(role="user",
                    content="Explain why eval() on untrusted input is dangerous in 3 sentences")
            ],
        temperature=0.0,
        max_tokens=1024,
        timeout=120.0
    )
    response = await provider.generate(request)
    print("MODEL:", response.model)
    print("ANSWER:", response.content)
    print("USAGE:", response.usage)
    print("FINISH REASON:", response.finish_reason)
if __name__ == "__main__":
    asyncio.run(main())