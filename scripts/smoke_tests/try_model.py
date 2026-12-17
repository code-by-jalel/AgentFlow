import asyncio

from app.models.litellm_provider import LiteLLMProvider
from app.models.schemas import Message, ModelRequest


async def main():
    provider = LiteLLMProvider(
        model="ollama_chat/qwen3.5:4b",
        api_base="http://localhost:11434",
        thinking=False,
    )
    request = ModelRequest(
        messages=[Message(role="system",content="You are a Python code reviewer"),Message(role="user",content="explain why using eval() on untrusted input is dangerous")],
        temperature=0.0,
        max_tokens=1024,
        timeout=120.0
    )
    response = await provider.generate(request)
    print("MODEL:", response.model)
    print("ANSWER:", response.content)
    print("USAGE:", response.usage)
    print("FINISH REASON:", response.finish_reason)
if __name__=="__main__":
    asyncio.run(main())