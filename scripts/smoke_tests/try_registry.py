
import asyncio

from app.models.registry import get_model
from app.models.schemas import Message, ModelRequest


async def main():
    provider = get_model("local_fast")

    request = ModelRequest(
        messages=[
            Message(
                role="user",
                content="What is FastAPI? Answer in one sentence.",
            )
        ],
        max_tokens=256,
        timeout=120.0,
    )

    response = await provider.generate(request)

    print("MODEL:", response.model)
    print("ANSWER:", response.content)
    print("USAGE:", response.usage)


if __name__ == "__main__":
    asyncio.run(main())
