
import asyncio

import httpx


async def main():
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            "http://localhost:11434/api/chat",
            json={
                "model": "qwen3.5:4b",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Explain the danger of eval() "
                            "in exactly two sentences."
                        ),
                    }
                ],
                "think": False,
                "stream": False,
                "options": {
                    "num_predict": 256,
                },
            },
        )

        response.raise_for_status()
        data = response.json()

        print("ANSWER:", data["message"].get("content"))
        print("THINKING:", data["message"].get("thinking"))
        print("OUTPUT TOKENS:", data.get("eval_count"))
        print("FINISH REASON:", data.get("done_reason"))


if __name__ == "__main__":
    asyncio.run(main())
