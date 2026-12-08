import asyncio
import json
import httpx
from httpx_sse import aconnect_sse

SERVER_URL = "http://localhost:8000/invocations"


def make_payload(text: str, conversation_id: str = "123", stream: bool = False) -> dict:
    return {
        "input": [{"role": "user", "content": text}],
        "context": {"conversation_id": conversation_id, "user_id": "456"},
        "stream": stream,
    }


async def demo_stream(client: httpx.AsyncClient, payload: dict) -> None:
    """Turn 1: print each SSE event as it arrives."""
    async with aconnect_sse(client, "POST", SERVER_URL, json=payload) as event_source:
        async for sse in event_source.aiter_sse():
            if sse.data == "[DONE]":
                break
            event = json.loads(sse.data)
            if "error" in event:
                raise RuntimeError(f"Server error mid-stream: {event['error']}")
            if event.get("type") == "response.output_text.delta":
                print(event["type"], "\t", event["delta"])
            else:
                print(event.get("type"), "\t", event.get("item"))


async def demo_invoke(client: httpx.AsyncClient, payload: dict) -> None:
    """Turn 2: one JSON response."""
    response = await client.post(SERVER_URL, json=payload)
    response.raise_for_status()
    print(json.dumps(response.json(), indent=2))


async def main():
    async with httpx.AsyncClient(timeout=60.0) as client:
        # Turn 1: streaming
        await demo_stream(
            client,
            make_payload(
                "What's the monthly payment on a $500k mortgage at 5% over 25 years?",
                stream=True,
            ),
        )

        print("=" * 20)

        # Turn 2: non-streaming, same conversation_id
        await demo_invoke(client, make_payload("What's the amount you just calculated?"))


if __name__ == "__main__":
    asyncio.run(main())