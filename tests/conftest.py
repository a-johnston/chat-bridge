import inspect
import json
from contextlib import AsyncExitStack
from dataclasses import dataclass, field

import httpx
import pytest

from chat_bridge import Settings, create_app


def completion(message=None, finish="stop", **extras):
    return {
        "id": "chatcmpl-test",
        "model": "local",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": message or {"role": "assistant", "content": "Hello"},
                "finish_reason": finish,
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 3,
            "total_tokens": 13,
            "prompt_tokens_details": {"cached_tokens": 7},
        },
        **extras,
    }


@dataclass
class Harness:
    client: httpx.AsyncClient
    app: object
    requests: list = field(default_factory=list)


@pytest.fixture
async def bridge_factory():
    async with AsyncExitStack() as stack:

        async def factory(responder=None, *, router=None, **settings):
            captured = []
            starting = True

            async def handle(request):
                if starting:
                    return httpx.Response(200, json={"data": []})
                payload = json.loads(request.content) if request.content else None
                captured.append((request, payload))
                result = responder(request, payload) if responder else completion()
                if inspect.isawaitable(result):
                    result = await result
                return (
                    result
                    if isinstance(result, httpx.Response)
                    else httpx.Response(200, json=result)
                )

            upstream = await stack.enter_async_context(
                httpx.AsyncClient(
                    transport=httpx.MockTransport(handle), base_url="http://backend/v1"
                )
            )
            app = create_app(
                Settings(upstream_url="http://backend/v1", model="local", **settings),
                upstream,
                router=router,
            )
            await stack.enter_async_context(app.router.lifespan_context(app))
            starting = False
            client = await stack.enter_async_context(
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
                )
            )
            return Harness(client, app, captured)

        yield factory
