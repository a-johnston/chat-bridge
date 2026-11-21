import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest
from test_streaming import serve, streaming

from chat_bridge.routing import Reasoning, StaticRouter, http_upstream


async def test_disconnect_cancels_acquisition(bridge_factory):
    entered, released = asyncio.Event(), asyncio.Event()

    class Loading(StaticRouter):
        @asynccontextmanager
        async def acquire(self, model):
            entered.set()
            try:
                await asyncio.Event().wait()
                yield self.target
            finally:
                released.set()

    router = Loading(http_upstream("generic", "http://backend/v1"))
    h = await bridge_factory(router=router)
    async with serve(h.app) as client:
        pending = asyncio.create_task(client.post("/v1/responses", json={"input": "hi"}))
        await asyncio.wait_for(entered.wait(), 2)
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await asyncio.wait_for(released.wait(), 2)
        assert not h.requests


async def test_stream_lease_and_targeted_interrupt(bridge_factory):
    entered, released = asyncio.Event(), asyncio.Event()

    class Router(StaticRouter):
        @asynccontextmanager
        async def acquire(self, model):
            try:
                yield self.target
            finally:
                released.set()

    class Slow(httpx.AsyncByteStream):
        async def __aiter__(self):
            entered.set()
            await asyncio.Event().wait()
            yield b""

    def backend(request, payload):
        if request.url.path.endswith("answer_now"):
            return {"request_id": payload["request_id"]}
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Slow())

    router = Router(http_upstream("basalt", "http://backend/v1", "native"))
    h = await bridge_factory(backend, router=router)
    async with serve(h.app) as client:
        async with client.stream(
            "POST",
            "/v1/responses",
            headers={"x-client-request-id": "live"},
            json={"model": "preset", "input": "hi", "stream": True},
        ) as stream:
            await asyncio.wait_for(entered.wait(), 2)
            assert not released.is_set()
            assert h.requests[0][1]["model"] == "native"
            interrupt = await client.post("/v1/answer_now", json={"request_id": "live"})
            assert interrupt.json()["request_id"] == stream.headers["x-request-id"]
            assert (
                await client.post("/v1/answer_now", json={"request_id": "other"})
            ).status_code == 404
        await asyncio.wait_for(released.wait(), 2)


async def test_chat_stream_reports_public_model(bridge_factory):
    router = StaticRouter(http_upstream("generic", "http://backend/v1", "native"))
    h = await bridge_factory(
        lambda *_: streaming([{"model": "native", "choices": []}])[0], router=router
    )
    reply = await h.client.post("/v1/chat/completions", json={"model": "public", "stream": True})
    assert h.requests[0][1]["model"] == "native"
    assert reply.content == b'data: {"model":"public","choices":[]}\n\ndata: [DONE]\n\n'


class Thinking(StaticRouter):
    """Levels for the model "thinker"; any other model forwards its effort unchanged."""

    def __init__(self, target):
        super().__init__(target)
        self.acquired = 0
        self.levels = Reasoning(
            {
                "none": {"chat_template_kwargs": {"enable_thinking": False}},
                "low": {
                    "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"}
                },
            },
            "low",
        )

    def reasoning(self, model):
        return self.levels if model == "thinker" else None

    @asynccontextmanager
    async def acquire(self, model):
        self.acquired += 1
        yield self.target


async def test_router_reasoning_levels(bridge_factory):
    router = Thinking(http_upstream("generic", "http://backend/v1", "native"))
    h = await bridge_factory(router=router)
    reply = await h.client.post("/v1/responses", json={"model": "thinker", "input": "hi"})
    assert reply.json()["reasoning"] == {"effort": "low"}
    body = h.requests[-1][1]
    assert body["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
    assert "reasoning_effort" not in body and body["model"] == "native"

    await h.client.post(
        "/v1/responses",
        json={
            "model": "thinker",
            "input": "hi",
            "reasoning": {"effort": "none"},
            "backend_options": {"chat_template_kwargs": {"preserve_thinking": True}, "top_k": 20},
        },
    )
    body = h.requests[-1][1]
    assert body["chat_template_kwargs"] == {"enable_thinking": False, "preserve_thinking": True}
    assert body["top_k"] == 20

    await h.client.post(
        "/v1/chat/completions",
        json={"model": "thinker", "messages": [], "reasoning_effort": "none"},
    )
    body = h.requests[-1][1]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in body and body["model"] == "native"

    await h.client.post(
        "/v1/responses", json={"model": "other", "input": "hi", "reasoning": {"effort": "max"}}
    )
    assert h.requests[-1][1]["reasoning_effort"] == "max"
    await h.client.post("/v1/chat/completions", json={"model": "other", "reasoning_effort": "max"})
    assert h.requests[-1][1]["reasoning_effort"] == "max"


@pytest.mark.parametrize(
    ("path", "body", "param"),
    [
        ("/v1/responses", {"reasoning": {"effort": "high"}}, "reasoning.effort"),
        ("/v1/responses", {"reasoning": {"effort": ""}}, "reasoning.effort"),
        (
            "/v1/responses",
            {"backend_options": {"chat_template_kwargs": {"enable_thinking": True}}},
            "backend_options.chat_template_kwargs.enable_thinking",
        ),
        (
            "/v1/responses",
            {"backend_options": {"chat_template_kwargs": True}},
            "backend_options.chat_template_kwargs",
        ),
        ("/v1/responses", {"tools": [{"type": "web_search"}]}, "tools[0]"),
        ("/v1/chat/completions", {"reasoning_effort": "high"}, "reasoning_effort"),
        ("/v1/chat/completions", {"reasoning_effort": 1}, "reasoning_effort"),
        (
            "/v1/chat/completions",
            {"chat_template_kwargs": {"enable_thinking": True}},
            "chat_template_kwargs.enable_thinking",
        ),
    ],
)
async def test_router_reasoning_rejected_before_acquire(bridge_factory, path, body, param):
    router = Thinking(http_upstream("generic", "http://backend/v1", "native"))
    h = await bridge_factory(router=router)
    base = {"input": "hi"} if path == "/v1/responses" else {"messages": []}
    reply = await h.client.post(path, json={"model": "thinker", **base, **body})
    assert reply.status_code == 400, reply.text
    assert reply.json()["error"]["param"] == param
    assert router.acquired == 0 and not h.requests


@pytest.mark.parametrize(
    ("levels", "default", "message"),
    [
        ({}, "low", "nonempty names"),
        ({"low": {}}, "high", "not a level"),
        ({"low": "low"}, "low", "must be an object"),
        ({"low": {"max_tokens": 1}}, "low", "cannot set max_tokens"),
        ({"low": {"temperature": 0.6}}, "low", "cannot set temperature"),
        ({"low": {"budget": float("nan")}}, "low", "JSON values"),
    ],
)
def test_reasoning_validation(levels, default, message):
    with pytest.raises(ValueError, match=message):
        Reasoning(levels, default)
    assert Reasoning({"low": {"reasoning_effort": "low"}}, "low").default == "low"
