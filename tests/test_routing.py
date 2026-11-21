import asyncio
from contextlib import asynccontextmanager

import httpx
from test_streaming import serve, streaming

from chat_bridge.routing import StaticRouter, http_upstream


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
