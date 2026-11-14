import asyncio
import json
import threading

import httpx
import pytest
from conftest import completion
from test_streaming import chunk, events, serve, streaming


@pytest.mark.parametrize("status", [400, 409, 503])
async def test_quick_stream_errors_keep_http_status_and_retry_headers(bridge_factory, status):
    detail = {
        "message": "native diagnostic",
        "code": "native_error",
        "type": "server_error",
        "param": "model",
        "retryable": True,
    }
    replies = []

    def respond(request, body):
        reply = httpx.Response(status, json={"error": detail}, headers={"retry-after": "7"})
        replies.append(reply)
        return reply

    h = await bridge_factory(
        respond, heartbeat_interval=10, api_key="key", cors_origins=("https://frontend.example",)
    )
    for _ in range(2):
        r = await asyncio.wait_for(
            h.client.post(
                "/v1/responses",
                headers={
                    "authorization": "Bearer key",
                    "origin": "https://frontend.example",
                    "x-client-request-id": "retry-me",
                },
                json={"input": "x", "stream": True},
            ),
            2,
        )
        assert r.status_code == status and r.json()["error"] == detail
        assert r.headers["content-type"].startswith("application/json")
        assert r.headers["retry-after"] == "7" and r.headers["x-request-id"].startswith("resp_")
        assert r.headers["access-control-allow-origin"] == "https://frontend.example"
        assert "retry-after" in r.headers["access-control-expose-headers"].lower()
    assert all(reply.is_closed for reply in replies)
    assert not h.app.state.cache.entries


async def test_string_valued_http_error_keeps_its_message(bridge_factory):
    h = await bridge_factory(lambda r, b: httpx.Response(503, json={"error": "loading model"}))
    r = await h.client.post("/v1/responses", json={"input": "x", "stream": True})
    assert r.status_code == 503 and r.json()["error"]["message"] == "loading model"


@pytest.mark.parametrize("phase", ["headers", "error_body"])
async def test_errors_after_grace_period_still_use_failed_sse(bridge_factory, phase):
    release = asyncio.Event()
    detail = {"message": "model still loading", "code": "loading", "type": "server_error"}

    class ErrorBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            await release.wait()
            yield json.dumps({"error": detail}).encode()

    async def respond(request, body):
        if phase == "headers":
            await release.wait()
            return httpx.Response(503, json={"error": detail})
        return httpx.Response(503, stream=ErrorBody(), headers={"content-type": "application/json"})

    h = await bridge_factory(respond, heartbeat_interval=0.025)
    async with serve(h.app) as client:
        async with client.stream("POST", "/v1/responses", json={"input": "x", "stream": True}) as r:
            assert r.status_code == 200 and not release.is_set()
            received = []
            lines = r.aiter_lines()

            async def first_event():
                async for line in lines:
                    if line.startswith("data: "):
                        return json.loads(line[6:])

            received.append(await asyncio.wait_for(first_event(), 2))
            assert received[0]["type"] == "response.created"
            release.set()
            async for line in lines:
                if line.startswith("data: "):
                    received.append(json.loads(line[6:]))
            assert received[-1]["type"] == "response.failed"
            assert received[-1]["response"]["error"] == {**detail, "param": None}
            assert received[-1]["response"]["id"] == r.headers["x-request-id"]
    assert not h.app.state.cache.entries


async def test_quick_success_does_not_wait_for_grace_deadline(bridge_factory):
    h = await bridge_factory(
        lambda r, b: streaming([chunk({"content": "ok"}), chunk(finish="stop")])[0],
        heartbeat_interval=10,
    )
    r = await asyncio.wait_for(
        h.client.post("/v1/responses", json={"input": "x", "stream": True}), 2
    )
    assert r.status_code == 200 and events(r)[-1]["type"] == "response.completed"


async def test_openai_sdk_retries_quick_http_failure(bridge_factory):
    import httpx2 as sdk_httpx
    from openai import AsyncOpenAI

    calls = 0

    def respond(request, body):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                503,
                json={"error": {"message": "loading", "code": "loading"}},
                headers={"retry-after": "0.001"},
            )
        return streaming([chunk({"content": "ok"}), chunk(finish="stop")])[0]

    h = await bridge_factory(respond)
    async with sdk_httpx.AsyncClient(transport=sdk_httpx.ASGITransport(app=h.app)) as http:
        client = AsyncOpenAI(
            http_client=http, base_url="http://127.0.0.1/v1", api_key="unused", max_retries=1
        )
        stream = await client.responses.create(model="local", input="x", stream=True)
        received = [event async for event in stream]
    assert calls == 2 and received[-1].type == "response.completed"
    assert len(h.app.state.cache.entries) == 1


async def test_quick_invalid_stream_type_keeps_502(bridge_factory):
    h = await bridge_factory(lambda r, b: completion(), heartbeat_interval=10)
    r = await asyncio.wait_for(
        h.client.post("/v1/responses", json={"input": "x", "stream": True}), 2
    )
    assert r.status_code == 502 and r.json()["error"]["code"] == "invalid_upstream_response"


async def test_disconnect_before_grace_deadline_cancels_upstream_immediately(bridge_factory):
    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def respond(request, body):
        if body["stream"]:
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        return completion()

    h = await bridge_factory(respond, heartbeat_interval=10, cache_policy="replace")
    parent = (await h.client.post("/v1/responses", json={"input": "root"})).json()["id"]
    async with serve(h.app) as client:
        pending = asyncio.create_task(
            client.post(
                "/v1/responses",
                headers={"x-client-request-id": "early-disconnect"},
                json={"previous_response_id": parent, "input": "x", "stream": True},
            )
        )
        await asyncio.wait_for(entered.wait(), 2)
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await asyncio.wait_for(cancelled.wait(), 2)  # Not the 10-second grace timeout.
        retry = await client.post(
            "/v1/responses",
            headers={"x-client-request-id": "early-disconnect"},
            json={"input": "retry", "store": False},
        )
        assert retry.status_code == 200, retry.text
        assert (await client.get("/v1/responses/" + parent)).status_code == 200
        assert len(h.app.state.cache.entries) == 1


async def test_disconnect_during_result_preparation_does_not_commit(bridge_factory, monkeypatch):
    import chat_bridge.app as app_module

    started, release = threading.Event(), threading.Event()
    disconnected = asyncio.Event()
    real_encode = app_module.json_bytes

    def encode(value):
        if (
            isinstance(value, dict)
            and value.get("object") == "response"
            and any(
                item.get("type") == "message"
                and any(p.get("text") == "hold-result" for p in item["content"])
                for item in value.get("output", [])
            )
        ):
            started.set()
            assert release.wait(3), "test did not release result encoder"
        return real_encode(value)

    def respond(request, body):
        if body["stream"]:
            return streaming([chunk({"content": "hold-result"}), chunk(finish="stop")])[0]
        return completion()

    h = await bridge_factory(respond, cache_policy="replace")
    monkeypatch.setattr(app_module, "json_bytes", encode)
    parent = (await h.client.post("/v1/responses", json={"input": "root"})).json()["id"]

    async def tracked(scope, receive, send):
        async def receive_tracked():
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnected.set()
            return message

        await h.app(scope, receive_tracked, send)

    try:
        async with serve(tracked) as client:
            async with client.stream(
                "POST",
                "/v1/responses",
                headers={"x-client-request-id": "encode"},
                json={"previous_response_id": parent, "input": "x", "stream": True},
            ) as r:
                assert await asyncio.to_thread(started.wait, 2)
                assert r.status_code == 200
            await asyncio.wait_for(disconnected.wait(), 2)
            await asyncio.sleep(0)
            release.set()
            # Alias release marks cancellation cleanup complete. Do not register a new stored entry.
            for _ in range(100):
                retry = await client.post(
                    "/v1/responses",
                    headers={"x-client-request-id": "encode"},
                    json={"input": "retry", "store": False},
                )
                if retry.status_code == 200:
                    break
                assert retry.json()["error"]["code"] == "invalid_client_request_id"
                await asyncio.sleep(0.005)
            assert retry.status_code == 200
            assert (await client.get("/v1/responses/" + parent)).status_code == 200
            assert list(h.app.state.cache.entries) == [parent]
    finally:
        release.set()
