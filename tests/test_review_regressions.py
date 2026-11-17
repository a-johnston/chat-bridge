import asyncio
import gzip
import json

import httpx
import pytest
from conftest import completion
from test_streaming import chunk, events, serve, streaming


@pytest.mark.parametrize("phase", ["headers", "comments", "empty_chunks"])
async def test_typed_heartbeats_during_upstream_waits(bridge_factory, phase):
    release = asyncio.Event()
    closed = asyncio.Event()

    class Slow(httpx.AsyncByteStream):
        async def __aiter__(self):
            while not release.is_set():
                if phase == "empty_chunks":
                    yield b"data: " + json.dumps(chunk()).encode() + b"\n\n"
                else:
                    yield b": keep-alive\n\n"
                await asyncio.sleep(0.005)
            yield b"data: " + json.dumps(chunk({"content": "done"})).encode() + b"\n\n"
            yield b"data: " + json.dumps(chunk(finish="stop")).encode() + b"\n\n"

        async def aclose(self):
            closed.set()

    async def respond(request, body):
        if phase == "headers":
            await release.wait()
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Slow())

    h = await bridge_factory(respond, heartbeat_interval=0.03)
    async with serve(h.app) as client:
        async with client.stream("POST", "/v1/responses", json={"input": "x", "stream": True}) as r:
            received = []
            lines = r.aiter_lines()

            async def heartbeat():
                async for line in lines:
                    if line.startswith("data: "):
                        received.append(json.loads(line[6:]))
                        if len([e for e in received if e["type"] == "response.in_progress"]) >= 2:
                            return received[-1]

            ping = await asyncio.wait_for(heartbeat(), 2)
            assert not release.is_set()
            assert ping["response"]["id"] == r.headers["x-request-id"]
            assert ping["response"]["status"] == "in_progress"
            assert ping["response"]["output"] == []
            release.set()
            async for line in lines:
                if line.startswith("data: "):
                    received.append(json.loads(line[6:]))
            assert received[-1]["type"] == "response.completed"
            assert [e["sequence_number"] for e in received] == list(range(len(received)))
            assert (
                "".join(e["delta"] for e in received if e["type"] == "response.output_text.delta")
                == "done"
            )
        await asyncio.wait_for(closed.wait(), 2)


async def test_disconnect_during_header_wait_cleans_up_alias_and_preserves_parent(bridge_factory):
    cancelled = asyncio.Event()

    async def respond(request, body):
        if body["stream"]:
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        return completion()

    h = await bridge_factory(respond, heartbeat_interval=0.02)
    parent = (await h.client.post("/v1/responses", json={"input": "root"})).json()["id"]
    async with serve(h.app) as client:
        async with client.stream(
            "POST",
            "/v1/responses",
            headers={"x-client-request-id": "chosen"},
            json={"previous_response_id": parent, "input": "x", "stream": True},
        ) as r:

            async def heartbeat():
                count = 0
                async for line in r.aiter_lines():
                    if (
                        line.startswith("data: ")
                        and json.loads(line[6:])["type"] == "response.in_progress"
                    ):
                        count += 1
                        if count == 2:
                            return

            await asyncio.wait_for(heartbeat(), 2)
        await asyncio.wait_for(cancelled.wait(), 2)
        assert (await client.get("/v1/responses/" + parent)).status_code == 200
        r = await client.post(
            "/v1/responses", headers={"x-client-request-id": "chosen"}, json={"input": "retry"}
        )
        assert r.status_code == 200, r.text


@pytest.mark.parametrize("transport", ["sse", "http"])
async def test_stream_errors_preserve_backend_diagnostics(bridge_factory, transport):
    detail = {
        "message": "engine died; the next request restarts it",
        "type": "server_error",
        "code": "engine_died",
        "param": "model",
        "retryable": True,
        "state": "failed",
    }

    def respond(request, body):
        if transport == "sse":
            return streaming([chunk({"content": "partial"}), {"error": detail}])[0]
        return httpx.Response(503, json={"error": detail})

    h = await bridge_factory(respond)
    r = await h.client.post("/v1/responses", json={"input": "x", "stream": True})
    if transport == "http":
        assert r.status_code == 503  # Quick HTTP failures arrive before the stream opens.
        assert r.json()["error"] == detail
    else:
        assert r.status_code == 200  # Errors inside SSE still belong to the SSE stream.
        es = events(r)
        assert es[0]["type"] == "response.created" and es[-1]["type"] == "response.failed"
        assert es[-1]["response"]["error"] == detail
    assert not h.app.state.cache.nodes


async def test_funnel_browser_path_over_real_http(bridge_factory):
    h = await bridge_factory(
        lambda r, b: streaming([chunk({"content": "ok"}), chunk(finish="stop")])[0],
        api_key="key",
        profile="basalt",
        cors_origins=("https://frontend.example",),
    )
    headers = {
        "host": "chat.example.ts.net",
        "x-forwarded-for": "203.0.113.42",
        "origin": "https://frontend.example",
    }
    async with serve(h.app) as client:
        r = await client.post("/v1/responses", headers=headers, json={"input": "x"})
        assert r.status_code == 401 and not h.requests
        r = await client.options(
            "/v1/responses",
            headers={
                **headers,
                "access-control-request-method": "POST",
                "access-control-request-headers": "authorization,content-encoding",
            },
        )
        assert r.status_code == 200 and not h.requests
        headers["authorization"] = "Bearer key"
        r = await client.post(
            "/v1/responses",
            headers=headers,
            json={
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_file", "file_url": "http://127.0.0.1:18181/health"}
                        ],
                    }
                ]
            },
        )
        assert r.status_code == 400 and not h.requests
        payload = {
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}],
                }
            ],
            "stream": True,
        }
        r = await client.post(
            "/v1/responses",
            headers={**headers, "content-encoding": "gzip"},
            content=gzip.compress(json.dumps(payload).encode()),
        )
        assert r.status_code == 200 and events(r)[-1]["type"] == "response.completed"
        assert r.headers["access-control-allow-origin"] == "https://frontend.example"
        assert "x-request-id" in r.headers["access-control-expose-headers"].lower()
        assert h.requests[0][0].headers["x-forwarded-for"] == "127.0.0.1"
        assert "authorization" not in h.requests[0][0].headers


async def test_default_lru_supports_regenerate_from_parent(bridge_factory):
    h = await bridge_factory()
    parent = (await h.client.post("/v1/responses", json={"input": "root"})).json()["id"]
    for text in ("first", "regenerate", "edited input"):
        r = await h.client.post(
            "/v1/responses", json={"previous_response_id": parent, "input": text}
        )
        assert r.status_code == 200, r.text
        assert (await h.client.get("/v1/responses/" + parent)).status_code == 200
    cache = (await h.client.get("/props")).json()["bridge"]["cache"]
    assert cache == {"max_branches": 256, "max_bytes": 256 * 1024 * 1024}


async def test_upstream_and_request_limits_are_independent(bridge_factory):
    h = await bridge_factory(
        lambda r, b: completion({"role": "assistant", "content": "x" * 2000}),
        max_body_bytes=128,
        max_upstream_bytes=8192,
    )
    r = await h.client.post("/v1/responses", json={"input": "x"})
    assert r.status_code == 200, r.text
    h = await bridge_factory(
        lambda r, b: completion({"role": "assistant", "content": "x" * 2000}),
        max_body_bytes=8192,
        max_upstream_bytes=128,
    )
    r = await h.client.post("/v1/responses", json={"input": "x"})
    assert r.status_code == 502 and r.json()["error"]["code"] == "upstream_response_too_large"


async def test_known_oversized_history_fails_before_inference(bridge_factory):
    h = await bridge_factory(cache_bytes=3000)
    parent = (await h.client.post("/v1/responses", json={"input": "root"})).json()["id"]
    r = await h.client.post(
        "/v1/responses", json={"previous_response_id": parent, "input": "x" * 4000, "stream": True}
    )
    assert r.status_code == 413 and r.json()["error"]["code"] == "cache_entry_too_large"
    assert len(h.requests) == 1
    assert (await h.client.get("/v1/responses/" + parent)).status_code == 200


async def test_unpredictable_generated_cache_overflow_completes_explicitly_unstored(
    bridge_factory,
):
    def respond(request, body):
        if not body["stream"]:
            return completion()
        return streaming([chunk({"content": "x" * 4000}), chunk(finish="stop")])[0]

    h = await bridge_factory(respond, cache_bytes=3000)
    parent = (await h.client.post("/v1/responses", json={"input": "root"})).json()["id"]
    r = await h.client.post(
        "/v1/responses", json={"previous_response_id": parent, "input": "x", "stream": True}
    )
    es = events(r)
    assert any(e["type"] == "response.output_text.delta" for e in es)
    # The generated reply is kept for the client, marked unstored so it resends the history.
    assert es[-1]["type"] == "response.completed"
    assert es[-1]["response"]["store"] is False
    assert (await h.client.get("/v1/responses/" + es[-1]["response"]["id"])).status_code == 404
    assert (await h.client.get("/v1/responses/" + parent)).status_code == 200
