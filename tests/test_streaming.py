import asyncio
import json
import socket
from contextlib import asynccontextmanager

import httpx
import pytest
import uvicorn
from conftest import completion


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    async def aclose(self):
        self.closed = True


def chunk(delta=None, finish=None, **extra):
    choice = {"index": 0, "delta": delta or {}, "finish_reason": finish}
    if "logprobs" in extra:
        choice["logprobs"] = extra.pop("logprobs")
    return {"id": "chatcmpl-stream", "choices": [choice], **extra}


def streaming(values):
    # Split every record across transport boundaries, use CRLF, include a heartbeat comment.
    raw = (
        b": ping\r\n\r\n"
        + b"".join(b"data: " + json.dumps(v).encode() + b"\r\n\r\n" for v in values)
        + b"data: [DONE]\n\n"
    )
    stream = Chunks([raw[i : i + 7] for i in range(0, len(raw), 7)])
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream), stream


def events(response):
    return [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
    ]


async def test_stream_lifecycle_logprobs_calls_and_replay(bridge_factory):
    lp = {"token": "Hi", "logprob": -0.1, "bytes": [72, 105], "top_logprobs": []}
    response, stream = streaming(
        [
            chunk({"role": "assistant", "content": ""}),
            chunk({"reasoning_content": "Need tools"}, logprobs={"reasoning_content": [lp]}),
            chunk({"content": "Hi"}, logprobs={"content": [lp]}),
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "tool-a",
                            "type": "function",
                            "function": {"name": "read", "arguments": ""},
                        }
                    ]
                }
            ),
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": 1,
                            "id": "tool-b",
                            "type": "function",
                            "function": {"name": "write", "arguments": "{"},
                        }
                    ]
                }
            ),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]}),
            chunk(
                {
                    "tool_calls": [
                        {"index": 0, "function": {"arguments": "}"}},
                        {"index": 1, "function": {"arguments": "}"}},
                    ]
                },
                logprobs={"tool_calls": [{"index": 0, "content": [lp]}]},
            ),
            chunk(finish="tool_calls"),
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 10,
                    "total_tokens": 17,
                    "completion_tokens_details": {"reasoning_tokens": 5},
                },
            },
        ]
    )
    turn = 0

    def respond(r, b):
        nonlocal turn
        turn += 1
        return response if turn == 1 else completion()

    h = await bridge_factory(respond)
    r = await h.client.post(
        "/v1/responses",
        json={"input": "x", "stream": True, "include": ["message.output_text.logprobs"]},
    )
    assert r.status_code == 200
    es = events(r)
    assert [e["sequence_number"] for e in es] == list(range(len(es)))
    assert [e["type"] for e in es[:2]] == ["response.created", "response.in_progress"]
    assert es[-1]["type"] == "response.completed"
    final = es[-1]["response"]
    assert stream.closed
    assert final["id"] == r.headers["x-request-id"] == es[0]["response"]["id"]
    assert final["usage"]["output_tokens_details"]["reasoning_tokens"] == 5
    calls = [o for o in final["output"] if o["type"] == "function_call"]
    assert len(calls) == 2 and all(c["arguments"] == "{}" for c in calls)
    assert next(o for o in final["output"] if o["type"] == "reasoning")["content"][0][
        "logprobs"
    ] == [lp]
    assert next(o for o in final["output"] if o["type"] == "message")["content"][0]["logprobs"] == [
        lp
    ]
    assert next(c for c in calls if c["call_id"] == "tool-a")["logprobs"] == [lp]
    for call in calls:
        added = next(
            e
            for e in es
            if e["type"] == "response.output_item.added" and e["item"]["id"] == call["id"]
        )
        assert added["item"]["arguments"] == "" and added["item"]["call_id"] == call["call_id"]
        assert (
            "".join(
                e["delta"]
                for e in es
                if e["type"] == "response.function_call_arguments.delta"
                and e["item_id"] == call["id"]
            )
            == "{}"
        )
    assert h.requests[0][1]["stream_options"] == {"include_usage": True}
    r = await h.client.post(
        "/v1/responses",
        json={
            "previous_response_id": final["id"],
            "input": [
                {"type": "function_call_output", "call_id": "tool-a", "output": "A"},
                {"type": "function_call_output", "call_id": "tool-b", "output": "B"},
            ],
        },
    )
    assert r.status_code == 200, r.text
    stored = h.requests[-1][1]["messages"][1]
    assert stored["reasoning_content"] == "Need tools"
    assert [t["id"] for t in stored["tool_calls"]] == ["tool-a", "tool-b"]


@pytest.mark.parametrize(
    "values",
    [
        [chunk({"content": "partial"})],
        [{"error": {"message": "GPU failed"}}],
        [
            chunk(
                {
                    "tool_calls": [
                        {"index": 0, "id": "a", "function": {"name": "f", "arguments": "{"}}
                    ]
                }
            ),
            chunk({"tool_calls": [{"index": 0, "id": "b"}]}),
            chunk(finish="stop"),
        ],
    ],
)
async def test_failed_stream_never_commits(bridge_factory, values):
    response, stream = streaming(values)
    h = await bridge_factory(lambda r, b: response)
    r = await h.client.post("/v1/responses", json={"input": "x", "stream": True})
    es = events(r)
    assert es[-1]["type"] == "response.failed"
    assert es[-1]["response"]["error"]["code"]
    assert not h.app.state.cache.nodes and stream.closed
    assert not any(e["type"] == "response.completed" for e in es)


async def test_streamed_reply_too_large_to_store_completes_unstored(bridge_factory):
    response, _ = streaming([chunk({"content": "Hello"}), chunk(finish="stop")])
    h = await bridge_factory(lambda r, b: response, cache_bytes=200)
    r = await h.client.post("/v1/responses", json={"input": "x", "stream": True})
    es = events(r)
    assert es[-1]["type"] == "response.completed"
    assert es[-1]["response"]["store"] is False
    assert es[-1]["response"]["output"][0]["content"][0]["text"] == "Hello"
    assert not h.app.state.cache.nodes


async def test_fragmented_name_late_id_and_null_thinking(bridge_factory):
    response, _ = streaming(
        [
            chunk({"reasoning_content": "Think"}),
            chunk(
                {
                    "reasoning_content": None,
                    "tool_calls": [{"index": 0, "function": {"name": "get_", "arguments": ""}}],
                }
            ),
            chunk(
                {"tool_calls": [{"index": 0, "function": {"name": "weather", "arguments": "{"}}]}
            ),
            chunk({"tool_calls": [{"index": 0, "id": "late-id", "function": {"arguments": "}"}}]}),
            chunk(finish="tool_calls"),
        ]
    )
    h = await bridge_factory(lambda r, b: response)
    r = await h.client.post("/v1/responses", json={"input": "x", "stream": True})
    es = events(r)
    assert es[-1]["type"] == "response.completed"
    final = es[-1]["response"]
    call = next(o for o in final["output"] if o["type"] == "function_call")
    assert (call["call_id"], call["name"], call["arguments"]) == ("late-id", "get_weather", "{}")
    assert h.app.state.cache.get(final["id"]).messages[-1]["reasoning_content"] == "Think"


async def test_streaming_generated_tool_id_is_stable(bridge_factory):
    response, _ = streaming(
        [
            chunk({"tool_calls": [{"index": 0, "function": {"name": "f", "arguments": "{}"}}]}),
            chunk(finish="tool_calls"),
        ]
    )
    h = await bridge_factory(lambda r, b: response)
    r = await h.client.post("/v1/responses", json={"input": "x", "stream": True})
    es = events(r)
    added = next(e["item"] for e in es if e["type"] == "response.output_item.added")
    final = es[-1]["response"]["output"][0]
    assert added["call_id"] == final["call_id"]
    cached = h.app.state.cache.get(es[-1]["response"]["id"])
    assert cached.messages[-1]["tool_calls"][0]["id"] == final["call_id"]


@asynccontextmanager
async def serve(app):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            app, lifespan="off", log_level="error", access_log=False, proxy_headers=False
        )
    )
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        for _ in range(200):
            if server.started:
                break
            if task.done():
                await task
            await asyncio.sleep(0.01)
        assert server.started
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            yield client
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, 5)
        sock.close()


async def test_real_incremental_delivery_and_disconnect(bridge_factory):
    release, closed = asyncio.Event(), asyncio.Event()

    class Slow(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"data: " + json.dumps(chunk({"content": "first"})).encode() + b"\n\n"
            await release.wait()
            yield b"data: " + json.dumps(chunk(finish="stop")).encode() + b"\n\n"

        async def aclose(self):
            closed.set()

    h = await bridge_factory(
        lambda r, b: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=Slow()
        )
    )
    async with serve(h.app) as client:
        async with client.stream("POST", "/v1/responses", json={"input": "x", "stream": True}) as r:
            assert r.status_code == 200
            lines = r.aiter_lines()

            async def first_delta():
                async for line in lines:
                    if line.startswith("data: "):
                        e = json.loads(line[6:])
                        if e["type"] == "response.output_text.delta":
                            return e

            e = await asyncio.wait_for(first_delta(), 2)
            assert e["delta"] == "first" and not release.is_set()
        # Disconnect rather than releasing generation. The upstream must close, without a commit.
        await asyncio.wait_for(closed.wait(), 2)
        assert not h.app.state.cache.nodes


async def test_openai_sdk_json_and_stream_parsing(bridge_factory):
    import httpx2 as sdk_httpx
    from openai import AsyncOpenAI

    def respond(request, body):
        if body["stream"]:
            return streaming(
                [
                    chunk({"reasoning_content": "Think"}),
                    chunk({"content": "Hello"}),
                    chunk(finish="stop"),
                ]
            )[0]
        return completion()

    h = await bridge_factory(respond)
    async with sdk_httpx.AsyncClient(
        transport=sdk_httpx.ASGITransport(app=h.app), base_url="http://127.0.0.1/v1"
    ) as http:
        client = AsyncOpenAI(http_client=http, base_url="http://127.0.0.1/v1", api_key="unused")
        first = await client.responses.create(model="local", input="x")
        assert first.output_text == "Hello"
        stream = await client.responses.create(
            model="local", input="y", previous_response_id=first.id, stream=True
        )
        es = [event async for event in stream]
        assert es[-1].type == "response.completed" and es[-1].response.output_text == "Hello"
        assert any(e.type == "response.reasoning_text.delta" for e in es)
        async with client.responses.stream(model="local", input="z") as accumulating:
            accumulated = [event async for event in accumulating]
            final = await accumulating.get_final_response()
        assert final.output_text == "Hello"
        assert any(e.type == "response.output_text.delta" for e in accumulated)
