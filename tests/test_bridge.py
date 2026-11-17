import asyncio
import gzip
import json
import threading
from types import SimpleNamespace

import httpx
import pytest
from conftest import completion

from chat_bridge import body
from chat_bridge.body import zstd


async def create(h, **body):
    response = await h.client.post("/v1/responses", json={"input": "Hi", **body})
    assert response.status_code == 200, response.text
    return response.json()


async def test_chain_instructions_settings_and_session(bridge_factory):
    h = await bridge_factory()
    first = await create(h, instructions="First instruction", temperature=0.2)
    second = await create(h, previous_response_id=first["id"], input="Next")
    request, body = h.requests[1]
    assert body["messages"] == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Next"},
    ]
    assert "temperature" not in body
    assert h.requests[0][1]["messages"][0] == {"role": "system", "content": "First instruction"}
    assert request.headers["x-session-id"] == h.requests[0][0].headers["x-session-id"]
    assert request.headers["x-client-request-id"] == second["id"]
    assert second["previous_response_id"] == first["id"]
    assert second["usage"]["input_tokens_details"]["cached_tokens"] == 7
    assert (await h.client.get("/v1/responses/" + first["id"])).json() == first
    assert (await h.client.get("/v1/responses/" + second["id"])).json() == second
    assert (await h.client.delete("/v1/responses/" + second["id"])).json()["deleted"]
    assert (await h.client.get("/v1/responses/" + second["id"])).status_code == 404
    assert (await h.client.get("/v1/responses/" + first["id"])).status_code == 200


async def test_lru_store_false_and_failure_are_non_destructive(bridge_factory):
    fail = False

    def respond(request, payload):
        if fail:
            return httpx.Response(
                400, json={"error": {"message": "context full", "code": "context_length_exceeded"}}
            )
        return completion()

    h = await bridge_factory(respond, cache_branches=1)
    a = await create(h)
    b = await create(h, previous_response_id=a["id"])
    assert (await h.client.get("/v1/responses/" + a["id"])).status_code == 200
    c = await create(h, previous_response_id=a["id"])
    # A second branch from a: the older branch tip goes, the shared parent stays.
    assert (await h.client.get("/v1/responses/" + b["id"])).status_code == 404
    assert (await h.client.get("/v1/responses/" + a["id"])).status_code == 200
    d = await create(h, previous_response_id=c["id"], store=False)
    assert (await h.client.get("/v1/responses/" + d["id"])).status_code == 404
    fail = True
    error = await h.client.post(
        "/v1/responses", json={"previous_response_id": c["id"], "input": "x"}
    )
    assert error.status_code == 400
    assert error.json()["error"]["code"] == "context_length_exceeded"
    assert (await h.client.get("/v1/responses/" + c["id"])).status_code == 200


async def test_reply_too_large_to_store_is_returned_unstored(bridge_factory):
    # The input fits the budget, so inference runs; the reply pushes the chain over it.
    h = await bridge_factory(cache_bytes=200)
    r = await create(h)
    assert r["status"] == "completed" and r["store"] is False
    assert r["output"][0]["content"][0]["text"] == "Hello"
    assert (await h.client.get("/v1/responses/" + r["id"])).status_code == 404
    assert not h.app.state.cache.nodes


async def test_parallel_children_capture_parent_before_eviction(bridge_factory):
    arrived = asyncio.Event()
    release = asyncio.Event()
    count = 0

    async def respond(request, body):
        nonlocal count
        if body["messages"][-1]["content"] != "root":
            count += 1
            if count == 2:
                arrived.set()
            await release.wait()
        return completion()

    h = await bridge_factory(respond)
    root = await create(h, input="root")
    unrelated = await create(h, input="root")
    a = asyncio.create_task(create(h, previous_response_id=root["id"], input="branch a"))
    b = asyncio.create_task(create(h, previous_response_id=root["id"], input="branch b"))
    await asyncio.wait_for(arrived.wait(), 2)
    release.set()
    ra, rb = await asyncio.gather(a, b)
    for rid in (root["id"], ra["id"], rb["id"], unrelated["id"]):
        assert (await h.client.get("/v1/responses/" + rid)).status_code == 200
    assert h.requests[2][1]["messages"][:2] == h.requests[3][1]["messages"][:2]
    cache = h.app.state.cache
    tips = [cache.nodes[r["id"]] for r in (ra, rb)]
    assert tips[0].parent is tips[1].parent is cache.nodes[root["id"]]
    assert cache.branches == 3


async def test_media_tool_ids_thinking_and_result_order(bridge_factory):
    turn = 0
    backend_message = {
        "role": "assistant",
        "content": "Looking",
        "reasoning_content": "Need both tools",
        "thinking_signature": "opaque-sig",
        "reasoning_details": [{"text": "native"}],
        "tool_calls": [
            {
                "id": "tool-A",
                "type": "function",
                "function": {"name": "read", "arguments": '{ "path": "a" }'},
            },
            {
                "id": "tool-B",
                "type": "function",
                "function": {"name": "read", "arguments": '{"path":"b"}'},
            },
        ],
    }

    def respond(request, body):
        nonlocal turn
        turn += 1
        return completion(backend_message, "tool_calls") if turn == 1 else completion()

    h = await bridge_factory(respond, profile="basalt")
    first = await create(
        h,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,AAAA",
                        "detail": "high",
                    },
                    {
                        "type": "input_video",
                        "video_url": "https://example.com/a.mp4",
                        "fps": 0.5,
                        "max_frames": 8,
                    },
                    {"type": "input_file", "filename": "a.docx", "file_data": "AAAA", "pages": "1"},
                ],
            }
        ],
    )
    calls = [o for o in first["output"] if o["type"] == "function_call"]
    assert [c["call_id"] for c in calls] == ["tool-A", "tool-B"]
    assert calls[0]["id"] != calls[0]["call_id"]
    assert calls[0]["arguments"] == '{ "path": "a" }'
    assert first["output"][0]["content"][0]["text"] == "Need both tools" or any(
        o["type"] == "reasoning" for o in first["output"]
    )
    assert first["bridge"]["message_fields"]["thinking_signature"] == "opaque-sig"
    await create(
        h,
        previous_response_id=first["id"],
        input=[
            {"type": "function_call_output", "call_id": "tool-B", "output": "B"},
            {
                "type": "function_call_output",
                "call_id": "tool-A",
                "output": [
                    {"type": "input_text", "text": "A"},
                    {
                        "type": "input_file",
                        "filename": "a.pdf",
                        "file_url": "https://example.com/a.pdf",
                    },
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                ],
            },
        ],
    )
    messages = h.requests[-1][1]["messages"]
    assert messages[1] == backend_message
    assert [m["tool_call_id"] for m in messages[2:]] == ["tool-A", "tool-B"]
    assert messages[2]["content"][1] == {
        "type": "file",
        "file": {"filename": "a.pdf", "file_url": "https://example.com/a.pdf"},
    }
    media = messages[0]["content"]
    assert media[0]["image_url"]["detail"] == "high"
    assert media[1]["video_url"]["fps"] == 0.5
    assert media[2]["file"]["file_data"].startswith("data:application/octet-stream;base64,")


@pytest.mark.parametrize("encoding,compress", [("gzip", gzip.compress), ("zstd", zstd.compress)])
async def test_compression_and_concatenated_frames(bridge_factory, encoding, compress):
    h = await bridge_factory()
    raw = json.dumps({"input": "Hi 🦊"}, ensure_ascii=False).encode()
    for payload in (compress(raw), compress(raw[:10]) + compress(raw[10:])):
        response = await h.client.post(
            "/v1/responses", content=payload, headers={"content-encoding": encoding}
        )
        assert response.status_code == 200, response.text
    for payload in (compress(raw)[:-1], compress(raw) + b"junk", b""):
        response = await h.client.post(
            "/v1/responses", content=payload, headers={"content-encoding": encoding}
        )
        assert response.status_code == 400
    h = await bridge_factory(max_body_bytes=100)
    response = await h.client.post(
        "/v1/responses", content=compress(b"x" * 10000), headers={"content-encoding": encoding}
    )
    assert response.status_code == 413


@pytest.mark.parametrize("encoding,compress", [("identity", bytes), ("gzip", gzip.compress)])
async def test_body_is_decoded_off_the_event_loop(bridge_factory, monkeypatch, encoding, compress):
    # A large body must not stall other streams' heartbeats while it is decoded.
    loop_thread = threading.get_ident()
    threads = []

    def loads(*args, **kwargs):
        threads.append(threading.get_ident())
        return json.loads(*args, **kwargs)

    monkeypatch.setattr(body, "json", SimpleNamespace(loads=loads))
    h = await bridge_factory()
    response = await h.client.post(
        "/v1/responses",
        content=compress(json.dumps({"input": "Hi"}).encode()),
        headers={"content-encoding": encoding},
    )
    assert response.status_code == 200, response.text
    assert threads and loop_thread not in threads


async def test_body_and_auth_errors(bridge_factory):
    h = await bridge_factory(api_key="bridge-secret", upstream_api_key="backend-secret")
    assert (await h.client.post("/v1/responses", json={"input": "Hi"})).status_code == 401
    headers = {"authorization": "Bearer bridge-secret"}
    r = await h.client.post("/v1/responses", json={"input": "Hi"}, headers=headers)
    assert r.status_code == 200
    assert h.requests[0][0].headers["authorization"] == "Bearer backend-secret"
    for raw in (b"[]", b"{", b'{"input":NaN}', b'{"input":"\xff"}'):
        r = await h.client.post("/v1/responses", content=raw, headers=headers)
        assert r.status_code == 400
    r = await h.client.post(
        "/v1/responses", content=b"x", headers={**headers, "content-encoding": "br"}
    )
    assert r.status_code == 415 and "zstd" in r.headers["accept-encoding"]
    assert (await h.client.get("/props", headers=headers)).json()["bridge"]["profile"] == "generic"


@pytest.mark.parametrize(
    "body",
    [
        {"bogus": 1},
        {"stream": "false"},
        {"store": 0},
        {"previous_response_id": []},
        {"input": None},
        {"input": [None]},
        {"input": [{"role": "tool", "content": "x"}]},
        {"tools": [{"type": "web_search"}]},
        {"text": {"verbosity": "low"}},
        {"reasoning": {"summary": "auto"}},
        {"background": True},
        {"truncation": "auto"},
        {"include": ["reasoning.encrypted_content"]},
        {"backend_options": {"messages": []}},
        {"max_output_tokens": True},
        {"top_logprobs": 21},
        {"metadata": {"x": 1}},
        {"input": [{"type": "function_call_output", "call_id": "unknown", "output": "x"}]},
    ],
)
async def test_invalid_or_unsupported_requests(bridge_factory, body):
    h = await bridge_factory()
    r = await h.client.post("/v1/responses", json={"input": "Hi", **body})
    assert r.status_code == 400, r.text
    assert not h.requests


@pytest.mark.parametrize("url", ["/etc/passwd", "file:///etc/passwd", "ftp://x/a", "relative.png"])
async def test_no_local_media_paths(bridge_factory, url):
    h = await bridge_factory(profile="basalt")
    r = await h.client.post(
        "/v1/responses",
        json={"input": [{"role": "user", "content": [{"type": "input_file", "file_url": url}]}]},
    )
    assert r.status_code == 400
    assert not h.requests


async def test_mapping_tools_schema_and_options(bridge_factory):
    h = await bridge_factory()
    tool = {"type": "function", "name": "read", "parameters": {"type": "object"}, "strict": True}
    await create(
        h,
        tools=[tool],
        tool_choice={"type": "function", "name": "read"},
        reasoning={"effort": "low"},
        max_output_tokens=123,
        text={
            "format": {
                "type": "json_schema",
                "name": "answer",
                "schema": {"type": "object"},
                "strict": True,
            }
        },
        include=["message.output_text.logprobs"],
        top_logprobs=5,
        backend_options={"top_k": 40},
    )
    body = h.requests[-1][1]
    assert body["reasoning_effort"] == "low" and body["max_tokens"] == 123
    assert body["tools"][0]["function"]["name"] == "read"
    assert body["tool_choice"]["function"]["name"] == "read"
    assert body["response_format"]["json_schema"]["name"] == "answer"
    assert body["logprobs"] is True and body["top_logprobs"] == 5 and body["top_k"] == 40


async def test_generated_tool_id_and_stateless_replay(bridge_factory):
    message = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Think",
        "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": "{}"}}],
    }
    turn = 0

    def respond(request, body):
        nonlocal turn
        turn += 1
        return completion(message, "tool_calls") if turn == 1 else completion()

    h = await bridge_factory(respond)
    first = await create(h)
    call = next(o for o in first["output"] if o["type"] == "function_call")
    assert call["call_id"].startswith("call_")
    output = {"type": "function_call_output", "call_id": call["call_id"], "output": "ok"}
    await create(h, input=[{"role": "user", "content": "Hi"}, *first["output"], output])
    assert h.requests[-1][1]["messages"][1]["reasoning_content"] == "Think"
    assert h.requests[-1][1]["messages"][1]["tool_calls"][0]["id"] == call["call_id"]
    await create(h, previous_response_id=first["id"], input=[output])
    assert h.requests[-1][1]["messages"][1]["tool_calls"][0]["id"] == call["call_id"]


async def test_answer_now_live_alias_and_session(bridge_factory):
    entered, finish = asyncio.Event(), asyncio.Event()

    async def respond(request, body):
        if request.url.path.endswith("answer_now"):
            return {"object": "answer_now", "request_id": "chatcmpl-native", "state": "thinking"}
        entered.set()
        await finish.wait()
        return completion()

    h = await bridge_factory(respond, profile="basalt")
    task = asyncio.create_task(
        h.client.post(
            "/v1/responses",
            json={"input": "x"},
            headers={"x-client-request-id": "chosen", "x-llm-flow-id": "session"},
        )
    )
    await asyncio.wait_for(entered.wait(), 2)
    r = await h.client.post("/v1/answer_now", json={"request_id": "chosen"})
    rid = h.requests[0][0].headers["x-client-request-id"]
    assert h.requests[1][1] == {"request_id": rid}
    assert r.json()["request_id"] == rid
    assert h.requests[0][0].headers["x-session-id"] == "session"
    finish.set()
    assert (await task).json()["id"] == rid
    await h.client.post("/v1/answer_now", json={"session_id": "session"})
    assert h.requests[-1][1] == {"session_id": "session"}


async def test_incomplete_and_cache_budget(bridge_factory):
    h = await bridge_factory(lambda r, b: completion(finish="length"))
    r = await create(h)
    assert r["status"] == "incomplete" and r["incomplete_details"] == {
        "reason": "max_output_tokens"
    }
    assert (await h.client.get("/v1/responses/" + r["id"])).status_code == 200
    h = await bridge_factory(cache_bytes=3000)
    r = await create(h)
    error = await h.client.post(
        "/v1/responses", json={"input": "x" * 4000, "previous_response_id": r["id"]}
    )
    assert error.status_code == 413
    assert (await h.client.get("/v1/responses/" + r["id"])).status_code == 200
