import json
import threading

import pytest
from conftest import completion
from test_streaming import chunk, events, streaming

from chat_bridge.encoding import chat_payload, extended_size, json_bytes
from chat_bridge.security import validate_media_urls
from chat_bridge.translate import source


@pytest.mark.parametrize(
    "history",
    [
        [],
        [{"role": "user", "content": ""}],
        [{"role": "user", "content": '🦊 quote: " backslash: \\ newline: \n control: \x00'}],
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + "A" * 100000},
                    }
                ],
            },
            {"role": "assistant", "content": None, "reasoning_content": "Think 🦊"},
        ],
    ],
)
@pytest.mark.parametrize("instructions", [None, "", '只用中文\n"instructions"'])
def test_wire_encoding_and_cache_size_are_exact(history, instructions):
    options = {
        "model": "local",
        "stream": True,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
    }
    data, history_size = chat_payload(options, history, instructions)
    prefix = [{"role": "system", "content": instructions}] if instructions is not None else []
    assert json.loads(data) == {**options, "messages": prefix + history}
    assert history_size == len(json_bytes(history))
    message = {
        "role": "assistant",
        "content": '答え\n"\\',
        "reasoning_content": "思考",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "read", "arguments": '{"x":"🦊"}'},
            }
        ],
    }
    size = extended_size(history_size, len(history), len(json_bytes(message)))
    assert size == len(json_bytes(history + [message]))
    assert json.loads(chat_payload({}, history, instructions)[0]) == {"messages": prefix + history}


async def test_history_is_serialized_once_off_loop_and_not_reencoded_by_httpx(
    bridge_factory, monkeypatch
):
    h = await bridge_factory(profile="basalt")
    real_dumps = json.dumps
    real_build = h.app.state.client.build_request
    loop_thread = threading.get_ident()
    serializations, wire_bodies = [], []
    media = "data:image/png;base64," + "A" * 300000

    def contains_media(value):
        if isinstance(value, str):
            return value.startswith("data:image/png;base64,")
        if isinstance(value, dict):
            return any(contains_media(v) for v in value.values())
        if isinstance(value, list):
            return any(contains_media(v) for v in value)
        return False

    def dumps(value, *args, **kwargs):
        if contains_media(value):
            serializations.append((type(value), threading.get_ident()))
        return real_dumps(value, *args, **kwargs)

    def build(*args, **kwargs):
        assert "json" not in kwargs
        assert isinstance(kwargs["content"], bytes)
        wire_bodies.append(kwargs["content"])
        return real_build(*args, **kwargs)

    monkeypatch.setattr(json, "dumps", dumps)
    monkeypatch.setattr(h.app.state.client, "build_request", build)
    first = await h.client.post(
        "/v1/responses",
        json={
            "input": [{"role": "user", "content": [{"type": "input_image", "image_url": media}]}],
            "instructions": "first instruction",
        },
    )
    assert first.status_code == 200, first.text
    second = await h.client.post(
        "/v1/responses",
        json={
            "previous_response_id": first.json()["id"],
            "input": "next",
            "instructions": "replacement",
        },
    )
    assert second.status_code == 200, second.text
    assert len(serializations) == 2  # One history encoding per invocation, no cache re-encoding.
    assert all(kind is list and thread != loop_thread for kind, thread in serializations)
    assert len(wire_bodies) == 2
    assert json.loads(wire_bodies[1])["messages"][0]["content"] == "replacement"
    assert json.loads(wire_bodies[1])["messages"][1]["content"][0]["image_url"]["url"] == media

    def encoded(value):
        return len(
            real_dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        )

    cache = h.app.state.cache
    for node in cache.nodes.values():
        chain = [node] if node.parent is None else [node.parent, node]
        assert node.history_bytes == encoded(node.history())
        assert node.chain_bytes == encoded(node.history()) + sum(encoded(n.response) for n in chain)
    assert cache.bytes == sum(node.size for node in cache.nodes.values())
    # The image is stored once, in the first response, and charged once.
    assert cache.bytes < 2 * len(media)
    assert second.headers["content-length"] == str(len(second.content))


async def test_unicode_cache_accounting_across_tool_turns(bridge_factory):
    turn = 0

    def respond(request, body):
        nonlocal turn
        turn += 1
        if turn == 1:
            return completion(
                {
                    "role": "assistant",
                    "content": "用工具",
                    "reasoning_content": "想 🦊",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "read", "arguments": '{"x":"🦊"}'},
                        }
                    ],
                },
                "tool_calls",
            )
        return completion({"role": "assistant", "content": '答え\n"\\', "reasoning_content": "想"})

    h = await bridge_factory(respond, cache_branches=1)
    first = await h.client.post("/v1/responses", json={"input": "问", "instructions": "规则"})
    # Use a JSON backend here to inspect the stored byte count without transport differences.
    second = await h.client.post(
        "/v1/responses",
        json={
            "previous_response_id": first.json()["id"],
            "input": [{"type": "function_call_output", "call_id": "c1", "output": '🦊"\\\n'}],
            "metadata": {"x": "规则"},
        },
    )
    assert second.status_code == 200, second.text
    cache = h.app.state.cache
    parent, node = cache.nodes[first.json()["id"]], cache.nodes[second.json()["id"]]
    assert list(cache.nodes) == [parent.id, node.id] and node.parent is parent
    assert (
        cache.bytes
        == node.chain_bytes
        == len(json_bytes(node.history()))
        + sum(len(json_bytes(n.response)) for n in (parent, node))
    )
    assert parent.messages[0] == {"role": "user", "content": "问"}
    assert parent.messages[1]["reasoning_content"] == "想 🦊"
    assert [m["role"] for m in node.messages] == ["tool", "assistant"]


async def test_nonstored_stream_skips_cache_response_encoding(bridge_factory, monkeypatch):
    h = await bridge_factory(
        lambda r, b: streaming([chunk({"content": "ok"}), chunk(finish="stop")])[0]
    )

    def forbid_encode(value):
        pytest.fail("An unstored stream does not need JSON bytes for cache accounting")

    monkeypatch.setattr("chat_bridge.app.json_bytes", forbid_encode)
    r = await h.client.post("/v1/responses", json={"input": "x", "stream": True, "store": False})
    assert r.status_code == 200 and events(r)[-1]["type"] == "response.completed"
    assert not h.app.state.cache.nodes


def test_inline_media_avoids_url_parser_and_full_string_case_conversion(monkeypatch):
    def forbid_parse(value):
        pytest.fail("Inline media must not be scanned/retained by urllib's URL cache")

    class NoFullLower(str):
        def lower(self):
            pytest.fail("Only the URI prefix should be inspected, not the entire media payload")

    monkeypatch.setattr("chat_bridge.translate.urlsplit", forbid_parse)
    value = NoFullLower("data:image/png;base64," + "A" * 100000)
    assert source(value, "input") is value
    validate_media_urls(
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": value}}]}]
    )
