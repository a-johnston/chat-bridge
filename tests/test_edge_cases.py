import httpx
import pytest
from conftest import completion


@pytest.mark.parametrize(
    "value",
    [
        [],
        {"choices": "bad"},
        {"choices": [None]},
        {"choices": [{"message": [], "finish_reason": "stop"}]},
        {"choices": [{"message": {"content": ["not text"]}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"tool_calls": ["bad"]}, "finish_reason": "tool_calls"}]},
        {"choices": [{"message": {"tool_calls": [{"id": 1}]}, "finish_reason": "tool_calls"}]},
        {"choices": [{"message": {}, "logprobs": {"content": 1}, "finish_reason": "stop"}]},
        completion(usage=[]),
        completion(usage={"prompt_tokens": "ten"}),
        completion(usage={"prompt_tokens_details": []}),
    ],
)
async def test_malformed_backend_replies_are_502_not_500(bridge_factory, value):
    h = await bridge_factory(lambda r, b: value)
    response = await h.client.post("/v1/responses", json={"input": "x"})
    assert response.status_code == 502, response.text
    assert not h.app.state.cache.entries


async def test_reused_backend_call_ids_are_normalized_and_extensions_preserved(bridge_factory):
    native = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "thought_signature": "signature",
                "function": {"name": "f", "arguments": "{}", "native": {"a": 1}},
            }
        ],
    }
    h = await bridge_factory(lambda r, b: completion(native, "tool_calls"))
    first = (await h.client.post("/v1/responses", json={"input": "x"})).json()
    assert first["output"][0]["call_id"] == "call_0"
    second = await h.client.post(
        "/v1/responses",
        json={
            "previous_response_id": first["id"],
            "input": [{"type": "function_call_output", "call_id": "call_0", "output": "ok"}],
        },
    )
    assert second.status_code == 200, second.text
    second = second.json()
    cid = second["output"][0]["call_id"]
    assert cid != "call_0" and second["bridge"]["tool_call_id_map"] == {cid: "call_0"}
    third = await h.client.post(
        "/v1/responses",
        json={
            "previous_response_id": second["id"],
            "input": [{"type": "function_call_output", "call_id": cid, "output": "ok"}],
        },
    )
    assert third.status_code == 200, third.text
    history = h.requests[-1][1]["messages"]
    assert history[1]["tool_calls"] == native["tool_calls"]
    assert history[3]["tool_calls"][0]["thought_signature"] == "signature"
    assert history[3]["tool_calls"][0]["function"]["native"] == {"a": 1}
    assert history[3]["tool_calls"][0]["id"] == cid


async def test_basalt_discovery_and_error_state(bridge_factory):
    def respond(request, body):
        if request.url.path == "/props":
            return {
                "default_generation_settings": {},
                "basalt": {
                    "version": "test",
                    "capabilities": ["answer_now", "documents", "compressed_requests", "logprobs"],
                },
            }
        return httpx.Response(
            409,
            json={
                "error": {
                    "code": "not_thinking",
                    "message": "Finished",
                    "type": "invalid_request_error",
                    "state": "finished",
                }
            },
        )

    h = await bridge_factory(respond, profile="basalt")
    props = (await h.client.get("/props")).json()
    assert props["bridge"]["profile"] == "basalt" and props["basalt"]["version"] == "test"
    assert "answer_now" in props["basalt"]["capabilities"]
    r = await h.client.post("/v1/answer_now", json={"response_id": "resp_finished"})
    assert r.status_code == 409 and r.json()["error"]["state"] == "finished"


async def test_json_property_order_does_not_change_item_order(bridge_factory):
    message = {"content": "Answer", "role": "assistant", "reasoning_content": "Think"}
    h = await bridge_factory(lambda r, b: completion(message))
    first = (await h.client.post("/v1/responses", json={"input": "x"})).json()
    assert [o["type"] for o in first["output"]] == ["reasoning", "message"]
    result = await h.client.post(
        "/v1/responses",
        json={
            "input": [
                {"role": "user", "content": "x"},
                *first["output"],
                {"role": "user", "content": "next"},
            ]
        },
    )
    assert result.status_code == 200
    assert h.requests[-1][1]["messages"][1] == message
