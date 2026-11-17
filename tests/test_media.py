import pytest
from conftest import completion

from chat_bridge import Settings
from chat_bridge.translate import MOVED_MEDIA_NOTE

IMAGE = {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
VIDEO = {"type": "input_video", "video_url": "data:video/mp4;base64,AAAA"}
FILE = {"type": "input_file", "filename": "a.pdf", "file_data": "data:application/pdf;base64,AA"}

TOOL_CALLS = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "shot", "arguments": "{}"}},
        {"id": "c2", "type": "function", "function": {"name": "read", "arguments": "{}"}},
    ],
}


def tool_backend(request, body):
    if body["messages"][-1]["role"] == "user" and len(body["messages"]) == 1:
        return completion(TOOL_CALLS, "tool_calls")
    return completion()


@pytest.mark.parametrize("profile", ["generic", "ninfer", "basalt"])
async def test_every_profile_forwards_media_for_the_upstream_to_judge(bridge_factory, profile):
    h = await bridge_factory(profile=profile)
    r = await h.client.post(
        "/v1/responses",
        json={"input": [{"role": "user", "content": [IMAGE, VIDEO, FILE]}]},
    )
    assert r.status_code == 200, r.text
    parts = h.requests[0][1]["messages"][0]["content"]
    assert [p["type"] for p in parts] == ["image_url", "video_url", "file"]


async def test_upstream_rejection_of_media_reaches_the_client(bridge_factory):
    import httpx

    error = {"message": "image input is not supported", "code": "invalid_request"}
    h = await bridge_factory(lambda r, b: httpx.Response(400, json={"error": error}))
    r = await h.client.post("/v1/responses", json={"input": [{"role": "user", "content": [IMAGE]}]})
    assert r.status_code == 400
    assert r.json()["error"]["message"] == "image input is not supported"


async def test_media_option_restricts_kinds_before_the_upstream(bridge_factory):
    h = await bridge_factory(media=("images",))
    ok = await h.client.post(
        "/v1/responses", json={"input": [{"role": "user", "content": [IMAGE]}]}
    )
    assert ok.status_code == 200, ok.text
    for part, kind in ((VIDEO, "video"), (FILE, "files")):
        r = await h.client.post(
            "/v1/responses", json={"input": [{"role": "user", "content": [part]}]}
        )
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "unsupported_parameter"
        assert kind in r.json()["error"]["message"]
    h = await bridge_factory(media=())
    r = await h.client.post("/v1/responses", json={"input": [{"role": "user", "content": [IMAGE]}]})
    assert r.status_code == 400 and not h.requests


def test_media_setting_is_validated_and_normalized():
    assert Settings(media=("files", "images", "files")).media == ("images", "files")
    with pytest.raises(ValueError, match="tool_media"):
        Settings(media=("tool_media",))


async def first_turn(h):
    r = await h.client.post("/v1/responses", json={"input": "look"})
    assert r.status_code == 200, r.text
    return r.json()["id"]


async def test_generic_moves_tool_result_media_into_a_user_message(bridge_factory):
    h = await bridge_factory(tool_backend)
    rid = await first_turn(h)
    r = await h.client.post(
        "/v1/responses",
        json={
            "previous_response_id": rid,
            "input": [
                {"type": "function_call_output", "call_id": "c2", "output": "text only"},
                {
                    "type": "function_call_output",
                    "call_id": "c1",
                    "output": [{"type": "input_text", "text": "Screenshot:"}, IMAGE],
                },
            ],
        },
    )
    assert r.status_code == 200, r.text
    messages = h.requests[-1][1]["messages"]
    assert messages[2:] == [
        {"role": "tool", "tool_call_id": "c1", "content": "Screenshot:\n\n" + MOVED_MEDIA_NOTE},
        {"role": "tool", "tool_call_id": "c2", "content": "text only"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Media from tool call c1:"},
                {"type": "image_url", "image_url": {"url": IMAGE["image_url"]}},
            ],
        },
    ]
    # The moved message is part of the stored history and replays on the next turn.
    r = await h.client.post(
        "/v1/responses", json={"previous_response_id": r.json()["id"], "input": "and?"}
    )
    assert r.status_code == 200, r.text
    assert h.requests[-1][1]["messages"][4] == messages[4]


async def test_moved_media_from_several_results_shares_one_user_message(bridge_factory):
    h = await bridge_factory(tool_backend)
    rid = await first_turn(h)
    r = await h.client.post(
        "/v1/responses",
        json={
            "previous_response_id": rid,
            "input": [
                {"type": "function_call_output", "call_id": "c1", "output": [IMAGE]},
                {"type": "function_call_output", "call_id": "c2", "output": [FILE]},
                {"role": "user", "content": "Compare them."},
            ],
        },
    )
    assert r.status_code == 200, r.text
    messages = h.requests[-1][1]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "tool", "user", "user"]
    assert messages[2]["content"] == messages[3]["content"] == MOVED_MEDIA_NOTE
    assert [p["type"] for p in messages[4]["content"]] == ["text", "image_url", "text", "file"]
    assert messages[5] == {"role": "user", "content": "Compare them."}


async def test_basalt_keeps_tool_result_media_in_the_tool_message(bridge_factory):
    h = await bridge_factory(tool_backend, profile="basalt")
    rid = await first_turn(h)
    r = await h.client.post(
        "/v1/responses",
        json={
            "previous_response_id": rid,
            "input": [
                {"type": "function_call_output", "call_id": "c1", "output": [IMAGE]},
                {"type": "function_call_output", "call_id": "c2", "output": "ok"},
            ],
        },
    )
    assert r.status_code == 200, r.text
    messages = h.requests[-1][1]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "tool"]
    assert messages[2]["content"][0]["type"] == "image_url"


async def test_props_report_forwarded_media_and_tool_media_placement(bridge_factory):
    h = await bridge_factory()
    bridge = (await h.client.get("/props")).json()["bridge"]
    assert {"images", "video", "files", "tool_media"} <= set(bridge["capabilities"])
    assert "answer_now" not in bridge["capabilities"]
    assert bridge["tool_media"] == "user_message"
    h = await bridge_factory(media=("images",))
    bridge = (await h.client.get("/props")).json()["bridge"]
    assert "images" in bridge["capabilities"] and "video" not in bridge["capabilities"]
    h = await bridge_factory(media=())
    bridge = (await h.client.get("/props")).json()["bridge"]
    assert "tool_media" not in bridge["capabilities"]
