import httpx
import pytest

from chat_bridge import Settings


@pytest.mark.parametrize("profile,port", [("generic", 8080), ("basalt", 8091), ("ninfer", 8080)])
def test_profile_upstream_default(profile, port):
    assert Settings(profile=profile).upstream_url == f"http://127.0.0.1:{port}/v1"
    assert (
        Settings(profile=profile, upstream_url="http://custom/v1").upstream_url
        == "http://custom/v1"
    )


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/chat/completion"])
async def test_chat_proxy_bypasses_translation_and_cache(bridge_factory, path):
    raw = b'{"custom": true, "choices": []}'
    h = await bridge_factory(
        lambda r, p: httpx.Response(
            201,
            content=raw,
            headers={"content-type": "application/json", "x-request-id": "native-id"},
        ),
        cache_bytes=1,
        upstream_api_key="backend-key",
    )
    payload = {
        "messages": [{"role": "user", "content": "Hello"}],
        "custom_option": {"enabled": True},
        "previous_response_id": "not-cached",
    }
    response = await h.client.post(path, json=payload, headers={"x-session-id": "session"})
    assert response.status_code == 201
    assert response.content == raw
    assert response.headers["x-request-id"] == "native-id"
    assert "x-accel-buffering" not in response.headers
    request, forwarded = h.requests[0]
    assert forwarded == payload  # In particular, no fallback model or history reconstruction.
    assert request.url.path == "/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer backend-key"
    assert request.headers["x-session-id"] == "session"


async def test_chat_proxy_preserves_sse(bridge_factory):
    raw = b': heartbeat\n\ndata: {"custom":1}\n\ndata: [DONE]\n\n'
    h = await bridge_factory(
        lambda r, p: httpx.Response(200, content=raw, headers={"content-type": "text/event-stream"})
    )
    response = await h.client.post("/v1/chat/completions", json={"stream": True})
    assert response.content == raw
    assert response.headers["content-type"] == "text/event-stream"
    # Same anti-buffering headers as Responses SSE, so reverse proxies stream incrementally.
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"


async def test_chat_proxy_preserves_backend_errors(bridge_factory):
    raw = b'{"error":{"custom":"busy"}}'
    h = await bridge_factory(
        lambda r, p: httpx.Response(429, content=raw, headers={"retry-after": "3"})
    )
    response = await h.client.post("/v1/chat/completions", json={})
    assert response.status_code == 429
    assert response.content == raw
    assert response.headers["retry-after"] == "3"


@pytest.mark.parametrize(
    "part,blocked",
    [
        ({"type": "image_url", "image_url": {"url": "http://internal/image"}}, True),
        ({"type": "image_url", "image_url": "http://internal/image"}, True),
        ({"type": "file", "file": {"file_url": "http://internal/a.pdf"}}, True),
        # Raw client input: malformed shapes must not crash the guard (formerly HTTP 500).
        ({"type": "file", "file": "http://internal/a.pdf"}, True),
        ({"type": "file", "file": ["not", "an", "object"]}, False),
        ({"type": "file", "file": None}, False),
        ({"type": "image_url", "image_url": {"url": 1}}, False),
        ({"type": "file", "file": {"file_data": "data:application/pdf;base64,AA=="}}, False),
        # Other spellings backends read (Basalt: llama.cpp, Responses and Anthropic shapes).
        ({"type": "input_image", "image_url": "/etc/passwd"}, True),
        ({"type": "input_video", "input_video": {"url": "http://169.254.169.254/v"}}, True),
        ({"type": "input_video", "video_url": "/home/user/clip.mp4"}, True),
        ({"type": "image", "source": {"type": "url", "url": "http://127.0.0.1/a.png"}}, True),
        ({"type": "image", "source": {"path": "/etc/passwd"}}, True),
        ({"type": "video", "source": "/home/user/clip.mp4"}, True),
        ({"type": "document", "source": {"type": "url", "url": "http://internal/a.pdf"}}, True),
        (
            {
                "type": "document",
                "source": {
                    "type": "content",
                    "content": [{"type": "image", "source": {"type": "url", "url": "/x.png"}}],
                },
            },
            True,
        ),
        ({"type": "input_video", "input_video": {"data": "AAAA", "format": "mp4"}}, False),
        ({"type": "image", "source": {"type": "base64", "data": "AAAA"}}, False),
        ({"type": "video", "source": "data:video/mp4;base64,AAAA"}, False),
    ],
)
async def test_chat_proxy_retains_remote_media_guard(bridge_factory, part, blocked):
    h = await bridge_factory(api_key="key")
    response = await h.client.post(
        "/v1/chat/completions",
        headers={"authorization": "Bearer key", "x-forwarded-for": "203.0.113.1"},
        json={"messages": [{"role": "user", "content": [part]}]},
    )
    if blocked:
        assert response.status_code == 400, response.text
        assert response.json()["error"]["code"] == "remote_media_url_disabled"
        assert not h.requests
    else:
        # Not a URL: the upstream, not the bridge, decides whether the part is valid.
        assert response.status_code == 200, response.text
        assert h.requests[0][1]["messages"][0]["content"] == [part]


async def test_chat_proxy_guard_covers_a_single_part_object(bridge_factory):
    # Basalt reads an object as a one-part content list.
    h = await bridge_factory(api_key="key")
    response = await h.client.post(
        "/v1/chat/completions",
        headers={"authorization": "Bearer key", "x-forwarded-for": "203.0.113.1"},
        json={"messages": [{"role": "user", "content": {"type": "video", "source": "/a.mp4"}}]},
    )
    assert response.status_code == 400, response.text
    assert response.json()["error"]["code"] == "remote_media_url_disabled"
    assert not h.requests
