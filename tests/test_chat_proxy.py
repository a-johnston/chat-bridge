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


async def test_chat_proxy_preserves_backend_errors(bridge_factory):
    raw = b'{"error":{"custom":"busy"}}'
    h = await bridge_factory(
        lambda r, p: httpx.Response(429, content=raw, headers={"retry-after": "3"})
    )
    response = await h.client.post("/v1/chat/completions", json={})
    assert response.status_code == 429
    assert response.content == raw
    assert response.headers["retry-after"] == "3"


async def test_chat_proxy_retains_remote_media_guard(bridge_factory):
    h = await bridge_factory(api_key="key")
    response = await h.client.post(
        "/v1/chat/completions",
        headers={"authorization": "Bearer key", "x-forwarded-for": "203.0.113.1"},
        json={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "http://internal/image"}}
                    ],
                }
            ]
        },
    )
    assert response.status_code == 400
    assert not h.requests
