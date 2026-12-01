import gzip

import httpx
import pytest
from conftest import completion

from chat_bridge import Settings

FORWARDED = {"host": "chat.example.ts.net", "x-forwarded-for": "203.0.113.42"}
AUTH = {"authorization": "Bearer key"}
ORIGIN = "https://chat.example.com"


@pytest.mark.parametrize(
    "headers",
    [
        FORWARDED,
        {"host": "evil.example"},
        {"host": "127.0.0.1.evil.example"},
        {"host": "localhost:invalid"},
        {"origin": "null"},
        {"origin": "http://localhost:8090"},
        {"sec-fetch-site": "same-origin"},
        {"forwarded": "for=127.0.0.1"},
        {"x-forwarded-for": "127.0.0.1"},
        {"x-forwarded-host": "localhost"},
        {"x_forwarded_for": ""},
        {"cf-ray": "anything"},
        {"tailscale-user-login": "anyone"},
        {"via": ""},
        {"x-real-ip": "127.0.0.1"},
    ],
)
async def test_local_binding_does_not_bypass_proxy_host_or_origin_checks(bridge_factory, headers):
    h = await bridge_factory(profile="basalt")
    r = await h.client.post("/v1/responses", json={"input": "x"}, headers=headers)
    assert r.status_code == 403, r.text
    assert r.json()["error"]["code"] == "api_key_required"
    assert not h.requests


@pytest.mark.parametrize(
    "path,method",
    [
        ("/v1/responses", "POST"),
        ("/v1/responses/not-a-response", "GET"),
        ("/v1/responses/not-a-response", "DELETE"),
        ("/v1/answer_now", "POST"),
        ("/v1/models", "GET"),
        ("/props", "GET"),
        ("/health", "GET"),
        ("/unknown", "GET"),
    ],
)
async def test_access_control_covers_every_path(bridge_factory, path, method):
    h = await bridge_factory()
    r = await h.client.request(method, path, headers=FORWARDED)
    assert r.status_code == 403 and not h.requests


@pytest.mark.parametrize("client", [("203.0.113.42", 1000), ("192.168.1.2", 1000), None])
async def test_untrusted_or_missing_socket_peer_cannot_claim_local_host(bridge_factory, client):
    h = await bridge_factory()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=h.app, client=client), base_url="http://localhost"
    ) as remote:
        r = await remote.get("/health")
    assert r.status_code == 403


async def test_local_native_clients_work_and_every_upstream_hop_is_marked(bridge_factory):
    h = await bridge_factory()
    r = await h.client.post("/v1/responses", json={"input": "x"})
    assert r.status_code == 200
    assert h.requests[0][0].headers["x-forwarded-for"] == "127.0.0.1"
    r = await h.client.post(
        "/v1/responses", json={"input": "x"}, headers=[("host", "localhost"), ("host", "127.0.0.1")]
    )
    assert r.status_code == 403


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
async def test_keyless_bridge_ignores_client_placeholder_key(bridge_factory, path):
    # Clients such as pi send a placeholder bearer token even when the server has no key.
    h = await bridge_factory()
    r = await h.client.post(path, json={"input": "x"}, headers={"authorization": "Bearer local"})
    assert r.status_code == 200, r.text
    assert "authorization" not in h.requests[0][0].headers


async def test_key_is_required_even_for_funnel_loopback_and_not_forwarded(bridge_factory):
    h = await bridge_factory(api_key="key", upstream_api_key="native-key")
    for extra in ({}, {"authorization": "Bearer wrong"}):
        r = await h.client.post(
            "/v1/responses", json={"input": "x"}, headers={**FORWARDED, **extra}
        )
        assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    r = await h.client.post("/v1/responses", json={"input": "x"}, headers={**FORWARDED, **AUTH})
    assert r.status_code == 200, r.text
    upstream = h.requests[0][0]
    assert upstream.headers["authorization"] == "Bearer native-key"
    assert upstream.headers["x-forwarded-for"] == "127.0.0.1"  # Actual test socket, not claimed IP.
    assert upstream.headers["host"] == "backend"


@pytest.mark.parametrize(
    "part",
    [
        {"type": "input_image", "image_url": "http://127.0.0.1:18181/health"},
        {"type": "input_video", "video_url": "http://169.254.169.254/video"},
        {"type": "input_file", "file_url": "https://untrusted.example/a.pdf"},
    ],
)
async def test_remote_media_urls_are_denied_before_upstream(bridge_factory, part):
    h = await bridge_factory(api_key="key", profile="basalt")
    r = await h.client.post(
        "/v1/responses",
        headers={**FORWARDED, **AUTH},
        json={"input": [{"role": "user", "content": [part]}]},
    )
    assert r.status_code == 400, r.text
    assert r.json()["error"]["code"] == "remote_media_url_disabled"
    assert not h.requests


async def test_remote_media_gate_covers_tool_results_and_cached_history(bridge_factory):
    def respond(request, body):
        if body["messages"][-1]["role"] == "tool":
            return completion()
        return completion(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read", "arguments": "{}"},
                    }
                ],
            },
            "tool_calls",
        )

    h = await bridge_factory(respond, profile="basalt", api_key="key")
    r = await h.client.post(
        "/v1/responses",
        headers=AUTH,
        json={
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": "https://example.com/a.png"}],
                }
            ]
        },
    )
    parent = r.json()["id"]
    r = await h.client.post(
        "/v1/responses",
        headers={**AUTH, **FORWARDED},
        json={
            "previous_response_id": parent,
            "input": [{"type": "function_call_output", "call_id": "c1", "output": "ok"}],
        },
    )
    assert r.status_code == 400 and len(h.requests) == 1
    r = await h.client.post("/v1/responses", headers=AUTH, json={"input": "x"})
    parent = r.json()["id"]
    r = await h.client.post(
        "/v1/responses",
        headers={**AUTH, **FORWARDED},
        json={
            "previous_response_id": parent,
            "input": [
                {
                    "type": "function_call_output",
                    "call_id": "c1",
                    "output": [{"type": "input_file", "file_url": "http://127.0.0.1/health"}],
                }
            ],
        },
    )
    assert r.status_code == 400 and len(h.requests) == 2


async def test_url_opt_in_never_restores_upstream_local_trust(bridge_factory):
    h = await bridge_factory(profile="basalt", api_key="key", allow_remote_media_urls=True)
    r = await h.client.post(
        "/v1/responses",
        headers={**AUTH, **FORWARDED},
        json={
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_file", "file_url": "https://allowed.example/a.pdf"}
                    ],
                }
            ]
        },
    )
    assert r.status_code == 200
    assert "x-forwarded-for" in h.requests[0][0].headers


async def test_cors_preflight_compressed_media_request_and_error_headers(bridge_factory):
    h = await bridge_factory(api_key="key", profile="basalt", cors_origins=(ORIGIN,))
    preflight = {
        **FORWARDED,
        "origin": ORIGIN,
        "access-control-request-method": "POST",
        "access-control-request-headers": "Authorization, Content-Encoding, X-Client-Request-Id, X-Session-Id",
    }
    r = await h.client.options("/v1/responses", headers=preflight)
    assert r.status_code == 200 and not h.requests
    assert r.headers["access-control-allow-origin"] == ORIGIN
    assert "authorization" in r.headers["access-control-allow-headers"].lower()
    assert "content-encoding" in r.headers["access-control-allow-headers"].lower()
    assert "access-control-allow-credentials" not in r.headers
    headers = {**FORWARDED, "origin": ORIGIN, "content-encoding": "gzip"}
    r = await h.client.post("/v1/responses", headers=headers, content=b"unused")
    assert r.status_code == 401 and r.headers["access-control-allow-origin"] == ORIGIN
    assert not h.requests
    data = b'{"input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,AAAA"}]}]}'
    r = await h.client.post(
        "/v1/responses", headers={**headers, **AUTH}, content=gzip.compress(data)
    )
    assert r.status_code == 200, r.text
    assert r.headers["access-control-allow-origin"] == ORIGIN
    assert "x-request-id" in r.headers["access-control-expose-headers"].lower()
    r = await h.client.post("/v1/responses", headers={**headers, **AUTH}, content=b"invalid")
    assert r.status_code == 400 and r.headers["access-control-allow-origin"] == ORIGIN


async def test_cors_is_opt_in_and_does_not_grant_access(bridge_factory):
    h = await bridge_factory(api_key="key", cors_origins=(ORIGIN,))
    r = await h.client.options(
        "/v1/responses",
        headers={"origin": "https://evil.example", "access-control-request-method": "POST"},
    )
    assert r.status_code == 400 and "access-control-allow-origin" not in r.headers
    h = await bridge_factory()
    r = await h.client.options(
        "/v1/responses", headers={"origin": ORIGIN, "access-control-request-method": "POST"}
    )
    assert r.status_code == 400 and "access-control-allow-origin" not in r.headers
    assert not h.requests


async def test_wildcard_cors_still_requires_the_key(bridge_factory):
    h = await bridge_factory(api_key="key", cors_origins=(ORIGIN, "*"))
    origin = {"origin": "https://anywhere.example"}
    r = await h.client.options(
        "/v1/responses",
        headers={
            **origin,
            "access-control-request-method": "POST",
            "access-control-request-headers": "Authorization",
        },
    )
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "*"
    assert "authorization" in r.headers["access-control-allow-headers"].lower()
    r = await h.client.post("/v1/responses", headers=origin, json={"input": "x"})
    assert r.status_code == 401 and r.headers["access-control-allow-origin"] == "*"
    assert not h.requests
    r = await h.client.post("/v1/responses", headers={**origin, **AUTH}, json={"input": "x"})
    assert r.status_code == 200, r.text
    assert r.headers["access-control-allow-origin"] == "*"


async def test_allow_unauthenticated_accepts_any_client_but_keeps_media_guard(bridge_factory):
    h = await bridge_factory(allow_unauthenticated=True, cors_origins=("*",), profile="basalt")
    headers = {**FORWARDED, "origin": "https://anywhere.example"}
    r = await h.client.post("/v1/responses", headers=headers, json={"input": "x"})
    assert r.status_code == 200, r.text
    assert r.headers["access-control-allow-origin"] == "*"
    image = {"type": "input_image", "image_url": "http://127.0.0.1:18181/health"}
    r = await h.client.post(
        "/v1/responses",
        headers=headers,
        json={"input": [{"role": "user", "content": [image]}]},
    )
    assert r.status_code == 400, r.text
    assert r.json()["error"]["code"] == "remote_media_url_disabled"
    assert len(h.requests) == 1


def test_wildcard_cors_origin_replaces_explicit_origins():
    assert Settings(api_key="key", cors_origins=(ORIGIN, "*")).cors_origins == ("*",)


def test_allow_unauthenticated_conflicts_with_key():
    with pytest.raises(ValueError, match="conflicts with api_key"):
        Settings(api_key="key", allow_unauthenticated=True)


@pytest.mark.parametrize(
    "origin",
    [
        "null",
        "https://*.example.com",
        "https://a/path",
        "https://user:pass@a",
        "https://a?x=1",
        "file:///tmp/a",
    ],
)
def test_invalid_cors_origins_are_rejected(origin):
    with pytest.raises(ValueError, match="exact HTTP"):
        Settings(api_key="key", cors_origins=(origin,))


def test_cors_requires_configured_key():
    with pytest.raises(ValueError, match="requires api_key"):
        Settings(cors_origins=(ORIGIN,))
    assert Settings(allow_unauthenticated=True, cors_origins=(ORIGIN,)).cors_origins == (ORIGIN,)
