import httpx
import pytest


@pytest.mark.parametrize("code", [200, 404, 503])
async def test_status_passes_through_native_response(bridge_factory, code):
    raw = b'{"status":"loading","progress":0.5}'
    h = await bridge_factory(
        lambda request, payload: httpx.Response(
            code,
            content=raw,
            headers={"content-type": "application/json", "retry-after": "5"},
        ),
        upstream_api_key="upstream-key",
    )
    response = await h.client.get("/v1/status?verbose=true")
    assert response.status_code == code
    assert response.content == raw
    assert response.headers["content-type"] == "application/json"
    assert response.headers["retry-after"] == "5"
    request, payload = h.requests[0]
    assert request.method == "GET"
    assert str(request.url) == "http://backend/v1/status?verbose=true"
    assert request.headers["authorization"] == "Bearer upstream-key"
    assert "x-forwarded-for" in request.headers
    assert payload is None


async def test_status_requires_bridge_authentication(bridge_factory):
    h = await bridge_factory(api_key="bridge-key")
    response = await h.client.get("/v1/status")
    assert response.status_code == 401
    assert not h.requests


async def test_status_enforces_response_limit(bridge_factory):
    h = await bridge_factory(
        lambda request, payload: httpx.Response(200, content=b"x" * 100),
        max_upstream_bytes=10,
    )
    response = await h.client.get("/v1/status")
    assert response.status_code == 502
