import logging

import httpx
import pytest

from chat_bridge import Settings, create_app


@pytest.mark.parametrize(
    "result,level,message",
    [
        (200, logging.INFO, "Upstream reachable:"),
        (401, logging.WARNING, "Upstream reachable, but startup check"),
        (503, logging.WARNING, "Upstream reachable, but startup check"),
        (
            httpx.ConnectError("secret connection details"),
            logging.WARNING,
            "Cannot reach upstream:",
        ),
        (httpx.ReadTimeout("secret timeout details"), logging.WARNING, "Cannot reach upstream:"),
        (TimeoutError(), logging.WARNING, "Cannot reach upstream:"),
    ],
)
async def test_startup_reports_upstream_without_preventing_startup(caplog, result, level, message):
    requests = []

    async def handle(request):
        requests.append(request)
        if isinstance(result, Exception):
            raise result
        return httpx.Response(result)

    # A base path can carry a tenant token: the log names <upstream>/models, never the path.
    settings = Settings(
        upstream_url="http://backend/secret-tenant/v1",
        upstream_api_key="private-token",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        app = create_app(settings, client)
        with caplog.at_level(logging.INFO, logger="uvicorn.error"):
            async with app.router.lifespan_context(app):
                assert app.state.client is client
        assert not client.is_closed
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "GET" and request.url.path == "/secret-tenant/v1/models"
    assert request.headers["authorization"] == "Bearer private-token"
    assert request.headers["x-forwarded-for"] == "unknown"
    assert all(value <= 5 for value in request.extensions["timeout"].values())
    assert message in caplog.text
    assert "GET <upstream>/models" in caplog.text and "/v1/models" not in caplog.text
    assert caplog.records[-1].levelno == level
    assert "secret" not in caplog.text and "private-token" not in caplog.text
