import asyncio

import pytest
from conftest import completion
from test_streaming import serve

MESSAGES = [{"role": "user", "content": "x"}]


@pytest.mark.parametrize(
    "path,body",
    [
        ("/v1/chat/completions", {"messages": MESSAGES}),
        # Streaming, but the backend has not sent response headers yet.
        ("/v1/chat/completions", {"messages": MESSAGES, "stream": True}),
        ("/v1/responses", {"input": "x"}),
    ],
)
async def test_disconnect_while_waiting_for_backend_cancels_upstream(bridge_factory, path, body):
    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def respond(request, payload):
        if not entered.is_set():
            entered.set()
            try:
                await asyncio.Event().wait()  # Generation that would otherwise never finish.
            finally:
                cancelled.set()
        return completion()

    h = await bridge_factory(respond)
    headers = {"x-client-request-id": "gone"}
    async with serve(h.app) as client:
        pending = asyncio.create_task(client.post(path, headers=headers, json=body))
        await asyncio.wait_for(entered.wait(), 2)
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await asyncio.wait_for(cancelled.wait(), 2)  # Not left running until the backend ends.
        assert not h.app.state.cache.entries
        # Cleanup releases the client request ID alias, so a retry can reuse it.
        for _ in range(100):
            retry = await client.post(path, headers=headers, json=body)
            if retry.status_code == 200:
                break
            assert retry.json()["error"]["code"] == "invalid_client_request_id"
            await asyncio.sleep(0.005)
        assert retry.status_code == 200, retry.text
