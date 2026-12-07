import asyncio
import json
import os
import stat
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
from conftest import completion
from test_streaming import chunk, serve

from chat_bridge.__main__ import main
from chat_bridge.keystore import KeyStore, token_digest


def test_keys_commands_manage_db_offline(tmp_path, monkeypatch, capsys):
    path = tmp_path / "private" / "keys.db"
    monkeypatch.setenv("CHAT_BRIDGE_KEYSTORE", str(path))

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["chat-bridge", "keys", *args])
        main()
        return capsys.readouterr()

    assert cli("list").out == ""
    assert not path.exists()
    result = cli("add", "--ttl", "24h", "--label", "guest\tA")
    token = result.out.strip()
    key_id = result.err.split()[1]
    store = KeyStore(path)
    assert token_digest(token) in store.snapshot()
    assert token.encode() not in path.read_bytes()
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    listing = cli("list").out.strip().split("\t")
    assert listing[:2] == [key_id, "active"]
    assert json.loads(listing[3]) == "guest\tA"
    assert cli("revoke", key_id).out == f"Revoked {key_id}\n"
    assert not store.snapshot()
    assert "\trevoked\t" in cli("list").out
    assert cli("revoke", key_id).out == f"Revoked {key_id}\n"
    with pytest.raises(SystemExit, match="2"):
        cli("revoke", "unknown")
    with pytest.raises(SystemExit, match="2"):
        cli("add", "--ttl", "0h")


def test_concurrent_adds_are_not_lost(tmp_path):
    store = KeyStore(tmp_path / "keys.db")
    with ThreadPoolExecutor(max_workers=8) as pool:
        added = list(pool.map(lambda i: store.add(86400, str(i)), range(24)))
    assert set(store.snapshot()) == {token_digest(row[1]) for row in added}
    assert len({row[0] for row in added}) == 24


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr("chat_bridge.managed_auth.POLL_INTERVAL", 0.02)
    return KeyStore(tmp_path / "keys.db")


def auth(token, **headers):
    return {"authorization": "Bearer " + token, **headers}


async def test_managed_mode_never_falls_back_to_local_access(store, bridge_factory):
    h = await bridge_factory(keystore=store.path, cors_origins=("https://guest.example",))
    headers = {"origin": "https://guest.example"}
    r = await h.client.get("/health", headers=headers)
    assert r.status_code == 503
    assert r.headers["access-control-allow-origin"] == headers["origin"]
    _, token, _ = store.add(3600, "guest")
    await asyncio.sleep(0.03)
    assert (await h.client.get("/health", headers=auth(token, **headers))).status_code == 200
    r = await h.client.get("/health")
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    assert (await h.client.get("/health", headers=auth("bad"))).status_code == 401
    assert (
        await h.client.get(
            "/health", headers=[("authorization", "Bearer " + token), ("authorization", "bad")]
        )
    ).status_code == 401
    store.path.unlink()
    await asyncio.sleep(0.03)
    assert (await h.client.get("/health", headers=auth(token))).status_code == 503


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_revocation_while_waiting_for_headers(store, bridge_factory, chat, stream):
    key_id, token, _ = store.add(3600, "guest")
    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def respond(request, payload):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    h = await bridge_factory(respond, keystore=store.path)
    path = "/v1/chat/completions" if chat else "/v1/responses"
    body = {"messages": [{"role": "user", "content": "x"}]} if chat else {"input": "x"}
    work = asyncio.create_task(
        h.client.post(path, headers=auth(token), json={**body, "stream": stream})
    )
    await asyncio.wait_for(entered.wait(), 2)
    store.revoke(key_id)
    r = await asyncio.wait_for(work, 2)
    assert cancelled.is_set()
    assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"
    assert not h.app.state.cache.nodes


class PausedStream(httpx.AsyncByteStream):
    def __init__(self):
        self.closed = asyncio.Event()
        self.resume = asyncio.Event()

    async def __aiter__(self):
        yield b"data: " + json.dumps(chunk({"content": "visible"})).encode() + b"\n\n"
        await self.resume.wait()
        yield b"data: " + json.dumps(chunk({"content": "after"}, finish="stop")).encode() + b"\n\n"
        yield b"data: [DONE]\n\n"

    async def aclose(self):
        self.closed.set()

    def response(self):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=self)


async def read_visible(lines):
    async for line in lines:
        if '"visible"' in line:
            return
    raise AssertionError("stream ended before first token")


@pytest.mark.parametrize("chat", [False, True])
async def test_revocation_cancels_only_the_issuing_peers_streams(store, bridge_factory, chat):
    key_id, token, _ = store.add(3600, "revoked guest")
    _, other_token, _ = store.add(3600, "unaffected guest")
    streams = [PausedStream() for _ in range(3)]
    upstreams = iter(streams)
    h = await bridge_factory(lambda *_: next(upstreams).response(), keystore=store.path)
    body = {"messages": [{"role": "user", "content": "x"}]} if chat else {"input": "x"}
    path = "/v1/chat/completions" if chat else "/v1/responses"
    body["stream"] = True
    hdr = {"x-session-id": "shared", "x-client-request-id": "alias"}
    async with serve(h.app) as client:
        async with (
            client.stream("POST", path, json=body, headers=auth(token, **hdr)) as first,
            client.stream("POST", path, json=body, headers=auth(other_token, **hdr)) as other,
            client.stream("POST", path, json=body, headers=auth(token)) as second,
        ):
            first_lines, other_lines, second_lines = (
                r.aiter_lines() for r in (first, other, second)
            )
            for lines in (first_lines, other_lines, second_lines):
                await asyncio.wait_for(read_visible(lines), 2)
            assert (
                h.requests[0][0].headers["x-session-id"] != h.requests[1][0].headers["x-session-id"]
            )
            store.revoke(key_id)
            for lines in (first_lines, second_lines):

                async def tail(iterator):
                    return [line async for line in iterator]

                text = "\n".join(await asyncio.wait_for(tail(lines), 2))
                assert "invalid_api_key" in text and "event: error" in text
                assert "[DONE]" not in text and "response.completed" not in text
            assert streams[0].closed.is_set() and streams[2].closed.is_set()
            assert not streams[1].closed.is_set()
            assert not h.app.state.cache.nodes
            streams[1].resume.set()
            text = "\n".join(await asyncio.wait_for(tail(other_lines), 2))
            assert '"after"' in text
            assert ("[DONE]" if chat else "response.completed") in text
            assert streams[1].closed.is_set()


async def test_expiry_stops_idle_stream_even_under_downstream_backpressure(
    store, bridge_factory, monkeypatch
):
    _, token, expiry = store.add(3600, "guest")
    clock = SimpleNamespace(time=time.time, monotonic=time.monotonic)
    monkeypatch.setattr("chat_bridge.managed_auth.time", clock)
    stream = PausedStream()
    h = await bridge_factory(lambda *_: stream.response(), keystore=store.path)
    blocked = asyncio.Event()

    async def app(scope, receive, send):
        async def slow_send(message):
            if b'"visible"' in message.get("body", b""):
                blocked.set()
                await asyncio.Event().wait()
            await send(message)

        await h.app(scope, receive, slow_send)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        work = asyncio.create_task(
            client.post("/v1/responses", json={"input": "x", "stream": True}, headers=auth(token))
        )
        await asyncio.wait_for(blocked.wait(), 2)
        clock.time = lambda: expiry
        response = await asyncio.wait_for(work, 2)
    assert stream.closed.is_set()
    assert "invalid_api_key" in response.text and "response.completed" not in response.text
    assert not h.app.state.cache.nodes


async def test_stored_responses_belong_to_the_peer(store, bridge_factory):
    _, token, _ = store.add(3600, "guest")
    _, other, _ = store.add(3600, "other")
    h = await bridge_factory(keystore=store.path)
    first = await h.client.post("/v1/responses", headers=auth(token), json={"input": "private"})
    rid = first.json()["id"]
    path = f"/v1/responses/{rid}"
    assert (await h.client.get(path, headers=auth(other))).status_code == 404
    assert (await h.client.delete(path, headers=auth(other))).status_code == 404
    body = {"input": "follow-up", "previous_response_id": rid}
    r = await h.client.post("/v1/responses", headers=auth(other), json=body)
    assert r.status_code == 404 and r.json()["error"]["code"] == "previous_response_not_found"
    assert len(h.requests) == 1
    assert (await h.client.get(path, headers=auth(token))).status_code == 200
    assert (await h.client.post("/v1/responses", headers=auth(token), json=body)).status_code == 200
    assert h.requests[0][0].headers["x-session-id"] == h.requests[1][0].headers["x-session-id"]
    assert (await h.client.delete(path, headers=auth(token))).status_code == 200


async def test_managed_interrupt_checks_owner_and_targets_exact_request(store, bridge_factory):
    _, token, _ = store.add(3600, "guest")
    _, other, _ = store.add(3600, "other")
    entered, release = asyncio.Event(), asyncio.Event()

    async def respond(request, payload):
        if request.url.path.endswith("answer_now"):
            return {"request_id": "native-1"}
        entered.set()
        await release.wait()
        return completion()

    h = await bridge_factory(respond, keystore=store.path, profile="basalt")
    hdr = {"x-client-request-id": "alias", "x-session-id": "shared"}
    work = asyncio.create_task(
        h.client.post("/v1/responses", headers=auth(token, **hdr), json={"input": "x"})
    )
    await asyncio.wait_for(entered.wait(), 2)
    rid = h.requests[0][0].headers["x-client-request-id"]
    for body in ({"request_id": "alias"}, {"response_id": rid}, {"session_id": "shared"}):
        r = await h.client.post("/v1/answer_now", headers=auth(other), json=body)
        assert r.status_code == 404
        r = await h.client.post("/v1/answer_now", headers=auth(token), json=body)
        assert r.status_code == 200 and r.json()["request_id"] == rid
        assert h.requests[-1][1] == {"request_id": rid}
    assert len(h.requests) == 4
    release.set()
    assert (await asyncio.wait_for(work, 2)).status_code == 200
