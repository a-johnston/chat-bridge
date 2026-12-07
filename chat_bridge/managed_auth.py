"""Verified key identity and request cancellation for managed-key mode."""

import json
import sqlite3
import time
from collections import defaultdict
from dataclasses import dataclass

import anyio
from starlette.responses import JSONResponse

from .errors import APIError
from .keystore import KeyStore, token_digest

POLL_INTERVAL = 1.0


@dataclass(eq=False)
class ActiveRequest:
    scope: anyio.CancelScope
    error: APIError | None = None


class ManagedKeys:
    def __init__(self, path):
        self.store = KeyStore(path)
        self.keys = None  # None is an unavailable store, not an empty store.
        self.checked_at = float("-inf")
        self.lock = anyio.Lock()
        self.active: dict[bytes, set[ActiveRequest]] = defaultdict(set)

    def _error(self, peer):
        if self.keys is None:
            return APIError(
                "Bridge keystore is unavailable.", code="keystore_unavailable", status=503
            )
        if self.keys.get(peer, 0) <= time.time():
            return APIError(
                "Invalid, expired, or revoked bridge API key.", code="invalid_api_key", status=401
            )
        return None

    async def refresh(self, *, force=False):
        async with self.lock:
            if not force and time.monotonic() - self.checked_at < POLL_INTERVAL:
                return
            try:
                self.keys = await anyio.to_thread.run_sync(self.store.snapshot)
            except (OSError, sqlite3.Error, ValueError):
                self.keys = None
            self.checked_at = time.monotonic()
            for peer, requests in self.active.items():
                if (error := self._error(peer)) is not None:
                    for request in requests:
                        if request.error is None:
                            request.error = error
                            request.scope.cancel()

    async def poll(self):
        while True:
            await anyio.sleep(POLL_INTERVAL)
            if self.active:
                await self.refresh(force=True)

    async def serve(self, app, scope, receive, send, authorization):
        given = authorization[0] if len(authorization) == 1 else ""
        peer = token_digest(given[7:]) if given.startswith("Bearer ") else None
        await self.refresh()
        if (error := self._error(peer)) is not None:
            await send_error(error, scope, receive, send)
            return

        scope["state"]["peer_id"] = peer
        started = streaming = finished = False

        async def tracked_send(message):
            nonlocal started, streaming, finished
            await anyio.lowlevel.checkpoint_if_cancelled()
            if message["type"] == "http.response.start":
                started = True
                streaming = any(
                    name == b"content-type" and value.split(b";", 1)[0] == b"text/event-stream"
                    for name, value in message["headers"]
                )
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                finished = True

        with anyio.CancelScope() as cancel_scope:
            request = ActiveRequest(cancel_scope)
            self.active[peer].add(request)
            try:
                await app(scope, receive, tracked_send)
            finally:
                self.active[peer].remove(request)
                if not self.active[peer]:
                    del self.active[peer]
        if request.error is not None and not finished:
            # All upstream cleanup has run. Don't wait indefinitely on a disconnected or slow peer.
            with anyio.move_on_after(0.5):
                try:
                    if not started:
                        await send_error(request.error, scope, receive, send)
                    elif streaming:
                        detail = request.error.body()["error"]
                        data = json.dumps({**detail, "type": "error", "error": detail}).encode()
                        # Chat Completions can relay a partial upstream record. Start a fresh one.
                        await send(
                            {
                                "type": "http.response.body",
                                "body": b"\n\nevent: error\ndata: " + data + b"\n\n",
                            }
                        )
                    else:
                        await send({"type": "http.response.body", "body": b""})
                except OSError:
                    pass


async def send_error(error, scope, receive, send):
    headers = {"www-authenticate": "Bearer"} if error.status == 401 else None
    await JSONResponse(error.body(), status_code=error.status, headers=headers)(
        scope, receive, send
    )
