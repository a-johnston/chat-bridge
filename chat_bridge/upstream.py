import asyncio
import json
import time

import anyio

from .errors import APIError


def parse_json(data):
    def reject_constant(value):
        raise ValueError("Non-finite JSON number")

    try:
        return json.loads(data, parse_constant=reject_constant)
    except (ValueError, UnicodeError, RecursionError):
        raise APIError(
            "Backend emitted invalid JSON.", code="invalid_upstream_response", status=502
        ) from None


async def read_limited(response, limit):
    body = bytearray()
    async for chunk in response.aiter_bytes():
        body.extend(chunk)
        if len(body) > limit:
            raise APIError(
                "Backend response exceeds the byte limit.",
                code="upstream_response_too_large",
                status=502,
            )
    return bytes(body)


async def wait_for_headers(request, pending, interval):
    """Allow quick upstream failures to keep their HTTP status, with a bounded grace period.

    The pending operation is not cancelled on timeout: it becomes part of the SSE producer.
    A peer that leaves during the grace period must not leave inference running in the back.
    """

    async def disconnected():
        while (await request.receive())["type"] != "http.disconnect":
            pass

    watcher = asyncio.create_task(disconnected())
    try:
        done, _ = await asyncio.wait(
            {pending, watcher}, timeout=interval, return_when=asyncio.FIRST_COMPLETED
        )
        if watcher in done:
            raise APIError(
                "Client disconnected while waiting for backend headers.",
                code="client_disconnected",
                status=499,
            )
        if pending in done:
            pending.result()
    finally:
        with anyio.CancelScope(shield=True):
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)


async def with_heartbeats(source, interval):
    """Yield None on a wall-clock interval without cancelling a pending upstream read.

    One pending anext and the caller's backpressure bound buffering. This also covers the
    time spent waiting for upstream headers, not just idle periods between SSE records.
    """
    iterator = aiter(source)
    pending = None
    deadline = time.monotonic() + interval
    try:
        while True:
            if pending is None:
                pending = asyncio.create_task(anext(iterator))
            done, _ = await asyncio.wait({pending}, timeout=max(0, deadline - time.monotonic()))
            if time.monotonic() >= deadline:
                deadline = time.monotonic() + interval
                yield None
            if done:
                current, pending = pending, None
                try:
                    value = current.result()
                except StopAsyncIteration:
                    return
                yield value
    finally:
        with anyio.CancelScope(shield=True):
            if pending is not None:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            await iterator.aclose()


async def chat_events(response, limit):
    """Parse SSE records independently of transport chunks, including multiline data."""
    buffer, lines = b"", []
    total = 0
    done = object()

    def record():
        data = b"\n".join(line[5:].lstrip(b" ") for line in lines if line.startswith(b"data:"))
        lines.clear()
        if not data:
            return None
        if data.strip() == b"[DONE]":
            return done
        return parse_json(data)

    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > limit:
            raise APIError(
                "Backend stream exceeds the byte limit.",
                code="upstream_response_too_large",
                status=502,
            )
        complete = (buffer + chunk).split(b"\n")
        buffer = complete.pop()
        for line in complete:
            line = line.rstrip(b"\r")
            if line:
                lines.append(line)
                continue
            value = record()
            if value is done:
                return
            if value is not None:
                yield value
    if buffer:
        lines.append(bytes(buffer).rstrip(b"\r"))
    value = record()
    if value is not None and value is not done:
        yield value
