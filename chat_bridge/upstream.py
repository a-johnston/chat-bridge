import json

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
