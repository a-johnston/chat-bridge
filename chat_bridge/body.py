import json
import zlib

import anyio
from starlette.requests import Request

from .errors import APIError

try:
    from compression import zstd
except ImportError:
    from backports import zstd


async def json_body(request: Request, limit: int):
    encoding = request.headers.get("content-encoding", "identity").strip().lower()
    if encoding not in ("identity", "gzip", "zstd"):
        raise APIError(
            "Supported Content-Encoding: identity, gzip, zstd (one coding).",
            code="unsupported_content_encoding",
            status=415,
        )
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > limit:
            raise APIError(
                "Compressed/request body exceeds the byte limit.",
                code="payload_too_large",
                status=413,
            )
    # Decoding a body near the limit takes a few hundred ms: keep it off the event loop, where
    # it would stall every other stream's heartbeats.
    return await anyio.to_thread.run_sync(decode, bytes(data), encoding, limit)


def decode(raw, encoding, limit):
    if encoding != "identity":
        raw = decompress(raw, encoding, limit)
    try:
        body = json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
    except (ValueError, UnicodeError, RecursionError):
        raise APIError("Body must be valid UTF-8 JSON.", code="invalid_json") from None
    if not isinstance(body, dict):
        raise APIError("Body must be a JSON object.")
    return body


def decompress(data, encoding, limit):
    output = bytearray()
    if not data:
        raise APIError("Empty compressed body.", code="invalid_compressed_body")
    try:
        # Accept concatenated gzip members/zstd frames, but reject truncation and trailing junk.
        while data:
            decoder = (
                zlib.decompressobj(16 + zlib.MAX_WBITS)
                if encoding == "gzip"
                else zstd.ZstdDecompressor()
            )
            output.extend(decoder.decompress(data, max_length=limit - len(output) + 1))
            if len(output) > limit:
                raise APIError(
                    "Decompressed body exceeds the byte limit.",
                    code="payload_too_large",
                    status=413,
                )
            if encoding == "zstd":
                while not decoder.eof and not decoder.needs_input:
                    output.extend(decoder.decompress(b"", max_length=limit - len(output) + 1))
                    if len(output) > limit:
                        raise APIError(
                            "Decompressed body exceeds the byte limit.",
                            code="payload_too_large",
                            status=413,
                        )
            if not decoder.eof:
                raise ValueError("truncated frame")
            data = decoder.unused_data
    except (ValueError, zlib.error, zstd.ZstdError):
        raise APIError(
            "Damaged, truncated, or invalid compressed body.", code="invalid_compressed_body"
        ) from None
    return bytes(output)
