"""Request-scoped upstream selection for applications embedding chat-bridge."""

from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Protocol

from .errors import APIError


@dataclass(frozen=True)
class HttpUpstream:
    url: str
    model: str | None = None  # None preserves the client's model field.
    api_key: str | None = None
    name: str = "generic"

    tool_media = False
    interrupt = None

    def endpoint(self, path):
        return self.url.rstrip("/") + "/" + path

    async def properties(self, fetch, settings):
        return {}


class Basalt(HttpUpstream):
    tool_media = True

    async def interrupt(self, post, payload):
        result = await post(self.endpoint("answer_now"), payload)
        if not isinstance(result, dict):
            raise APIError(
                "Invalid backend answer_now response.", code="invalid_upstream_response", status=502
            )
        return result

    async def properties(self, fetch, settings):
        native = await fetch(self.url.rstrip("/").removesuffix("/v1") + "/props")
        if not isinstance(native, dict):
            raise APIError(
                "Invalid backend props response.", code="invalid_upstream_response", status=502
            )
        if isinstance(native.get("basalt"), dict):
            enabled = {"compressed_requests", "logprobs", "answer_now"}
            if settings.allows("files"):
                enabled.add("documents")
            if settings.allows("video"):
                enabled.add("video")
            native["basalt"]["capabilities"] = [
                c for c in native["basalt"].get("capabilities", []) if c in enabled
            ]
        return native


def http_upstream(profile, url, model=None, api_key=None):
    cls = {"generic": HttpUpstream, "basalt": Basalt, "ninfer": HttpUpstream}[profile]
    return cls(url, model, api_key, profile)


class Router(Protocol):
    async def list_models(self, fetch): ...

    def acquire(self, model: str | None) -> AbstractAsyncContextManager[HttpUpstream]: ...

    def inspect(self) -> AbstractAsyncContextManager[HttpUpstream | None]:
        """Pin an already active target without starting or switching one."""
        ...


class StaticRouter:
    def __init__(self, target):
        self.target = target

    async def list_models(self, fetch):
        return await fetch(self.target, self.target.endpoint("models"))

    @asynccontextmanager
    async def acquire(self, model):
        yield self.target

    @asynccontextmanager
    async def inspect(self):
        yield self.target
