"""Request-scoped upstream selection for applications embedding chat-bridge."""

import json
from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol

from .errors import APIError
from .translate import MANAGED_FIELDS, TRANSLATED_FIELDS

# A level's fields may set reasoning_effort: it replaces the client's.
RESERVED_FIELDS = MANAGED_FIELDS | (TRANSLATED_FIELDS - {"reasoning_effort"})


@dataclass(frozen=True)
class Reasoning:
    """A model's reasoning efforts: the native Chat Completions fields each level adds to an
    upstream request, and the level used when a request names none."""

    levels: Mapping[str, Mapping[str, Any]]
    default: str

    def __post_init__(self):
        if not self.levels or not all(isinstance(k, str) and k for k in self.levels):
            raise ValueError("reasoning levels need nonempty names")
        if self.default not in self.levels:
            raise ValueError(f"default reasoning effort {self.default!r} is not a level")
        for name, native in self.levels.items():
            if not isinstance(native, Mapping):
                raise ValueError(f"reasoning level {name!r} must be an object")
            if reserved := sorted(native.keys() & RESERVED_FIELDS):
                raise ValueError(f"reasoning level {name!r} cannot set {reserved[0]}")
            try:
                json.dumps(native, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"reasoning level {name!r} must hold JSON values") from exc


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

    def reasoning(self, model: str | None) -> Reasoning | None:
        """Optional: the model's reasoning efforts, or None to forward the client's effort
        unchanged. Called before acquire, so it must not activate a backend."""
        ...


class StaticRouter:
    def __init__(self, target):
        self.target = target

    async def list_models(self, fetch):
        return await fetch(self.target, self.target.endpoint("models"))

    def reasoning(self, model):
        return None

    @asynccontextmanager
    async def acquire(self, model):
        yield self.target

    @asynccontextmanager
    async def inspect(self):
        yield self.target
