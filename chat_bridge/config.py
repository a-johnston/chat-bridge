import math
from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Capabilities:
    """Backend extensions a profile translates for. What the model accepts is the upstream's call.

    tool_media: the backend accepts media parts in tool messages. Otherwise the bridge moves tool
    result media into a user message after the batch of results.
    answer_now: the backend serves POST /v1/answer_now.
    """

    tool_media: bool = False
    answer_now: bool = False


PROFILES = {
    "generic": Capabilities(),
    "basalt": Capabilities(tool_media=True, answer_now=True),
    "ninfer": Capabilities(),
}

MEDIA_KINDS = ("images", "video", "files")


def default_upstream(profile: str) -> str:
    port = 8091 if profile == "basalt" else 8080
    return f"http://127.0.0.1:{port}/v1"


@dataclass(frozen=True)
class Settings:
    upstream_url: str | None = None
    upstream_api_key: str | None = None
    api_key: str | None = None
    model: str | None = None
    profile: str = "generic"
    # Media kinds to accept; None forwards all of them and lets the upstream decide.
    media: tuple[str, ...] | None = None
    cache_branches: int = 256
    cache_bytes: int = 256 * 1024 * 1024
    # As Basalt's own default: a client that lost its chain resends its whole history.
    max_body_bytes: int = 256 * 1024 * 1024
    max_upstream_bytes: int = 256 * 1024 * 1024
    timeout: float = 600.0
    heartbeat_interval: float = 15.0
    cors_origins: tuple[str, ...] = ()
    allow_remote_media_urls: bool = False
    # Accept remote, proxied, and browser requests without a key. Media URL policy is separate.
    allow_unauthenticated: bool = False

    def __post_init__(self):
        if self.profile not in PROFILES:
            raise ValueError(f"unknown profile: {self.profile}")
        if self.upstream_url is None:
            object.__setattr__(self, "upstream_url", default_upstream(self.profile))
        if self.media is not None:
            unknown = set(self.media) - set(MEDIA_KINDS)
            if unknown:
                raise ValueError(f"unknown media kind: {', '.join(sorted(unknown))}")
            object.__setattr__(self, "media", tuple(k for k in MEDIA_KINDS if k in self.media))
        limits = (
            self.cache_branches,
            self.cache_bytes,
            self.max_body_bytes,
            self.max_upstream_bytes,
            self.timeout,
            self.heartbeat_interval,
        )
        if any(not math.isfinite(value) or value <= 0 for value in limits):
            raise ValueError(
                "cache limits, byte limits, timeout and heartbeat interval "
                "must be finite and positive"
            )
        for name in ("api_key", "upstream_api_key"):
            key = getattr(self, name)
            if key is not None:
                if not isinstance(key, str) or not key.strip():
                    raise ValueError(f"{name} must be nonempty when configured")
                object.__setattr__(self, name, key.strip())
        if self.allow_unauthenticated and self.api_key is not None:
            raise ValueError("allow_unauthenticated conflicts with api_key")
        if self.cors_origins and not (self.api_key or self.allow_unauthenticated):
            raise ValueError(
                "cors_origins requires api_key (--api-key, CHAT_BRIDGE_API_KEY, or "
                "--generate-api-key) or allow_unauthenticated (--allow-unauthenticated)"
            )
        origins = []
        for origin in self.cors_origins:
            if origin == "*":
                origins.append(origin)
                continue
            try:
                parsed = urlsplit(origin)
                _ = parsed.port
                valid = (
                    parsed.scheme in ("http", "https")
                    and parsed.hostname
                    and parsed.username is None
                    and parsed.path in ("", "/")
                    and not parsed.query
                    and not parsed.fragment
                    and "*" not in origin
                    and not any(c.isspace() for c in origin)
                )
            except ValueError:
                valid = False
            if not valid:
                raise ValueError(f"cors origin must be an exact HTTP(S) origin or '*': {origin!r}")
            origins.append(origin.rstrip("/"))
        # A wildcard allows every origin; explicit entries beside it are redundant.
        origins = ["*"] if "*" in origins else origins
        object.__setattr__(self, "cors_origins", tuple(dict.fromkeys(origins)))

    @property
    def caps(self):
        return PROFILES[self.profile]

    def allows(self, kind):
        return self.media is None or kind in self.media

    def endpoint(self, path):
        return self.upstream_url.rstrip("/") + "/" + path.lstrip("/")

    def root_endpoint(self, path):
        base = self.upstream_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        return base + "/" + path.lstrip("/")
