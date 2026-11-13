from dataclasses import dataclass


@dataclass(frozen=True)
class Capabilities:
    images: bool = False
    video: bool = False
    files: bool = False
    tool_media: bool = False
    answer_now: bool = False


PROFILES = {
    "generic": Capabilities(),
    "basalt": Capabilities(images=True, video=True, files=True, tool_media=True, answer_now=True),
    "ninfer": Capabilities(images=True, video=True),
}


@dataclass(frozen=True)
class Settings:
    upstream_url: str = "http://127.0.0.1:8080/v1"
    upstream_api_key: str | None = None
    api_key: str | None = None
    model: str | None = None
    profile: str = "generic"
    capabilities: Capabilities | None = None
    cache_policy: str = "replace"
    cache_entries: int = 256
    cache_bytes: int = 256 * 1024 * 1024
    max_body_bytes: int = 64 * 1024 * 1024
    timeout: float = 600.0

    def __post_init__(self):
        if self.profile not in PROFILES:
            raise ValueError(f"unknown profile: {self.profile}")
        if self.cache_policy not in ("lru", "replace"):
            raise ValueError("cache_policy must be lru or replace")
        if min(self.cache_entries, self.cache_bytes, self.max_body_bytes, self.timeout) <= 0:
            raise ValueError("cache limits, payload limit and timeout must be positive")

    @property
    def caps(self):
        return self.capabilities or PROFILES[self.profile]

    def endpoint(self, path):
        return self.upstream_url.rstrip("/") + "/" + path.lstrip("/")

    def root_endpoint(self, path):
        base = self.upstream_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        return base + "/" + path.lstrip("/")
