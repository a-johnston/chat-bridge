"""Fail-closed local access checks. Forwarding metadata can remove trust, never grant it."""

import hmac
import ipaddress
from urllib.parse import urlsplit

from starlette.requests import Request

from .errors import APIError
from .managed_auth import send_error

FORWARDING_HEADERS = {
    "forwarded",
    "via",
    "x-real-ip",
    "x-client-ip",
    "client-ip",
    "true-client-ip",
    "x-cluster-client-ip",
    "fastly-client-ip",
    "x-originating-ip",
    "x-remote-ip",
    "x-remote-addr",
    "x-host",
    "x-proxyuser-ip",
    "wl-proxy-client-ip",
    "proxy-connection",
}
FORWARDING_PREFIXES = (
    "x-forwarded-",
    "x-original-",
    "x-envoy-",
    "x-amzn-",
    "x-azure-",
    "x-appengine-",
    "cf-",
    "tailscale-",
)


def loopback(address):
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return (getattr(ip, "ipv4_mapped", None) or ip).is_loopback


def local_host(value):
    if not value or value != value.strip() or any(c.isspace() for c in value):
        return False
    try:
        parsed = urlsplit("//" + value)
        # Accessing port also validates malformed/out-of-range ports.
        _ = parsed.port
        if parsed.username is not None or parsed.path or parsed.query or parsed.fragment:
            return False
        host = parsed.hostname or ""
    except ValueError:
        return False
    return host.lower().rstrip(".") == "localhost" or loopback(host)


def remote_reason(request):
    if not request.client or not loopback(request.client.host):
        return "non-loopback or unknown peer"
    names = [
        name.decode("latin-1").lower().replace("_", "-") for name, _ in request.scope["headers"]
    ]
    if any(n in FORWARDING_HEADERS or n.startswith(FORWARDING_PREFIXES) for n in names):
        return "forwarding headers"
    hosts = request.headers.getlist("host")
    if len(hosts) != 1 or not local_host(hosts[0]):
        return "non-loopback or invalid Host"
    if "origin" in names or any(
        v.strip().lower() != "none" for v in request.headers.getlist("sec-fetch-site")
    ):
        return "browser origin"
    return None


class AccessControl:
    def __init__(self, app, api_key, allow_unauthenticated=False, managed_keys=None):
        self.app, self.api_key = app, api_key
        self.allow_unauthenticated = allow_unauthenticated
        self.managed_keys = managed_keys

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        reason = remote_reason(request)
        # Always recorded: the remote media URL guard applies even when access is open.
        scope.setdefault("state", {}).update(remote_reason=reason, peer_id=None)
        if self.managed_keys is not None:
            return await self.managed_keys.serve(
                self.app, scope, receive, send, request.headers.getlist("authorization")
            )
        error = None
        if self.api_key:
            given = request.headers.getlist("authorization")
            if len(given) != 1 or not hmac.compare_digest(
                given[0].encode(), ("Bearer " + self.api_key).encode()
            ):
                error = APIError("Invalid bridge API key.", code="invalid_api_key", status=401)
        elif reason and not self.allow_unauthenticated:
            error = APIError(
                "Set an API key (--api-key, CHAT_BRIDGE_API_KEY, or --generate-api-key) to "
                f"accept remote, forwarded, or browser-origin requests ({reason}), or start "
                "the bridge with --allow-unauthenticated. Loopback binding alone does not make "
                "a proxy request local.",
                code="api_key_required",
                status=403,
            )
        if error:
            await send_error(error, scope, receive, send)
        else:
            await self.app(scope, receive, send)


# Keys whose string value a backend may read as a media location (a URL or a local path), across
# the part shapes backends accept: OpenAI, llama.cpp, Responses and Anthropic (Basalt reads all
# of them, including a document's nested content blocks). Matched at any depth, whatever the part
# type, so a shape the bridge has never seen still fails closed. A bare string where an object
# belongs ("file": "http://...") counts as a location too.
LOCATION_KEYS = frozenset(
    {"url", "path", "source", "file", "file_url", "image_url", "video_url", "input_video"}
)


def media_locations(content):
    """Every string under a location key in message content (a list, or one part object)."""
    stack = [(None, content)]  # Iterative: client JSON may nest deeper than the recursion limit.
    while stack:
        key, value = stack.pop()
        if isinstance(value, str):
            if key in LOCATION_KEYS:
                yield value
        elif isinstance(value, dict):
            stack.extend(value.items())
        elif isinstance(value, list):
            stack.extend((None, item) for item in value)


def validate_media_urls(messages):
    """Inspect complete reconstructed history, including tool results and cached media.

    Do not DNS-resolve then trust a URL here: the upstream may follow redirects or resolve it
    again. Remote clients use inline data by default; URL opt-in needs an upstream allowlist.
    """
    for message in messages:
        content = message.get("content")
        if not isinstance(content, (list, dict)):
            continue
        # Raw Chat Completions input reaches this check unvalidated: tolerate any shape.
        if any(value[:5].lower() != "data:" for value in media_locations(content)):
            raise APIError(
                "Remote media URLs are disabled. Upload data: URLs instead, or have the "
                "operator enable --allow-remote-media-urls with upstream URL restrictions.",
                "input",
                "remote_media_url_disabled",
            )
