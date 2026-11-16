"""Fail-closed local access checks. Forwarding metadata can remove trust, never grant it."""

import hmac
import ipaddress
from urllib.parse import urlsplit

from starlette.requests import Request
from starlette.responses import JSONResponse

from .errors import APIError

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
    def __init__(self, app, api_key, allow_unauthenticated=False):
        self.app, self.api_key = app, api_key
        self.allow_unauthenticated = allow_unauthenticated

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        reason = remote_reason(request)
        # Always recorded: the remote media URL guard applies even when access is open.
        scope.setdefault("state", {})["remote_reason"] = reason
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
            headers = {"www-authenticate": "Bearer"} if error.status == 401 else None
            await JSONResponse(error.body(), status_code=error.status, headers=headers)(
                scope, receive, send
            )
        else:
            await self.app(scope, receive, send)


def validate_media_urls(messages):
    """Inspect complete reconstructed history, including tool results and cached media.

    Do not DNS-resolve then trust a URL here: the upstream may follow redirects or resolve it
    again. Remote clients use inline data by default; URL opt-in needs an upstream allowlist.
    """
    for message in messages:
        if not isinstance(message.get("content"), list):
            continue
        for part in message["content"]:
            kind = part.get("type")
            value = None
            # Raw Chat Completions input reaches this check unvalidated: tolerate any shape,
            # and treat a bare string where an object belongs as a possible URL (fail closed).
            if kind in ("image_url", "video_url", "file"):
                value = part.get(kind)
                if isinstance(value, dict):
                    value = value.get("file_url" if kind == "file" else "url")
            if isinstance(value, str) and value[:5].lower() != "data:":
                raise APIError(
                    "Remote media URLs are disabled. Upload data: URLs instead, or have the "
                    "operator enable --allow-remote-media-urls with upstream URL restrictions.",
                    "input",
                    "remote_media_url_disabled",
                )
