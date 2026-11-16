import argparse
import os
import secrets
import string
from dataclasses import replace

import uvicorn

from .app import create_app
from .config import PROFILES, Settings, default_upstream

# Lowercase only, so a key typed by hand on another machine needs no Shift.
KEY_ALPHABET = string.ascii_lowercase + string.digits
KEY_LENGTH = 16  # About 83 bits: ample against online guessing, which is the only exposure.
KEY_LENGTH_RANGE = (8, 256)
KEY_GROUP = 4


def generate_api_key(length):
    """Random key of `length` characters, in dash-separated groups that are part of the key."""
    chars = "".join(secrets.choice(KEY_ALPHABET) for _ in range(length))
    return "-".join(chars[i : i + KEY_GROUP] for i in range(0, length, KEY_GROUP))


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Show effective defaults while preserving the environment-variable reference layout."""


def main():
    defaults_parser = argparse.ArgumentParser(add_help=False)
    defaults_parser.add_argument("--profile", default=os.getenv("CHAT_BRIDGE_PROFILE", "generic"))
    defaults, _ = defaults_parser.parse_known_args()
    parser = argparse.ArgumentParser(
        description="Stateful Responses API → local Chat Completions",
        formatter_class=HelpFormatter,
        epilog=(
            "Environment variables:\n"
            "  CHAT_BRIDGE_UPSTREAM          Default for --upstream.\n"
            "  CHAT_BRIDGE_PROFILE           Default for --profile.\n"
            "  CHAT_BRIDGE_MODEL             Default for --model; unset means no fallback.\n"
            "  CHAT_BRIDGE_API_KEY           Default for --api-key. Without a key, only direct\n"
            "                                local non-browser requests are allowed (no proxy\n"
            "                                headers) unless --allow-unauthenticated.\n"
            "  CHAT_BRIDGE_UPSTREAM_API_KEY  Upstream bearer token; unset sends no Authorization.\n"
            "\n"
            "Option defaults above reflect the current environment. CLI options override them.\n"
            "Run one worker: the response cache is in-memory and not shared across processes."
        ),
    )
    parser.add_argument(
        "--upstream",
        default=os.getenv("CHAT_BRIDGE_UPSTREAM", default_upstream(defaults.profile)),
        help="Upstream Chat Completions base URL, normally including /v1; not the full endpoint. "
        "Defaults to port 8080, or 8091 for basalt",
    )
    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default=os.getenv("CHAT_BRIDGE_PROFILE", "generic"),
        help="Backend translation preset: generic (text/tools), basalt (media/answer-now), "
        "ninfer (images/video). Does not select a model or enable backend capabilities",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("CHAT_BRIDGE_MODEL"),
        help="Optional fallback model ID when neither the request nor its predecessor "
        "supplies one. "
        "None means no fallback: clients must select a model for new chains. "
        "Does not load a model, change /v1/models, or automatically discover a default",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Listen address; non-loopback addresses require an API key or --allow-unauthenticated",
    )
    parser.add_argument("--port", type=int, default=8090, help="Listen TCP port")
    parser.add_argument(
        "--cache-policy",
        choices=["lru", "replace"],
        default="lru",
        help="replace removes only the named predecessor after a stored successor commits; "
        "lru retains predecessors for branching/retries. Both evict LRU entries at capacity",
    )
    parser.add_argument(
        "--cache-entries",
        type=int,
        default=256,
        help="Maximum number of stored response snapshots",
    )
    parser.add_argument(
        "--cache-mib",
        type=int,
        default=256,
        help="Cache budget in MiB of serialized snapshots, not exact Python heap usage",
    )
    parser.add_argument(
        "--max-payload-mib",
        type=int,
        default=64,
        help="Request size limit in MiB, applied separately to wire bytes and decompressed bytes",
    )
    parser.add_argument(
        "--max-upstream-mib",
        type=int,
        default=256,
        help="Separate size limit in MiB for a backend JSON response or entire decoded SSE stream",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600,
        help="Upstream HTTP timeout in seconds per connect/read/write/pool operation, "
        "not a total generation deadline",
    )
    parser.add_argument(
        "--heartbeat-interval",
        type=float,
        default=15,
        help="Seconds between typed response.in_progress SSE keep-alives, even while waiting "
        "for upstream headers or comment-only heartbeats. Also bounds the initial wait to "
        "preserve quick upstream HTTP error statuses before opening SSE",
    )
    # Each of these overrides CHAT_BRIDGE_API_KEY, as CLI options override the environment.
    auth = parser.add_mutually_exclusive_group()
    auth.add_argument(
        "--api-key",
        metavar="KEY",
        # Suppressed so --help never shows a key taken from the environment.
        default=argparse.SUPPRESS,
        help="Bridge API key that clients must send as a bearer token "
        "(default: CHAT_BRIDGE_API_KEY)",
    )
    auth.add_argument(
        "--generate-api-key",
        nargs="?",
        const=KEY_LENGTH,
        type=int,
        metavar="LENGTH",
        help="Generate a random bridge API key of LENGTH lowercase letters and digits for this "
        "run, print it to stdout at startup, and require it on every request. It is printed in "
        f"dash-separated groups of {KEY_GROUP}; the dashes are part of the key. LENGTH defaults "
        f"to {KEY_LENGTH} ({KEY_LENGTH_RANGE[0]}-{KEY_LENGTH_RANGE[1]})",
    )
    auth.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        help="Accept requests from any client without an API key, including remote, proxied, "
        "and browser clients, and allow a non-loopback --host or --cors-origin without a key. "
        "Does not allow remote media URLs (see --allow-remote-media-urls)",
    )
    parser.add_argument(
        "--cors-origin",
        action="append",
        default=[],
        metavar="ORIGIN",
        help="Exact browser origin allowed by CORS (e.g. https://chat.example.com), or '*' for "
        "any origin; repeatable. Empty list disables cross-origin access. Requires an API key "
        "or --allow-unauthenticated",
    )
    parser.add_argument(
        "--allow-remote-media-urls",
        action="store_true",
        help="Allow HTTP(S) media URLs from remote/browser/proxy clients instead of requiring "
        "inline data: uploads. Only enable with upstream URL/redirect restrictions. The bridge "
        "always marks upstream requests as proxied, even with this opt-in",
    )
    parser.add_argument(
        "--media",
        help="Replace the profile's media gates with a comma-separated list of "
        "images,video,files,tool_media. None keeps profile defaults "
        "(generic: none; basalt: all four; ninfer: images/video); --media '' disables all media",
    )
    args = parser.parse_args()
    api_key = getattr(args, "api_key", os.getenv("CHAT_BRIDGE_API_KEY"))
    if args.allow_unauthenticated:
        api_key = None
    elif args.generate_api_key is not None:
        low, high = KEY_LENGTH_RANGE
        if not low <= args.generate_api_key <= high:
            parser.error(f"--generate-api-key LENGTH must be from {low} to {high}.")
        api_key = generate_api_key(args.generate_api_key)
    if (
        args.host not in ("127.0.0.1", "::1", "localhost")
        and not api_key
        and not args.allow_unauthenticated
    ):
        parser.error(
            "Set an API key (--api-key, CHAT_BRIDGE_API_KEY, or --generate-api-key) or pass "
            "--allow-unauthenticated before binding a non-loopback address."
        )
    caps = PROFILES[args.profile]
    if args.media is not None:
        media = set(filter(None, args.media.split(",")))
        names = {"images", "video", "files", "tool_media"}
        if media - names:
            parser.error("Unknown --media capability.")
        caps = replace(caps, **{name: name in media for name in names})
    try:
        settings = Settings(
            upstream_url=args.upstream,
            profile=args.profile,
            capabilities=caps,
            model=args.model,
            api_key=api_key,
            upstream_api_key=os.getenv("CHAT_BRIDGE_UPSTREAM_API_KEY"),
            cache_policy=args.cache_policy,
            cache_entries=args.cache_entries,
            cache_bytes=args.cache_mib * 1024 * 1024,
            max_body_bytes=args.max_payload_mib * 1024 * 1024,
            max_upstream_bytes=args.max_upstream_mib * 1024 * 1024,
            timeout=args.timeout,
            heartbeat_interval=args.heartbeat_interval,
            cors_origins=tuple(args.cors_origin),
            allow_remote_media_urls=args.allow_remote_media_urls,
            allow_unauthenticated=args.allow_unauthenticated,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.generate_api_key is not None:
        # Printed only once settings are valid, and to stdout so log levels cannot hide it.
        print(f"Bridge API key for this run: {api_key}", flush=True)
    # Classify the actual socket peer ourselves; forwarded values can never grant local trust.
    uvicorn.run(create_app(settings), host=args.host, port=args.port, proxy_headers=False)


if __name__ == "__main__":
    main()
