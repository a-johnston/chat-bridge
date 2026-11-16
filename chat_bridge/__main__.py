import argparse
import os
from dataclasses import replace

import uvicorn

from .app import create_app
from .config import PROFILES, Settings, default_upstream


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
            "  CHAT_BRIDGE_API_KEY           Bridge bearer token. When unset, only direct local\n"
            "                                non-browser requests are allowed (no proxy headers).\n"
            "                                Required for CORS and non-loopback listen addresses.\n"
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
        help="Listen address; non-loopback addresses require CHAT_BRIDGE_API_KEY",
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
    parser.add_argument(
        "--cors-origin",
        action="append",
        default=[],
        metavar="ORIGIN",
        help="Exact browser origin allowed by CORS (e.g. https://chat.example.com); repeatable. "
        "Empty list disables cross-origin access. Requires CHAT_BRIDGE_API_KEY; no wildcard",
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
    api_key = os.getenv("CHAT_BRIDGE_API_KEY")
    if args.host not in ("127.0.0.1", "::1", "localhost") and not api_key:
        parser.error("Set CHAT_BRIDGE_API_KEY before binding a non-loopback address.")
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
        )
    except ValueError as error:
        parser.error(str(error))
    # Classify the actual socket peer ourselves; forwarded values can never grant local trust.
    uvicorn.run(create_app(settings), host=args.host, port=args.port, proxy_headers=False)


if __name__ == "__main__":
    main()
