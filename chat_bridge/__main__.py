import argparse
import os
import secrets
import string
import sys

import uvicorn

from .app import create_app
from .config import MEDIA_KINDS, PROFILES, Settings, default_upstream
from .keystore import default_keystore, keys_cli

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
    if sys.argv[1:2] == ["keys"]:
        return keys_cli(sys.argv[2:])
    env_keystore = os.getenv("CHAT_BRIDGE_KEYSTORE") or None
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
            "  CHAT_BRIDGE_KEYSTORE          Default for --keystore-path: managed keys at this\n"
            "                                path, ahead of CHAT_BRIDGE_API_KEY. CLI auth options\n"
            "                                override both.\n"
            "  CHAT_BRIDGE_UPSTREAM_API_KEY  Upstream bearer token; unset sends no Authorization.\n"
            "\n"
            "Manage keys offline with chat-bridge keys {add,list,revoke}.\n"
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
        help="Backend translation preset: generic, basalt (media in tool messages, answer_now, "
        "native /props), or ninfer (same as generic). Does not select a model or enable "
        "backend capabilities",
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
        "--cache-branches",
        type=int,
        default=256,
        help="Maximum number of stored conversation branches (responses with no stored "
        "continuation). Each keeps the responses it continues; the least recently used "
        "branch is evicted back to where it joins another",
    )
    parser.add_argument(
        "--cache-mib",
        type=int,
        default=256,
        help="Cache budget in MiB of serialized messages and responses, counting shared "
        "conversation prefixes once; not exact Python heap usage",
    )
    parser.add_argument(
        "--max-payload-mib",
        type=int,
        default=256,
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
    # Each of these overrides both authentication environment variables.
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
        "--keystore",
        action="store_true",
        help="Require managed keys from a local SQLite keystore; --keystore-path picks the store",
    )
    auth.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        help="Accept requests from any client without an API key, including remote, proxied, "
        "and browser clients, and allow a non-loopback --host or --cors-origin without a key. "
        "Does not allow remote media URLs (see --allow-remote-media-urls)",
    )
    # Outside the group: a path names the store that --keystore reads, not another mode.
    parser.add_argument(
        "--keystore-path",
        metavar="PATH",
        help="Keystore that --keystore reads, implying it. Defaults to CHAT_BRIDGE_KEYSTORE or "
        "the user state directory",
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
        help="Accept only these media kinds, as a comma-separated subset of "
        f"{','.join(MEDIA_KINDS)}. None forwards all media and lets the upstream reject what "
        "the model can't take; --media '' disables all media",
    )
    args = parser.parse_args()
    api_key = getattr(args, "api_key", None)
    keystore = None
    if args.keystore_path is not None and not args.keystore_path:
        parser.error("--keystore-path needs a path")
    if args.keystore or args.keystore_path is not None:
        if (
            hasattr(args, "api_key")
            or args.generate_api_key is not None
            or args.allow_unauthenticated
        ):
            parser.error("--keystore-path cannot be combined with another authentication mode")
        # Managed keys replace an API key; the path falls back to the environment, then the store.
        keystore = args.keystore_path or env_keystore or str(default_keystore())
    elif args.generate_api_key is not None:
        low, high = KEY_LENGTH_RANGE
        if not low <= args.generate_api_key <= high:
            parser.error(f"--generate-api-key LENGTH must be from {low} to {high}.")
        api_key = generate_api_key(args.generate_api_key)
    elif api_key is None and not args.allow_unauthenticated:
        # Without a CLI auth option the environment chooses, and a keystore outranks an API key.
        keystore = env_keystore
        if keystore is None:
            api_key = os.getenv("CHAT_BRIDGE_API_KEY")
    if (
        args.host not in ("127.0.0.1", "::1", "localhost")
        and not api_key
        and keystore is None
        and not args.allow_unauthenticated
    ):
        parser.error(
            "Configure bridge authentication (--api-key, --generate-api-key, or --keystore) "
            "or pass --allow-unauthenticated before binding a non-loopback address."
        )
    media = None
    if args.media is not None:
        media = tuple(filter(None, (kind.strip() for kind in args.media.split(","))))
        if set(media) - set(MEDIA_KINDS):
            parser.error(f"--media takes a comma-separated subset of {','.join(MEDIA_KINDS)}.")
    try:
        settings = Settings(
            upstream_url=args.upstream,
            profile=args.profile,
            media=media,
            model=args.model,
            api_key=api_key,
            keystore=keystore,
            upstream_api_key=os.getenv("CHAT_BRIDGE_UPSTREAM_API_KEY"),
            cache_branches=args.cache_branches,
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
