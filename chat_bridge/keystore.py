"""Local key administration. The bridge only opens the database for reading."""

import argparse
import hashlib
import json
import os
import re
import secrets
import sqlite3
import stat
import sys
import time
from contextlib import closing
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS keys (
    id TEXT PRIMARY KEY,
    digest BLOB NOT NULL UNIQUE CHECK (length(digest) = 32),
    label TEXT NOT NULL,
    expires_at REAL NOT NULL,
    revoked_at REAL
)
"""
TTL_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def default_keystore():
    state = Path(os.getenv("XDG_STATE_HOME", ""))
    if not state.is_absolute():
        state = Path.home() / ".local" / "state"
    return state / "chat-bridge" / "keys.db"


def new_token():
    """One client token. Printed once by `keys add`; the store keeps only its digest."""
    return "sk-" + secrets.token_urlsafe(24)


def token_digest(token: str):
    return hashlib.sha256(token.encode()).digest()


class KeyStore:
    def __init__(self, path):
        self.path = Path(path).expanduser().absolute()

    def _connect(self, *, write=False):
        mode = self.path.lstat().st_mode
        if not stat.S_ISREG(mode) or (os.name == "posix" and mode & 0o077):
            raise PermissionError("keystore must be a private regular file (mode 0600)")
        if write:
            return sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=5)
        return sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=0.25)

    def add(self, ttl, label):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
        token = new_token()
        digest = token_digest(token)
        with closing(self._connect(write=True)) as db, db:
            db.execute(SCHEMA)
            expires_at = time.time() + ttl
            while True:
                key_id = "k" + secrets.token_hex(4)
                result = db.execute(
                    "INSERT INTO keys VALUES (?, ?, ?, ?, NULL) ON CONFLICT(id) DO NOTHING",
                    (key_id, digest, label, expires_at),
                )
                if result.rowcount:
                    break
        return key_id, token, expires_at

    def revoke(self, *key_ids):
        """Atomically revoke the listed IDs and return the ones that changed."""
        changed = []
        with closing(self._connect(write=True)) as db, db:
            now = time.time()
            for key_id in key_ids:
                result = db.execute(
                    "UPDATE keys SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
                    (now, key_id),
                )
                if result.rowcount:
                    changed.append(key_id)
        return changed

    def list(self):
        try:
            db = self._connect()
        except FileNotFoundError:
            return []
        with closing(db):
            return db.execute(
                "SELECT id, label, expires_at, revoked_at FROM keys ORDER BY rowid"
            ).fetchall()

    def snapshot(self):
        """Return a single consistent snapshot of active token hashes and expirations."""
        with closing(self._connect()) as db:
            return dict(
                db.execute(
                    "SELECT digest, expires_at FROM keys "
                    "WHERE revoked_at IS NULL AND expires_at > ?",
                    (time.time(),),
                )
            )


def parse_ttl(value):
    match = re.fullmatch(r"([0-9]{1,8})([smhd])", value)
    if match:
        ttl = int(match[1]) * TTL_UNITS[match[2]]
        if 0 < ttl <= 365 * TTL_UNITS["d"]:
            return ttl
    raise argparse.ArgumentTypeError("use a positive duration up to 365d, e.g. 30m or 24h")


def utc_timestamp(timestamp):
    return datetime.fromtimestamp(timestamp, UTC).isoformat(timespec="seconds")


def format_key(row, now):
    key_id, label, expires_at, revoked_at = row
    if revoked_at is not None:
        status = "revoked"
    else:
        status = "expired" if expires_at <= now else "active"
    return f"{key_id}\t{status}\t{utc_timestamp(expires_at)}\t{json.dumps(label)}"


def revoke_matching(store, pattern, *, yes, parser):
    matches = [row for row in store.list() if any(fnmatchcase(value, pattern) for value in row[:2])]
    if not matches:
        parser.error(f"no keys match {pattern!r}")
    pending = [row for row in matches if row[3] is None]
    if not pending:
        print("No keys revoked: all matching keys were already revoked.")
        return

    now = time.time()
    print(f"Keys to revoke ({len(pending)}):", file=sys.stderr)
    for row in pending:
        print(format_key(row, now), file=sys.stderr)
    if not yes:
        print("Revoke the listed keys? [y/N] ", end="", file=sys.stderr, flush=True)
        try:
            confirmed = input().strip().lower() in {"y", "yes"}
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            confirmed = False
        if not confirmed:
            print("Cancelled; no keys revoked.", file=sys.stderr)
            return

    # Use the exact previewed IDs, not the pattern: new matches added during the prompt stay valid.
    revoked = store.revoke(*(row[0] for row in pending))
    for key_id in revoked:
        print(f"Revoked {key_id}")
    if len(revoked) != len(pending):
        print("Some listed keys were already revoked or no longer exist.", file=sys.stderr)


def keys_cli(argv):
    parser = argparse.ArgumentParser(prog="chat-bridge keys", description=__doc__)
    parser.add_argument(
        "--keystore",
        metavar="PATH",
        default=os.getenv("CHAT_BRIDGE_KEYSTORE") or default_keystore(),
        help="Local database path (default: CHAT_BRIDGE_KEYSTORE or the user state directory)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="Create a key and print its bearer token once")
    add.add_argument("--ttl", required=True, type=parse_ttl, help="Lifetime, e.g. 30m or 24h")
    add.add_argument("--label", default="", help="Optional operator-facing label")
    revoke = commands.add_parser("revoke", help="Revoke keys matching an ID or label glob")
    revoke.add_argument(
        "pattern", help="Case-sensitive glob over IDs and labels (*, ?, [..]); quote shell globs"
    )
    revoke.add_argument(
        "-y", "--yes", action="store_true", help="Skip confirmation, not the preview"
    )
    commands.add_parser("list", help="List key IDs, labels, expiry, and status, not tokens")
    args = parser.parse_args(argv)
    store = KeyStore(args.keystore)
    try:
        if args.command == "add":
            key_id, token, expires_at = store.add(args.ttl, args.label)
            print(token)
            print(f"Added {key_id} (expires {utc_timestamp(expires_at)})", file=sys.stderr)
        elif args.command == "revoke":
            revoke_matching(store, args.pattern, yes=args.yes, parser=revoke)
        else:
            now = time.time()
            for row in store.list():
                print(format_key(row, now))
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.error(f"could not use keystore {str(store.path)!r}: {error}")
