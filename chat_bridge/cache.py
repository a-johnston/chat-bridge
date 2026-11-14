"""Single-event-loop cache. No await occurs during lookup or commit.

Snapshots are private to the bridge; callers copy messages before modifying them.
An in-flight request owns a strong reference even if its parent is evicted.
"""

import json
from collections import OrderedDict
from dataclasses import dataclass

from .errors import APIError


@dataclass(frozen=True)
class Snapshot:
    messages: list[dict]
    response: dict
    session_id: str
    model: str


class ResponseCache:
    def __init__(self, max_entries=256, max_bytes=256 * 1024 * 1024, policy="lru"):
        self.max_entries, self.max_bytes, self.policy = max_entries, max_bytes, policy
        self.entries: OrderedDict[str, tuple[Snapshot, int]] = OrderedDict()
        self.bytes = 0

    def get(self, rid):
        entry = self.entries.get(rid)
        if entry is None:
            raise APIError(
                "Response not found (evicted, deleted, store:false, or server restarted). "
                "Resend the full input without previous_response_id.",
                "previous_response_id",
                "previous_response_not_found",
                404,
            )
        self.entries.move_to_end(rid)
        return entry[0]

    def delete(self, rid):
        entry = self.entries.pop(rid, None)
        if entry:
            self.bytes -= entry[1]
        return entry is not None

    def check_history(self, messages):
        # Known input alone cannot fit. Fail before inference; output size is still unknown.
        size = len(json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode())
        self.check_size(size)

    def check_size(self, size):
        if size > self.max_bytes:
            raise APIError(
                "Conversation exceeds the cache byte budget; use store:false or resend "
                "a shorter history.",
                "store",
                "cache_entry_too_large",
                413,
            )

    def put(self, snapshot, previous_id=None):
        # Serialized bytes are a budgeting proxy, not a precise measure of Python heap use.
        size = len(
            json.dumps(
                [snapshot.messages, snapshot.response], ensure_ascii=False, separators=(",", ":")
            ).encode()
        )
        self.check_size(size)
        rid = snapshot.response["id"]
        # Never evict a parent until a successful child is ready and known to fit.
        if self.policy == "replace" and previous_id:
            self.delete(previous_id)
        self.delete(rid)
        self.entries[rid] = (snapshot, size)
        self.bytes += size
        while len(self.entries) > self.max_entries or self.bytes > self.max_bytes:
            self.delete(next(iter(self.entries)))
