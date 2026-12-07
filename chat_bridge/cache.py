"""Response tree cache. Runs on one event loop; no operation awaits partway through.

Each stored response is a node holding only the messages it added to its parent's history, so
continuations, regenerations, and forks share their common prefix and the byte budget counts it
once. Message dicts are shared between nodes and in-flight requests and are never mutated.

Eviction is LRU over leaves (responses with no stored continuation). An ancestor is kept, and
stays retrievable, while any descendant needs it. An in-flight request holds its parent node even
if the parent is evicted or deleted meanwhile; committing the child re-attaches it.
"""

from collections import OrderedDict
from dataclasses import dataclass

from .errors import APIError


@dataclass(eq=False)
class Node:
    response: dict
    messages: list[dict]  # The messages this response adds to its parent's history.
    session_id: str
    model: str
    parent: "Node | None"
    history_bytes: int  # Encoded size of the whole history through this node.
    chain_bytes: int  # Budgeted bytes of this node and all its ancestors.
    children: int = 0  # Attached children.
    deleted: bool = False  # No longer retrievable; kept only for its descendants.
    used: int = 0  # Position in the cache's use order.
    owner: bytes | None = None  # Authenticated peer in managed-key mode.

    @classmethod
    def create(
        cls,
        parent,
        response,
        messages,
        session_id,
        model,
        *,
        history_bytes,
        response_bytes,
        owner=None,
    ):
        """A node is charged its share of the encoded history plus its encoded response."""
        base_history, base_chain = (parent.history_bytes, parent.chain_bytes) if parent else (0, 0)
        chain_bytes = base_chain + history_bytes - base_history + response_bytes
        return cls(
            response, messages, session_id, model, parent, history_bytes, chain_bytes, owner=owner
        )

    @property
    def id(self):
        return self.response["id"]

    @property
    def size(self):
        return self.chain_bytes - (self.parent.chain_bytes if self.parent else 0)

    def history(self):
        """A new list of the full history; the message dicts themselves are shared."""
        parts = []
        node = self
        while node is not None:
            parts.append(node.messages)
            node = node.parent
        return [message for part in reversed(parts) for message in part]


class ResponseCache:
    def __init__(self, max_branches=256, max_bytes=256 * 1024 * 1024):
        self.max_branches, self.max_bytes = max_branches, max_bytes
        # Every retained node, least recently used first. Using a node also uses its ancestors,
        # so a node's position reflects the latest use of anything in its subtree, and the first
        # childless node is the least recently used branch tip. Attached nodes always have
        # attached ancestors.
        self.nodes: OrderedDict[str, Node] = OrderedDict()
        self.bytes = 0
        self.branches = 0  # Attached nodes without children.
        self.clock = 0

    def get(self, rid, owner=None):
        node = self.nodes.get(rid)
        if node is None or node.deleted or node.owner != owner:
            raise APIError(
                "Response not found (evicted, deleted, store:false, or server restarted). "
                "Resend the full input without previous_response_id.",
                "previous_response_id",
                "previous_response_not_found",
                404,
            )
        self._touch(node)
        return node

    def delete(self, rid, owner=None):
        node = self.nodes.get(rid)
        if node is None or node.deleted or node.owner != owner:
            return False
        node.deleted = True
        if not node.children:
            self._detach(node)
        return True

    def check_size(self, size):
        if size > self.max_bytes:
            raise APIError(
                "Conversation exceeds the cache byte budget; use store:false or resend "
                "a shorter history.",
                "store",
                "cache_entry_too_large",
                413,
            )

    def check_fits(self, parent, history_bytes):
        """Before inference: fail if a child with this history could never fit with its chain."""
        responses = parent.chain_bytes - parent.history_bytes if parent else 0
        self.check_size(history_bytes + responses)

    def put(self, node):
        # Check before any change: a child that cannot fit must never evict anything.
        self.check_size(node.chain_bytes)
        missing = []
        ancestor = node.parent
        while ancestor is not None and ancestor.id not in self.nodes:
            missing.append(ancestor)
            ancestor = ancestor.parent
        for ancestor in reversed(missing):
            self._attach(ancestor)
        self._attach(node)
        self._touch(node)
        # The new chain is used last, so other branches go first; alone, it fits both limits.
        victim = None
        while self.branches > self.max_branches or self.bytes > self.max_bytes:
            if victim is None:
                victim = next(n for n in self.nodes.values() if not n.children)
            used = victim.used
            tip = self._detach(victim)
            # Everything used before the victim has children, so an ancestor it left as a tip,
            # unless used directly since, is the next one. Avoids rescanning a long chain.
            victim = tip if tip is not None and tip.used < used else None

    def _touch(self, node):
        chain = []
        while node is not None:
            chain.append(node)
            node = node.parent
        for node in reversed(chain):
            self.clock += 1
            node.used = self.clock
            self.nodes.move_to_end(node.id)

    def _attach(self, node):
        self.nodes[node.id] = node
        self.bytes += node.size
        self.branches += 1
        if node.parent is not None:
            node.parent.children += 1
            if node.parent.children == 1:
                self.branches -= 1

    def _detach(self, node):
        """Remove a childless node, then any deleted ancestors it alone was keeping.

        Returns the retained ancestor this leaves as a new branch tip, if any.
        """
        while True:
            del self.nodes[node.id]
            self.bytes -= node.size
            self.branches -= 1
            node = node.parent
            if node is None:
                return None
            node.children -= 1
            if node.children:
                return None
            self.branches += 1  # The parent is now a branch tip.
            if not node.deleted:
                return node
