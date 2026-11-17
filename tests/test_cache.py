from collections import OrderedDict

import pytest
from conftest import completion

from chat_bridge.cache import Node, ResponseCache
from chat_bridge.errors import APIError


def add(cache, rid, parent=None, size=10):
    """Store a response whose own messages and response encode to `size` bytes."""
    history = (parent.history_bytes if parent else 0) + size
    node = Node.create(
        parent,
        {"id": rid},
        [{"role": "user", "content": rid}],
        "session",
        "model",
        history_bytes=history,
        response_bytes=0,
    )
    cache.put(node)
    return node


def ids(cache):
    return set(cache.nodes)


def test_branches_share_their_prefix():
    cache = ResponseCache()
    a = add(cache, "a", size=100)
    b = add(cache, "b", a)
    c = add(cache, "c", a)
    assert cache.bytes == 120 and cache.branches == 2
    assert [m["content"] for m in c.history()] == ["a", "c"]
    assert cache.get("a") is a and cache.get("b") is b


def test_branch_limit_counts_tips_not_chain_length():
    cache = ResponseCache(max_branches=1)
    node = None
    for i in range(10):
        node = add(cache, str(i), node)
    assert len(cache.nodes) == 10 and cache.branches == 1
    assert [m["content"] for m in node.history()] == [str(i) for i in range(10)]


def test_evicting_a_branch_removes_it_back_to_where_it_joins_another():
    cache = ResponseCache(max_branches=2)
    root = add(cache, "root")
    x = add(cache, "x2", add(cache, "x1", root))
    y = add(cache, "y1", root)
    cache.get(x.id)  # x was used more recently than y.
    add(cache, "z")
    assert ids(cache) == {"root", "x1", "x2", "z"}
    add(cache, "w")
    # The x branch, now least recently used, goes back to root, and root with it since no
    # remaining branch needs it.
    assert ids(cache) == {"z", "w"} and y.id not in cache.nodes
    assert cache.bytes == 20 and cache.branches == 2


def test_byte_pressure_trims_the_stalest_tip_first():
    cache = ResponseCache(max_bytes=50)
    x = add(cache, "x3", add(cache, "x2", add(cache, "x1")))
    y = add(cache, "y2", add(cache, "y1"))
    assert cache.bytes == 50
    for i in range(3, 6):
        y = add(cache, f"y{i}", y)
    # One node per turn: x is trimmed from its tip, and y is never touched.
    assert ids(cache) == {f"y{i}" for i in range(1, 6)} and cache.bytes == 50
    assert x.id not in cache.nodes


def test_parent_recency_follows_its_most_recent_descendant():
    cache = ResponseCache(max_bytes=30)
    a = add(cache, "a1")
    add(cache, "old")
    add(cache, "a2", a)  # Also uses a1, so a1 is now newer than "old".
    cache.delete("a2")  # a1 is a tip again, keeping the recency it had through a2.
    add(cache, "new")
    add(cache, "new2")
    assert ids(cache) == {"a1", "new", "new2"}


def test_a_parent_used_directly_since_its_child_is_not_evicted_with_it():
    cache = ResponseCache(max_branches=2)
    parent = add(cache, "p")
    add(cache, "c", parent)
    add(cache, "s")
    cache.get("p")  # Newer than "s", although its child "c" is older.
    add(cache, "n")
    assert ids(cache) == {"p", "n"}


class CountingNodes(OrderedDict):
    scanned = 0

    def values(self):
        for node in super().values():
            self.scanned += 1
            yield node


def test_evicting_a_long_stale_chain_does_not_rescan_it():
    cache = ResponseCache(max_branches=1)
    cache.nodes = CountingNodes()
    node = None
    for i in range(3000):
        node = add(cache, str(i), node)
    cache.nodes.scanned = 0
    add(cache, "new")
    assert ids(cache) == {"new"} and cache.bytes == 10
    # One scan to find the stale tip; its ancestors then follow without rescanning.
    assert 3000 <= cache.nodes.scanned <= 3001


def test_deleted_parent_is_kept_for_its_children_then_freed():
    cache = ResponseCache()
    a = add(cache, "a", size=100)
    add(cache, "b", a)
    assert cache.delete("a") and not cache.delete("a")
    with pytest.raises(APIError) as error:
        cache.get("a")
    assert error.value.status == 404
    assert cache.get("b").history()[0]["content"] == "a" and cache.bytes == 110
    assert cache.delete("b")
    assert not cache.nodes and cache.bytes == 0 and cache.branches == 0


def test_child_commit_reattaches_a_parent_removed_while_it_ran():
    cache = ResponseCache(max_branches=1)
    held = add(cache, "a")
    cache.get("a")
    add(cache, "other")  # Evicts a while a child of it is in flight.
    assert ids(cache) == {"other"}
    add(cache, "child", held)
    assert ids(cache) == {"a", "child"} and cache.get("a") is held
    assert cache.bytes == 20 and cache.branches == 1

    cache = ResponseCache()
    held = add(cache, "a")
    cache.delete("a")
    add(cache, "child", held)
    assert ids(cache) == {"a", "child"} and held.deleted  # Deletion still stands.
    with pytest.raises(APIError):
        cache.get("a")
    cache.delete("child")
    assert not cache.nodes and cache.bytes == 0


def test_oversized_chain_is_rejected_without_changes():
    cache = ResponseCache(max_bytes=25)
    a = add(cache, "a")
    other = add(cache, "other")
    with pytest.raises(APIError) as error:
        add(cache, "b", a, size=20)
    assert error.value.code == "cache_entry_too_large"
    assert ids(cache) == {"a", "other"} and cache.bytes == 20 and a.children == 0
    with pytest.raises(APIError):
        cache.check_fits(a, a.history_bytes + 20)
    cache.check_fits(other, other.history_bytes + 15)


async def test_long_conversation_with_large_prefix_fits_budget(bridge_factory):
    # Every turn repeats the 20 kB first message; full-copy snapshots would need ~120 kB.
    h = await bridge_factory(cache_bytes=30000)
    rid, ids_ = None, []
    for text in ["x" * 20000] + ["next"] * 5:
        body = {"input": text} | ({"previous_response_id": rid} if rid else {})
        r = await h.client.post("/v1/responses", json=body)
        assert r.status_code == 200, r.text
        rid = r.json()["id"]
        ids_.append(rid)
    for rid in ids_:
        assert (await h.client.get("/v1/responses/" + rid)).status_code == 200
    assert len(h.requests[-1][1]["messages"]) == 11


async def test_regenerate_and_edit_fork_from_a_retrievable_interior_response(bridge_factory):
    texts = iter(["one", "two", "three", "four"])
    h = await bridge_factory(lambda r, b: completion({"role": "assistant", "content": next(texts)}))
    root = (await h.client.post("/v1/responses", json={"input": "root"})).json()["id"]
    a = (
        await h.client.post("/v1/responses", json={"previous_response_id": root, "input": "q"})
    ).json()["id"]
    await h.client.post("/v1/responses", json={"previous_response_id": a, "input": "q2"})
    # Regenerate a's answer: a sibling of a, while a and its continuation stay available.
    r = await h.client.post("/v1/responses", json={"previous_response_id": root, "input": "q"})
    assert r.status_code == 200
    assert h.requests[-1][1]["messages"] == [
        {"role": "user", "content": "root"},
        {"role": "assistant", "content": "one"},
        {"role": "user", "content": "q"},
    ]
    for rid in (root, a):
        assert (await h.client.get("/v1/responses/" + rid)).status_code == 200
    assert h.app.state.cache.branches == 2
