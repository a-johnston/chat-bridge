"""Compact UTF-8 JSON shared by the upstream wire payload and cache byte accounting."""

import json


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def chat_payload(options, history, instructions=None):
    """Encode the large history exactly once; return wire bytes and its exact encoded size.

    Instructions are invocation-only, so their bytes must not count toward stored history.
    All JSON values are encoded normally; only validated JSON envelopes are composed here.
    The memoryview avoids copying the history merely to remove its opening bracket.
    """
    history_data = json_bytes(history)
    options_data = json_bytes(options)
    parts = [options_data[:-1], b',"messages":' if options else b'"messages":']
    if instructions is None:
        parts.append(history_data)
    else:
        parts.extend(
            (
                b"[",
                json_bytes({"role": "system", "content": instructions}),
                b"," if history else b"",
                memoryview(history_data)[1:],
            )
        )
    parts.append(b"}")
    return b"".join(parts), len(history_data)


def snapshot_size(history_size, history_count, message_size, response_size):
    """Exact size of [history + [message], response], without encoding history again."""
    # Append a comma only if the history array already has an element. Outer array: [ , ].
    return history_size + message_size + bool(history_count) + response_size + 3
