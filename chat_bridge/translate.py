import copy
import json
from urllib.parse import urlsplit

from .errors import APIError, unsupported

MEDIA_KIND = {"input_image": "images", "input_video": "video", "input_file": "files"}
MOVED_MEDIA_NOTE = "[Media from this tool result is attached in the next user message.]"


def object_value(value, param):
    if not isinstance(value, dict):
        raise APIError("Expected an object.", param)
    return value


def string(value, param, nonempty=False):
    if not isinstance(value, str) or (nonempty and not value):
        raise APIError("Expected a nonempty string." if nonempty else "Expected a string.", param)
    return value


def array(value, param):
    if not isinstance(value, list):
        raise APIError("Expected an array.", param)
    return value


def fields(value, allowed, param):
    for key in value.keys() - allowed:
        unsupported(f"Unsupported field: {key}.", f"{param}.{key}" if param else key)


def source(value, param):
    value = string(value, param, True)
    # Do not scan or retain large inline media in urllib's global URL parse cache.
    if value[:5].lower() == "data:":
        return value
    try:
        parsed = urlsplit(value)
    except ValueError:
        raise APIError("Invalid media URL.", param) from None
    if parsed.scheme == "data" or (parsed.scheme in ("http", "https") and parsed.netloc):
        return value
    unsupported("Media must use a data: or HTTP(S) URL; local paths/file: URLs are refused.", param)


def content(value, media, param):
    """Translate content parts. `media` limits the accepted media kinds; None accepts all."""
    if isinstance(value, str):
        return value
    parts = []
    for i, raw in enumerate(array(value, param)):
        p = f"{param}[{i}]"
        part = object_value(raw, p)
        kind = part.get("type")
        if kind in ("input_text", "output_text", "text"):
            fields(part, {"type", "text", "annotations", "logprobs"}, p)
            parts.append({"type": "text", "text": string(part.get("text"), p + ".text")})
            continue
        if kind == "refusal":
            fields(part, {"type", "refusal"}, p)
            parts.append({"type": "text", "text": string(part.get("refusal"), p + ".refusal")})
            continue
        if kind in MEDIA_KIND and media is not None and MEDIA_KIND[kind] not in media:
            unsupported(f"This bridge does not accept {MEDIA_KIND[kind]} (--media).", p)
        if kind == "input_image":
            fields(part, {"type", "image_url", "detail", "file_id"}, p)
            if part.get("file_id") is not None:
                unsupported("No Files API; send image_url instead of file_id.", p + ".file_id")
            image = {"url": source(part.get("image_url"), p + ".image_url")}
            if "detail" in part:
                if part["detail"] not in ("auto", "low", "high", "original"):
                    raise APIError("Invalid image detail.", p + ".detail")
                image["detail"] = part["detail"]
            parts.append({"type": "image_url", "image_url": image})
        elif kind == "input_video":
            fields(part, {"type", "video_url", "fps", "max_frames"}, p)
            video = {"url": source(part.get("video_url"), p + ".video_url")}
            video.update({k: part[k] for k in ("fps", "max_frames") if k in part})
            parts.append({"type": "video_url", "video_url": video})
        elif kind == "input_file":
            fields(part, {"type", "filename", "file_data", "file_url", "file_id", "pages"}, p)
            if part.get("file_id") is not None:
                unsupported("No Files API; send file_data or file_url.", p + ".file_id")
            if ("file_data" in part) == ("file_url" in part):
                raise APIError("Supply exactly one of file_data or file_url.", p)
            spec = {k: v for k, v in part.items() if k != "type"}
            key = "file_data" if "file_data" in spec else "file_url"
            if key == "file_data":
                data = string(spec[key], p + ".file_data", True)
                if not data.startswith("data:"):
                    # Bare base64 is also valid; the filename lets the backend infer the format.
                    spec[key] = "data:application/octet-stream;base64," + data
            else:
                source(spec[key], p + ".file_url")
            parts.append({"type": "file", "file": spec})
        else:
            unsupported(f"Unsupported content type: {kind!r}.", p + ".type")
    if all(part["type"] == "text" for part in parts):
        return "".join(part["text"] for part in parts)
    return parts


def input_messages(items, *, tool_media=False, media=None):
    """Translate Responses input items into Chat Completions messages.

    Without tool_media, media in tool results moves into one user message after the batch of
    results, since standard Chat Completions tool messages hold text only.
    """
    if isinstance(items, str):
        return [{"role": "user", "content": items}]
    messages, thinking, moved = [], [], []
    current = None

    def flush_moved():
        if moved:
            messages.append({"role": "user", "content": moved.copy()})
            moved.clear()

    def turn():
        nonlocal current
        current = {"role": "assistant", "content": None}
        if thinking:
            current["reasoning_content"] = "".join(thinking)
            thinking.clear()
        messages.append(current)
        return current

    for i, raw in enumerate(array(items, "input")):
        p = f"input[{i}]"
        item = object_value(raw, p)
        kind = item.get("type", "message" if "role" in item else None)
        common = {"type", "id", "status"}
        if kind != "function_call_output":
            flush_moved()
        if kind == "message":
            fields(item, common | {"role", "content", "reasoning_content"}, p)
            role = item.get("role")
            if role not in ("user", "assistant", "system", "developer"):
                raise APIError("Invalid message role.", p + ".role")
            if thinking and role != "assistant":
                raise APIError("Reasoning must precede its assistant message or function call.", p)
            value = content(item.get("content"), media, p + ".content")
            if role == "assistant":
                current = turn()
                current["content"] = value
                if "reasoning_content" in item:
                    current["reasoning_content"] = string(item["reasoning_content"], p)
            else:
                current = None
                messages.append({"role": role, "content": value})
        elif kind == "reasoning":
            fields(item, common | {"summary", "content", "encrypted_content", "logprobs"}, p)
            if item.get("encrypted_content"):
                unsupported("Opaque/encrypted reasoning cannot be replayed to Chat Completions.", p)
            if item.get("summary"):
                unsupported(
                    "Reasoning summaries are not raw reasoning; send reasoning_text content.", p
                )
            for j, block in enumerate(array(item.get("content", []), p + ".content")):
                block = object_value(block, f"{p}.content[{j}]")
                if block.get("type") != "reasoning_text":
                    unsupported("Expected reasoning_text.", p + ".content")
                thinking.append(string(block.get("text"), p + ".content.text"))
            current = None
        elif kind == "function_call":
            fields(item, common | {"name", "arguments", "call_id", "logprobs"}, p)
            target = current if current is not None else turn()
            target.setdefault("tool_calls", []).append(
                {
                    "id": string(item.get("call_id"), p + ".call_id", True),
                    "type": "function",
                    "function": {
                        "name": string(item.get("name"), p + ".name", True),
                        "arguments": string(item.get("arguments"), p + ".arguments"),
                    },
                }
            )
        elif kind == "function_call_output":
            fields(item, common | {"call_id", "output"}, p)
            if thinking:
                raise APIError("Reasoning must precede an assistant turn, not a tool result.", p)
            call_id = string(item.get("call_id"), p + ".call_id", True)
            output = content(item.get("output"), media, p + ".output")
            if isinstance(output, list) and not tool_media:
                text = "".join(part["text"] for part in output if part["type"] == "text")
                moved.append({"type": "text", "text": f"Media from tool call {call_id}:"})
                moved.extend(part for part in output if part["type"] != "text")
                output = text + "\n\n" + MOVED_MEDIA_NOTE if text else MOVED_MEDIA_NOTE
            messages.append({"role": "tool", "tool_call_id": call_id, "content": output})
            current = None
        else:
            unsupported(f"Unsupported input item type: {kind!r}.", p + ".type")
    flush_moved()
    if thinking:
        turn()
    return messages


def validate_tool_history(messages):
    """Validate IDs and reorder each batch of results into the original call order."""
    seen, pending = set(), []
    i = 0
    while i < len(messages):
        message = messages[i]
        if message["role"] == "tool":
            results = {}
            j = i
            while j < len(messages) and messages[j]["role"] == "tool":
                result = messages[j]
                cid = result["tool_call_id"]
                if cid not in pending or cid in results:
                    raise APIError(f"Unknown or duplicate tool result call_id: {cid}.", "input")
                results[cid] = result
                j += 1
            if set(results) != set(pending):
                raise APIError(
                    "Supply one result for every pending tool call in the same request.", "input"
                )
            messages[i:j] = [results[cid] for cid in pending]
            pending = []
            i = j
            continue
        if pending:
            raise APIError("Tool calls need results before the next message.", "input")
        for call in message.get("tool_calls", []):
            cid = call["id"]
            if cid in seen:
                raise APIError(f"Duplicate tool call_id: {cid}.", "input")
            seen.add(cid)
            pending.append(cid)
        i += 1
    if pending:
        raise APIError(
            "Supply results for all pending tool calls before generating again.", "input"
        )


REQUEST_FIELDS = {
    "model",
    "input",
    "previous_response_id",
    "instructions",
    "stream",
    "store",
    "metadata",
    "temperature",
    "top_p",
    "max_output_tokens",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning",
    "text",
    "include",
    "top_logprobs",
    "logprobs",
    "backend_options",
    "session_id",
    "background",
    "truncation",
    "service_tier",
    "user",
    "safety_identifier",
    "prompt_cache_key",
}

# Upstream fields the bridge always sets itself.
MANAGED_FIELDS = frozenset(
    {
        "model",
        "messages",
        "stream",
        "stream_options",
        "n",
        "tools",
        "tool_choice",
        "max_tokens",
        "max_completion_tokens",
    }
)
# Upstream fields translated from Responses options that the client names.
TRANSLATED_FIELDS = frozenset(
    {
        "temperature",
        "top_p",
        "parallel_tool_calls",
        "reasoning_effort",
        "response_format",
        "logprobs",
        "top_logprobs",
    }
)


def requested_effort(req):
    """The Responses request's reasoning.effort, or None if it names none."""
    if "reasoning" not in req:
        return None
    reasoning = object_value(req["reasoning"], "reasoning")
    fields(reasoning, {"effort"}, "reasoning")
    if "effort" not in reasoning:
        return None
    return string(reasoning["effort"], "reasoning.effort", True)


def effort_fields(reasoning, model, effort, param):
    """A router's native fields for the requested effort, or its default when none is named."""
    level = reasoning.default if effort is None else effort
    if level not in reasoning.levels:
        raise APIError(
            f"Model {model} supports reasoning efforts: {', '.join(reasoning.levels)}.",
            param,
            "unsupported_value",
        )
    return reasoning.levels[level], level  # shared: callers copy before changing it


def merge_fields(target, extra, param, message):
    """Add extra's fields to target in place. Objects merge by key; any other repeat is a 400."""
    for key, value in extra.items():
        p = f"{param}.{key}" if param else key
        if key not in target:
            target[key] = copy.deepcopy(value)
        elif isinstance(target[key], dict) and isinstance(value, dict):
            merge_fields(target[key], value, p, message)
        else:
            raise APIError(message, p)


def request_options(req, model, stream, reasoning_fields=None):
    """Upstream Chat Completions options; a router's reasoning_fields replace reasoning_effort."""
    fields(req, REQUEST_FIELDS, "")
    for key in ("stream", "store", "parallel_tool_calls", "background", "logprobs"):
        if key in req and type(req[key]) is not bool:
            raise APIError("Expected a boolean.", key)
    if req.get("background"):
        unsupported("Background jobs are not implemented.", "background")
    if req.get("truncation", "disabled") != "disabled":
        unsupported("Automatic truncation/compaction is not implemented.", "truncation")
    for key in ("service_tier", "user", "safety_identifier", "prompt_cache_key"):
        if req.get(key) is not None:
            unsupported("Pass backend-specific options explicitly in backend_options.", key)
    metadata = object_value(req.get("metadata", {}), "metadata")
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
        raise APIError("Metadata values must be strings.", "metadata")
    out = {"model": model, "stream": stream}
    for key in ("temperature", "top_p", "parallel_tool_calls"):
        if key in req:
            out[key] = req[key]
    if "max_output_tokens" in req:
        value = req["max_output_tokens"]
        if type(value) is not int or value <= 0:
            raise APIError("Expected a positive integer.", "max_output_tokens")
        out["max_tokens"] = value
    effort = requested_effort(req)
    native = copy.deepcopy(reasoning_fields) if reasoning_fields is not None else {}
    if reasoning_fields is None and effort is not None:
        out["reasoning_effort"] = effort
    if "text" in req:
        text = object_value(req["text"], "text")
        fields(text, {"format"}, "text")
        fmt = object_value(text.get("format", {"type": "text"}), "text.format")
        kind = fmt.get("type")
        if kind == "json_schema":
            fields(fmt, {"type", "name", "description", "schema", "strict"}, "text.format")
            out["response_format"] = {
                "type": kind,
                "json_schema": {k: v for k, v in fmt.items() if k != "type"},
            }
        elif kind in ("text", "json_object"):
            fields(fmt, {"type"}, "text.format")
            out["response_format"] = fmt
        else:
            unsupported("Unsupported text format.", "text.format")
    if "tools" in req:
        tools = []
        for i, raw in enumerate(array(req["tools"], "tools")):
            p = f"tools[{i}]"
            tool = object_value(raw, p)
            if tool.get("type") != "function":
                unsupported("Only client-executed function tools are supported.", p)
            fields(tool, {"type", "name", "description", "parameters", "strict"}, p)
            string(tool.get("name"), p + ".name", True)
            tools.append(
                {"type": "function", "function": {k: v for k, v in tool.items() if k != "type"}}
            )
        out["tools"] = tools
    if "tool_choice" in req:
        choice = req["tool_choice"]
        if isinstance(choice, str) and choice in ("auto", "none", "required"):
            out["tool_choice"] = choice
        elif isinstance(choice, dict) and choice.get("type") == "function":
            fields(choice, {"type", "name"}, "tool_choice")
            out["tool_choice"] = {
                "type": "function",
                "function": {"name": string(choice.get("name"), "tool_choice.name", True)},
            }
        else:
            unsupported("Unsupported tool choice.", "tool_choice")
    includes = array(req.get("include", []), "include")
    if any(i != "message.output_text.logprobs" for i in includes):
        unsupported("Only message.output_text.logprobs is supported.", "include")
    top = req.get("top_logprobs", 0)
    if type(top) is not int or not 0 <= top <= 20:
        raise APIError("Expected an integer between 0 and 20.", "top_logprobs")
    want_lp = req.get("logprobs", False) or bool(includes) or top > 0
    if want_lp:
        out.update(logprobs=True, top_logprobs=top)
    extras = object_value(req.get("backend_options", {}), "backend_options")
    for key in extras:
        if key in MANAGED_FIELDS or key in out:
            raise APIError(
                "backend_options cannot override bridge-managed fields.", "backend_options." + key
            )
    # Reasoning keeps levels off managed and translated fields, so a level's field can
    # only meet backend_options, where objects such as chat_template_kwargs merge by key.
    out.update(native)
    merge_fields(
        out,
        extras,
        "backend_options",
        "backend_options cannot override fields set by reasoning.effort.",
    )
    if stream:
        out["stream_options"] = {"include_usage": True}
    return out


def arguments(value):
    """Keep the backend's exact argument string; tolerate object-valued local server replies."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
