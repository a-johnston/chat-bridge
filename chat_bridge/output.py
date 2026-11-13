"""One assembler for JSON replies and incremental Chat Completions SSE chunks."""

import copy
import time
import uuid

from .errors import APIError
from .translate import arguments


def new_id(prefix):
    return prefix + "_" + uuid.uuid4().hex


def merge_delta(target, delta):
    for key, value in delta.items():
        if value is None and key in target:
            continue
        if isinstance(value, str) and isinstance(target.get(key), str):
            target[key] += value
        elif isinstance(value, dict) and isinstance(target.get(key), dict):
            merge_delta(target[key], value)
        elif isinstance(value, list) and isinstance(target.get(key), list):
            target[key].extend(copy.deepcopy(value))
        else:
            target[key] = copy.deepcopy(value)


def reasoning_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(
            b.get("text", b.get("thinking", ""))
            for b in value
            if isinstance(b, dict) and isinstance(b.get("text", b.get("thinking", "")), str)
        )
    return ""


class Assembler:
    def __init__(self, rid, model, request, reserved_call_ids=()):
        self.rid, self.model, self.request = rid, model, request
        self.reserved_call_ids = set(reserved_call_ids)
        self.created = int(time.time())
        self.output, self.events = [], []
        self.sequence = 0
        self.message = {"role": "assistant", "content": None}
        self.calls = {}
        self.reasoning_item = self.text_item = None
        self.finish_reason = None
        self.usage = None
        self.upstream_id = None
        self.logprobs = {}
        self.timings = None

    def emit(self, kind, **values):
        self.events.append(
            copy.deepcopy({"type": kind, "sequence_number": self.sequence, **values})
        )
        self.sequence += 1

    def drain(self):
        events, self.events = self.events, []
        return events

    def response(self, status="in_progress", error=None):
        usage = None
        if self.usage is not None:
            u = self.usage
            usage = {
                "input_tokens": u.get("prompt_tokens", 0),
                "output_tokens": u.get("completion_tokens", 0),
                "total_tokens": u.get("total_tokens", 0),
                "input_tokens_details": {
                    "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                },
                "output_tokens_details": {
                    "reasoning_tokens": (u.get("completion_tokens_details") or {}).get(
                        "reasoning_tokens", 0
                    )
                },
            }
        extras = {
            k: v
            for k, v in self.message.items()
            if k not in ("role", "content", "tool_calls", "reasoning_content", "refusal")
        }
        bridge = {"finish_reason": self.finish_reason, "upstream_id": self.upstream_id}
        remapped = {
            c["id"]: c["upstream_id"]
            for c in self.calls.values()
            if c["upstream_id"] and c["id"] != c["upstream_id"]
        }
        if remapped:
            bridge["tool_call_id_map"] = remapped
        tool_fields = {
            c["id"]: {**c["extra"], "function": c["function_extra"]}
            for c in self.calls.values()
            if c["extra"] or c["function_extra"]
        }
        if tool_fields:
            bridge["tool_call_fields"] = tool_fields
        if extras:
            bridge["message_fields"] = extras
        if self.logprobs:
            bridge["logprobs"] = self.logprobs
        if self.timings is not None:
            bridge["timings"] = self.timings
        reason = "max_output_tokens" if self.finish_reason == "length" else "content_filter"
        return copy.deepcopy(
            {
                "id": self.rid,
                "object": "response",
                "created_at": self.created,
                "completed_at": int(time.time()) if status != "in_progress" else None,
                "status": status,
                "error": error,
                "incomplete_details": {"reason": reason} if status == "incomplete" else None,
                "model": self.model,
                "output": self.output,
                "usage": usage,
                "previous_response_id": self.request.get("previous_response_id"),
                "instructions": self.request.get("instructions"),
                "tools": self.request.get("tools", []),
                "tool_choice": self.request.get("tool_choice", "auto"),
                "parallel_tool_calls": self.request.get("parallel_tool_calls", True),
                "metadata": self.request.get("metadata", {}),
                "store": self.request.get("store", True),
                "temperature": self.request.get("temperature"),
                "top_p": self.request.get("top_p"),
                "max_output_tokens": self.request.get("max_output_tokens"),
                "top_logprobs": self.request.get("top_logprobs", 0),
                "truncation": "disabled",
                "background": False,
                "reasoning": self.request.get("reasoning"),
                "text": self.request.get("text", {"format": {"type": "text"}}),
                "bridge": bridge,
            }
        )

    def start(self):
        self.emit("response.created", response=self.response())
        self.emit("response.in_progress", response=self.response())

    def add(self, item):
        index = len(self.output)
        self.output.append(item)
        self.emit("response.output_item.added", output_index=index, item=item)
        return index

    def text_delta(self, value, reasoning=False, refusal=False, logprobs=None):
        if not value:
            return
        if not isinstance(value, str):
            raise APIError(
                "Backend returned non-text assistant content.",
                code="invalid_upstream_response",
                status=502,
            )
        if reasoning:
            if self.reasoning_item is None:
                item = {
                    "id": new_id("rs"),
                    "type": "reasoning",
                    "status": "in_progress",
                    "summary": [],
                    "content": [],
                }
                self.reasoning_item = self.add(item)
                part = {"type": "reasoning_text", "text": ""}
                self.emit(
                    "response.reasoning_part.added",
                    output_index=self.reasoning_item,
                    item_id=item["id"],
                    content_index=0,
                    part=part,
                )
                item["content"].append(part)
            index = self.reasoning_item
            item = self.output[index]
            item["content"][0]["text"] += value
            kind = "response.reasoning_text.delta"
        else:
            if self.text_item is None:
                item = {
                    "id": new_id("msg"),
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                }
                self.text_item = self.add(item)
            index = self.text_item
            item = self.output[index]
            part_kind = "refusal" if refusal else "output_text"
            part = next((p for p in item["content"] if p["type"] == part_kind), None)
            if part is None:
                part = (
                    {"type": "refusal", "refusal": ""}
                    if refusal
                    else {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
                )
                self.emit(
                    "response.content_part.added",
                    output_index=index,
                    item_id=item["id"],
                    content_index=len(item["content"]),
                    part=part,
                )
                item["content"].append(part)
            part["refusal" if refusal else "text"] += value
            kind = "response.refusal.delta" if refusal else "response.output_text.delta"
        content_index = 0 if reasoning else item["content"].index(part)
        self.emit(
            kind,
            output_index=index,
            item_id=item["id"],
            content_index=content_index,
            delta=value,
            **({"logprobs": logprobs} if logprobs else {}),
        )

    def tool_delta(self, delta, fallback_index=0, final=False, logprobs=None):
        index = delta.get("index", fallback_index)
        if type(index) is not int or index < 0:
            raise APIError(
                "Invalid backend tool index.", code="invalid_upstream_response", status=502
            )
        state = self.calls.setdefault(
            index,
            {
                "id": None,
                "upstream_id": None,
                "name": "",
                "arguments": "",
                "output_index": None,
                "sent": 0,
                "extra": {},
                "function_extra": {},
            },
        )
        cid = delta.get("id")
        if cid:
            if state["upstream_id"] and state["upstream_id"] != cid:
                raise APIError(
                    "Backend changed a tool call ID mid-stream.",
                    code="invalid_upstream_response",
                    status=502,
                )
            if any(c["upstream_id"] == cid for k, c in self.calls.items() if k != index):
                raise APIError(
                    "Backend returned duplicate tool call IDs.",
                    code="invalid_upstream_response",
                    status=502,
                )
            if state["upstream_id"] is None:
                state["upstream_id"] = cid
                state["id"] = new_id("call") if cid in self.reserved_call_ids else cid
        function = delta.get("function") or {}
        merge_delta(
            state["extra"],
            {k: v for k, v in delta.items() if k not in ("index", "id", "type", "function")},
        )
        merge_delta(
            state["function_extra"],
            {k: v for k, v in function.items() if k not in ("name", "arguments")},
        )
        name = function.get("name") or ""
        if name and state["output_index"] is not None:
            raise APIError(
                "Backend changed a tool name after streaming arguments.",
                code="invalid_upstream_response",
                status=502,
            )
        state["name"] += name
        if "arguments" in function:
            state["arguments"] += arguments(function["arguments"])
        if final and not state["id"]:
            state["id"] = new_id("call")
        if final and not state["name"]:
            raise APIError(
                "Backend tool call has no name.", code="invalid_upstream_response", status=502
            )
        if (
            state["output_index"] is None
            and state["id"]
            and state["name"]
            # A name may itself arrive in fragments before the first argument bytes.
            and (state["arguments"] or final)
        ):
            item = {
                "id": new_id("fc"),
                "type": "function_call",
                "status": "in_progress",
                "call_id": state["id"],
                "name": state["name"],
                "arguments": "",
            }
            state["output_index"] = self.add(item)
        if state["output_index"] is not None:
            item = self.output[state["output_index"]]
            new = state["arguments"][state["sent"] :]
            item["arguments"] = state["arguments"]
            if new:
                self.emit(
                    "response.function_call_arguments.delta",
                    item_id=item["id"],
                    output_index=state["output_index"],
                    delta=new,
                    **({"logprobs": logprobs} if logprobs else {}),
                )
            state["sent"] = len(state["arguments"])

    def feed(self, chunk, collected=False):
        if not isinstance(chunk, dict) or chunk.get("error"):
            raise APIError(
                "Backend returned an error or invalid chat completion.",
                code="upstream_error",
                status=502,
            )
        self.upstream_id = chunk.get("id", self.upstream_id)
        if chunk.get("usage") is not None:
            usage = chunk["usage"]
            if not isinstance(usage, dict):
                self.invalid("usage must be an object")
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if key in usage and (type(usage[key]) is not int or usage[key] < 0):
                    self.invalid("usage counts must be nonnegative integers")
            for key in ("prompt_tokens_details", "completion_tokens_details"):
                if usage.get(key) is not None and not isinstance(usage[key], dict):
                    self.invalid("usage details must be objects")
            self.usage = usage
        if "timings" in chunk:
            self.timings = chunk["timings"]
        choices = chunk.get("choices", [])
        if not isinstance(choices, list):
            self.invalid("choices must be an array")
        if not choices:
            if collected:
                self.invalid("missing choices")
            return
        if len(choices) != 1 or not isinstance(choices[0], dict) or choices[0].get("index", 0) != 0:
            raise APIError(
                "Bridge expects exactly one backend choice.",
                code="invalid_upstream_response",
                status=502,
            )
        choice = choices[0]
        delta = choice.get("message" if collected else "delta")
        if not isinstance(delta, dict):
            self.invalid("missing or invalid message/delta")
        if "function_call" in delta:
            self.invalid("legacy function_call is unsupported; use tool_calls")
        if delta.get("content") is not None and not isinstance(delta["content"], str):
            self.invalid("assistant content must be text or null")
        if delta.get("refusal") is not None and not isinstance(delta["refusal"], str):
            self.invalid("refusal must be text")
        calls = delta.get("tool_calls") or []
        if not isinstance(calls, list):
            self.invalid("tool_calls must be an array")
        for call in calls:
            if not isinstance(call, dict) or call.get("type", "function") != "function":
                self.invalid("invalid function call")
            if call.get("id") is not None and not isinstance(call["id"], str):
                self.invalid("tool call ID must be a string")
            function = call.get("function") or {}
            if not isinstance(function, dict) or (
                function.get("name") is not None and not isinstance(function["name"], str)
            ):
                self.invalid("invalid function name")
        lp = choice.get("logprobs") or {}
        if not isinstance(lp, dict) or any(
            v is not None and not isinstance(v, list) for v in lp.values()
        ):
            self.invalid("logprobs must contain arrays")
        for entry in lp.get("tool_calls") or []:
            if (
                not isinstance(entry, dict)
                or type(entry.get("index")) is not int
                or not isinstance(entry.get("content"), list)
            ):
                self.invalid("invalid tool logprobs")
        if lp:
            merge_delta(self.logprobs, {k: v for k, v in lp.items() if k != "tool_calls"})
            for entry in lp.get("tool_calls") or []:
                target = next(
                    (
                        e
                        for e in self.logprobs.setdefault("tool_calls", [])
                        if e["index"] == entry["index"]
                    ),
                    None,
                )
                if target is None:
                    self.logprobs["tool_calls"].append(copy.deepcopy(entry))
                else:
                    target["content"].extend(entry.get("content") or [])
            self.emit("bridge.logprobs", logprobs=lp)
        # JSON object property order must not change the semantic output item order.
        order = {
            "reasoning_content": 0,
            "reasoning": 1,
            "thinking": 2,
            "reasoning_details": 3,
            "content": 4,
            "refusal": 5,
            "tool_calls": 6,
        }
        reasoning_emitted = False
        for key in sorted(delta, key=lambda k: order.get(k, 7)):
            value = delta[key]
            if key == "tool_calls":
                for i, call in enumerate(value or []):
                    lps = next(
                        (
                            e["content"]
                            for e in lp.get("tool_calls") or []
                            if e["index"] == call.get("index", i)
                        ),
                        None,
                    )
                    self.tool_delta(call, i, final=collected, logprobs=lps)
            elif key == "role":
                continue
            elif key == "content":
                if value is not None:
                    self.text_delta(value, logprobs=lp.get("content"))
                    self.message["content"] = (self.message["content"] or "") + value
            elif key == "refusal":
                if value:
                    self.text_delta(value, refusal=True)
                    self.message["refusal"] = self.message.get("refusal", "") + value
            else:
                merge_delta(self.message, {key: value})
                if key in ("reasoning_content", "reasoning", "thinking", "reasoning_details"):
                    text = reasoning_text(value)
                    if text and not reasoning_emitted:
                        self.text_delta(text, reasoning=True, logprobs=lp.get("reasoning_content"))
                        reasoning_emitted = True
        if choice.get("finish_reason") is not None:
            self.finish_reason = choice["finish_reason"]

    @staticmethod
    def invalid(message):
        raise APIError(
            "Invalid backend response: " + message + ".",
            code="invalid_upstream_response",
            status=502,
        )

    def finish(self):
        if self.finish_reason not in ("stop", "tool_calls", "length", "content_filter"):
            raise APIError(
                "Backend stream ended without a supported finish_reason.",
                code="incomplete_upstream_response",
                status=502,
            )
        for index in sorted(self.calls):
            self.tool_delta({"index": index}, final=True)
        if self.calls:
            self.message["tool_calls"] = [
                {
                    **c["extra"],
                    "id": c["id"],
                    "type": "function",
                    "function": {
                        **c["function_extra"],
                        "name": c["name"],
                        "arguments": c["arguments"],
                    },
                }
                for _, c in sorted(self.calls.items())
            ]
        status = "incomplete" if self.finish_reason in ("length", "content_filter") else "completed"
        for index, item in enumerate(self.output):
            item["status"] = status
            if item["type"] == "function_call":
                tool_index = next(k for k, c in self.calls.items() if c["output_index"] == index)
                lps = next(
                    (
                        e.get("content", [])
                        for e in self.logprobs.get("tool_calls", [])
                        if e["index"] == tool_index
                    ),
                    [],
                )
                if lps:
                    item["logprobs"] = lps
                self.emit(
                    "response.function_call_arguments.done",
                    item_id=item["id"],
                    output_index=index,
                    name=item["name"],
                    arguments=item["arguments"],
                )
            else:
                reasoning = item["type"] == "reasoning"
                if reasoning:
                    item["logprobs"] = self.logprobs.get("reasoning_content") or []
                for ci, part in enumerate(item["content"]):
                    refusal = part["type"] == "refusal"
                    channel = "reasoning_content" if reasoning else "content"
                    if not refusal:
                        part["logprobs"] = self.logprobs.get(channel) or []
                    kind = (
                        "reasoning_text" if reasoning else "refusal" if refusal else "output_text"
                    )
                    self.emit(
                        f"response.{kind}.done",
                        item_id=item["id"],
                        output_index=index,
                        content_index=ci,
                        **{
                            "refusal" if refusal else "text": part["refusal" if refusal else "text"]
                        },
                        **({"logprobs": part["logprobs"]} if not refusal else {}),
                    )
                    self.emit(
                        "response.reasoning_part.done"
                        if reasoning
                        else "response.content_part.done",
                        item_id=item["id"],
                        output_index=index,
                        content_index=ci,
                        part=part,
                    )
            self.emit("response.output_item.done", output_index=index, item=item)
        return self.response(status)
