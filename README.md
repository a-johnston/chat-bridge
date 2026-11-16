# chat-bridge

A small, single-process **stateful Responses → Chat Completions** adapter for local model servers.
It reconstructs the full `messages` array when a client supplies `previous_response_id`. It does
not run tools or require a model SDK, database, tokenizer, or GPU.

## Run

```sh
uv sync
uv run chat-bridge --profile basalt --model YOUR_MODEL
# Other backends:
uv run chat-bridge --upstream http://127.0.0.1:8000/v1 --profile ninfer
```

The bridge listens on `127.0.0.1:8090`. `model` can be supplied per request or with `--model`.
The upstream defaults to `http://127.0.0.1:8080/v1`, or `http://127.0.0.1:8091/v1`
with `--profile basalt` (also via `CHAT_BRIDGE_PROFILE`). An explicit `--upstream` or
`CHAT_BRIDGE_UPSTREAM` overrides the profile default; CLI takes precedence over the environment.
The upstream URL must be the Chat Completions **base URL**, normally ending in `/v1`.
On startup, the bridge checks the upstream's `/models` endpoint under that base URL and logs
whether it is reachable. Non-success HTTP statuses are reported separately from connection
failures. The check uses upstream authentication, waits at most five seconds, and does not
prevent startup if the upstream is unavailable. It checks connectivity, not inference readiness.

Python 3.11+; Python 3.14+ uses built-in zstd, older versions use `backports.zstd`.

```sh
curl -s localhost:8090/v1/responses -H 'Content-Type: application/json' \
  -d '{"model":"YOUR_MODEL","instructions":"Be concise.","input":"Remember the number 42."}'

curl -s localhost:8090/v1/responses -H 'Content-Type: application/json' \
  -d '{"previous_response_id":"resp_COPY_FROM_ABOVE","input":"What number?"}'
```

Or use an OpenAI client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8090/v1", api_key="unused")
r = client.responses.create(model="YOUR_MODEL", input="Hello")
r = client.responses.create(model="YOUR_MODEL", previous_response_id=r.id, input="Go on")
print(r.output_text)
```

Set `CHAT_BRIDGE_API_KEY` for bridge authentication and `CHAT_BRIDGE_UPSTREAM_API_KEY` for separate
upstream authentication. Client Authorization headers are **not** forwarded. Also available:
`CHAT_BRIDGE_UPSTREAM`, `CHAT_BRIDGE_PROFILE`, `CHAT_BRIDGE_MODEL`. Other settings are CLI flags;
see `uv run chat-bridge --help`.

### Funnel / browser frontend

**Set a key before exposing the listener through any proxy, including a funnel to loopback.**
A loopback bind is not an authentication boundary. For example:

```sh
export CHAT_BRIDGE_API_KEY="$(openssl rand -hex 32)"
# Set CHAT_BRIDGE_UPSTREAM_API_KEY too if Basalt requires a separate key.
uv run chat-bridge --upstream http://127.0.0.1:8080/v1 --profile basalt \
  --cors-origin https://YOUR_FRONTEND_ORIGIN
```

Configure the frontend to send `Authorization: Bearer <CHAT_BRIDGE_API_KEY>` and point it at the
funnel's `/v1` base URL. `--cors-origin` takes an exact origin (scheme/host/optional port, no path),
can be repeated, and requires a configured key. It defaults to no cross-origin access; no wildcard
origins or cookie credentials are enabled. Preflights allow Authorization, Content-Encoding,
Content-Type, client-request and session headers; responses expose X-Request-Id, Accept-Encoding,
and Retry-After.
Preflights do not need a token, but actual API calls do, including `/props`, `/health`, and SSE.
Supply the token to a trusted frontend at runtime; do not embed it in public JavaScript, URLs, or logs.
With a key configured, local monitoring also needs it (there is no public-health exception):

```sh
curl --fail -H "Authorization: Bearer $CHAT_BRIDGE_API_KEY" http://127.0.0.1:8090/health
```

**Remote clients upload media inline by default** (`data:` URLs, optionally with gzip/zstd request
compression). HTTP(S) media references in their input, tool results, or cached history are rejected
before inference. This guard applies to every backend profile. If URL input is necessary, first
configure the upstream's outbound URL/redirect policy (e.g. Basalt `--image-url-host HOST[:PORT]`),
then explicitly enable `--allow-remote-media-urls`. That flag does not validate DNS or redirects and
must not be used with an unrestricted URL-fetching backend. Basalt `--image-remote-only` is useful
additional defense, especially if it has other local forwarders.

Every upstream request carries a bridge-generated X-Forwarded-For header. Basalt consequently applies
its **remote** source policy even to a directly local bridge client; enabling URLs at the bridge does
not restore local privileges upstream. Inline data still works without a URL allowlist.

## What is implemented

- `POST /v1/chat/completions` (also `/v1/chat/completion`): stateless Chat Completions
  pass-through to upstream `/v1/chat/completions`. JSON fields are forwarded without Responses
  translation, model fallback, history reconstruction, or cache access. Native response bodies,
  HTTP statuses, SSE chunks (including `[DONE]`), request IDs, and retry headers are preserved.
  Session/client-request headers are forwarded; authentication, request/response byte limits,
  decompression, and the remote-media URL guard still apply. No bridge SSE events or heartbeats
  are injected; SSE responses add `cache-control: no-cache` and `x-accel-buffering: no` so
  reverse proxies do not buffer the stream.

- `POST /v1/responses`: JSON or real incremental SSE (`stream:true`). Typed item/part lifecycle,
  text, refusal, raw reasoning and function argument delta events; monotonic sequence numbers;
  `response.completed`, `response.incomplete`, or `response.failed` terminal events. No Chat
  Completions `[DONE]` sentinel is exposed. Streamed and non-streamed replies use one assembler.
  Typed `response.in_progress` heartbeats are sent every 15 seconds (`--heartbeat-interval`), even
  while waiting for backend headers, a queue/model load/prompt read, or comment-only SSE. Pending
  backend reads are not cancelled by heartbeat timers. Initially, the bridge allows **up to one
  heartbeat interval** for upstream response preparation before opening downstream SSE. Quick HTTP
  errors retain their HTTP status, native JSON diagnostics, and `Retry-After`, so status-based
  clients can retry. A ready, successful upstream opens SSE immediately; a longer header/error-body
  wait opens it at the deadline with `response.created`. After SSE has opened, later failures use
  `response.failed` inside HTTP 200. A disconnect during the initial grace period cancels the
  pending backend request rather than leaving it running.
- `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}` for cached responses.
- `GET /v1/status`: upstream status pass-through, preserving query parameters, native response
  bodies, HTTP statuses, and retry headers. Uses bridge/upstream authentication and upstream
  response size limits; no cache access. Unlike `/health`, this reports the upstream's status.
- `GET /v1/models`: upstream model-list proxy. `GET /props`: configured bridge capabilities;
  in the Basalt profile it also proxies native `/props`, preserving Basalt detection and filtering
  advertised extras to the ones the bridge can forward. `GET /health`: liveness only.
- `Content-Encoding: gzip` and `zstd` on JSON POST bodies, including concatenated members/frames.
  Both wire and decompressed bytes are capped (`--max-payload-mib`, default 64). Truncation and
  trailing junk are errors. One content coding per request; unknown codings get 415 and
  `Accept-Encoding`. Responses are currently uncompressed. Upstream JSON responses/decoded SSE
  streams have a **separate** cumulative limit (`--max-upstream-mib`, default 256), so increase it
  deliberately for very long logprob-rich replies; the request limit does not cap reply size.
- Function definitions, named/required/auto/none tool choice, parallel calls, results, and raw JSON
  argument strings. Calls retain their upstream `call_id` unless it collides with an older call
  in the chain; Responses item `id` is a **different** identifier. Missing or colliding call IDs
  are generated once and used in both output and stored chat history. Collision mappings are
  exposed in `response.bridge.tool_call_id_map`. Results are matched by ID, checked for duplicates/missing calls, and ordered to
  match their calls. Return all results from a parallel batch in one request. The bridge does
  not execute tools, enforce their schemas, or make a backend support constrained decoding.
- `reasoning_content`, `reasoning` and `thinking` output, including recognized structured thinking
  text, becomes a `reasoning` item with **raw** `reasoning_text` content, not a made-up summary.
  Stored chat messages retain original backend fields, including unknown thinking/signature
  fields. Extra fields are visible under `response.bridge.message_fields`. Raw reasoning is
  a local-server extension, not a guarantee of compatibility with every hosted Responses client.
- `reasoning.effort` → `reasoning_effort`; `text.format` → `response_format`;
  `max_output_tokens` → `max_tokens`. Unsupported fields fail explicitly rather than disappear.
- `include:["message.output_text.logprobs"]`, positive `top_logprobs`, or `logprobs:true` map
  to chat logprobs. Content probabilities appear on `output_text.logprobs`; Basalt thinking/tool
  probabilities appear on their content/call items. `response.bridge.logprobs` preserves every
  channel, even for tokens with no visible text; `bridge.logprobs` SSE events expose raw chunks.
  Logprobs are never estimated or fabricated when a backend omits them.
- Explicit `backend_options` extension for native sampling/template fields. Example:
  `{"backend_options":{"top_k":40,"chat_template_kwargs":{"preserve_thinking":true}}}`.
  It cannot override bridge-managed fields. Unknown top-level fields are rejected. Backend
  options are intentionally not capability-filtered: native backend errors are propagated.

### Backend profiles and media

| Profile | Images | Video | Files/documents | Media in tool results | Answer now |
| --- | --- | --- | --- | --- | --- |
| `generic` (default) | off | off | off | off | off |
| `basalt` | on | on | on | on | on |
| `ninfer` | on | on | off | off | off |

Profiles describe **translation support**, not the loaded model's abilities. They are explicit;
there are no speculative capability probes or retry-with-fields-dropped fallbacks. The backend
still decides which modalities, sampling options, effort values and tool constraints it supports.
Basalt and NInfer must be started with vision enabled for visual input. In particular, the bridge
cannot make a text-only backend understand a PDF or video.

`--media images,video,files,tool_media` overrides a profile's media gates (empty disables all).
For another backend, enable only its documented chat content formats. `Settings(capabilities=...)`
also permits programmatic overrides.

Responses content is mapped without fetching, decoding or flattening media:

- `input_image` with `image_url` → chat `image_url` (preserves detail).
- `input_video` with `video_url`, optional `fps`/`max_frames` → chat `video_url`.
- `input_file` with `file_data` or `file_url`, optional `filename`/`pages` → chat `file`.
  Data URLs are preserved; bare base64 is wrapped as `application/octet-stream` (supply a filename).
  Basalt's existing ingestion handles PDF, DOCX, PPTX, XLSX and text; the bridge does no document
  extraction, OCR or video sampling itself.
- Tool `function_call_output.output` accepts either a string or the same array of text/media parts
  when `tool_media` is enabled. It remains a `role:tool` message with the original `tool_call_id`.

Only HTTP(S) and data URLs are understood; local paths and `file:` URLs are refused. Remote,
proxied and browser-origin clients must use inline data unless the operator explicitly enables
URL input as described above. Direct native loopback clients may name HTTP(S) URLs, but Basalt
still requires them to match its remote URL allowlist. There is no Files API or `file_id` resolution.
Audio and arbitrary unknown modalities are rejected rather than lost.

Example tool result:

```json
{
  "model": "YOUR_MODEL",
  "previous_response_id": "resp_...",
  "input": [{
    "type": "function_call_output",
    "call_id": "call_FROM_THE_FUNCTION_CALL",
    "output": [
      {"type": "input_text", "text": "Here is the document and screenshot."},
      {"type": "input_file", "filename": "report.pdf", "file_data": "data:application/pdf;base64,..."},
      {"type": "input_image", "image_url": "data:image/png;base64,..."}
    ]
  }]
}
```

### Basalt answer-now

`POST /v1/answer_now` accepts `{"response_id":"resp_..."}` (or `request_id`) or `{"session_id":"..."}`.
The bridge sends its response ID upstream as `x-client-request-id`, which Basalt already accepts as
a target. A streaming response exposes this ID in `X-Request-Id` and `response.created`. To target a
request before its headers arrive, choose `x-client-request-id: my-request` on creation and call
`{"request_id":"my-request"}` while it is active. Reusing an active client ID is a 400.
There is a small registration race if answer-now reaches Basalt before the generation request;
retry a 404 once that request is registered. Basalt's 409 (already answering/finished/not thinking)
is not retried. No answer-now is emulated for other backends.

A stable `x-session-id` is assigned per chain, or taken from a client's session header/body.
The bridge recognizes Basalt's `x-llm-flow-id`, `x-claude-code-session-id`, `x-session-id`, and
`x-session-affinity` headers in that order and forwards the chosen value as `x-session-id`.
This helps backend KV-slot affinity; the response cache itself contains **messages, not KV state**.

## Cache semantics and concurrency

Default: `--cache-policy lru --cache-entries 256 --cache-mib 256`. LRU supports frontend regenerate,
edit, and back-navigation from older responses; select `replace` only for linear clients that can
recover by resending full input.

- Each cached response owns a full, replayable chat snapshot. An in-flight request captures its
  predecessor before calling the backend; eviction cannot invalidate that captured snapshot.
- `replace` removes **only the named predecessor** when a stored successor commits successfully.
  Unrelated conversations are not removed just because another conversation advances. Parallel
  children that already captured the same parent can both finish and remain usable.
- `lru` retains predecessors for branching, retries and back-navigation until the entry/byte budget
  is reached. Use it if clients may refer to older IDs after a successor has completed. With
  `replace`, a *late-starting* sibling cannot use an already-evicted predecessor.
- Both policies still evict the least-recently-used remaining entries under capacity pressure.
  Byte accounting uses compact UTF-8 serialized snapshots, not exact Python heap usage; set a
  conservative budget. History is encoded once per invocation, and those bytes are used for the
  upstream request while their exact length is reused for preflight/final cache accounting. Only
  the new assistant message and response need encoding at commit; invocation-only instructions
  stay outside stored history. Large-history encoding and result preparation run in worker threads,
  but cache mutation/eviction stays atomic on the event loop. CPython encoding can still contend
  for the GIL; this is not a hard latency guarantee. Active requests also consume memory outside
  this budget. There is no admission limit yet, so this is not an Internet-facing multi-tenant service.
- Failed or unstored generations do not replace the parent. Disconnecting an unfinished stream
  closes the upstream and does not commit it; a generation that finished before the disconnect
  was observed may already have committed. Disconnecting while a non-streaming request (Responses
  or Chat Completions) or a stream's headers are pending cancels the backend request the same way.
  `store:false` can read a stored predecessor but does not cache its own ID. Incomplete generations with a valid finish
  reason are stored; interrupted/broken streams are not. Known oversized input history is rejected
  with 413 **before** inference. The final snapshot is checked again because output size cannot be
  predicted: output/logprobs can still overflow the cache after text has streamed, in which case the
  terminal event is `response.failed` with `cache_entry_too_large` and the parent is retained. The
  bridge does not silently discard requested storage or return a successful but unusable stored ID.
  Increase `--cache-mib` or explicitly use `store:false` when needed. The cache is volatile: misses
  return an actionable 404, never silently start a new conversation.
- As in Responses, `instructions` are **not inherited** through `previous_response_id`. They are
  prepended for this invocation only. Explicit system/developer messages in `input` *are* history.
  Tools and sampling options also need to be supplied on each invocation. Changing models within
  a stored chain is rejected.

Run exactly **one worker**. Multiple processes would have independent caches. A shared cache and
request registry would be needed before adding workers or replicas. Stateless full-history
`input` is supported, including replay of this bridge's raw reasoning and function-call items.

## Boundaries and security

This is a deliberate Responses subset, not a complete clone of the hosted service. No hosted,
custom/free-form or namespace tools, item references, encrypted reasoning, background jobs,
websocket transport, durable storage, billing, or automatic compaction. Raw backend message
extensions are losslessly replayed with cached IDs; stateless replay of nonstandard backend
extensions may require explicit assistant `reasoning_content` or backend-specific client handling.
A backend may itself discard old reasoning unless its preserve-thinking option is enabled.

Without `CHAT_BRIDGE_API_KEY`, only a provably direct native loopback request is accepted: the socket
peer and sole Host must be loopback, with no forwarding metadata, Origin, or non-`none` Sec-Fetch-Site.
Unknown peers/Hosts and proxy headers (including empty values and underscore variants) fail closed.
An arbitrary Bearer header cannot grant access if the operator has not configured a key. With a key,
all HTTP routes require it. CORS preflights are the only unauthenticated cross-origin operation and
cannot invoke inference. Authentication failures and ordinary API errors carry configured CORS
headers. The CLI disables Uvicorn's automatic proxy-header trust; client forwarding claims never
make a request local. Upstream forwarding headers are generated from the observed socket peer, not
copied from a client-supplied chain.

A proxy that strips **all** forwarding/browser metadata and rewrites Host to localhost is
indistinguishable from a local native client. Always configure a key for tunnels/funnels/proxies,
not just for non-loopback binds; preserve proxy metadata as defense in depth. This key protects a
**single shared cache**, not isolated tenants. There is no rate/admission limiting or per-user cache
isolation; use the funnel's TLS/access controls and an appropriate rate-limiting proxy for exposed
deployments. Keep the upstream private and configure its outbound-network policy. Rejecting local
filenames or checking a hostname alone does not prevent SSRF through redirects or DNS changes.
Backend credentials and prompts are not logged by bridge application code. Individual requests
cannot select arbitrary upstream API endpoints.

Reasoning token counts require the backend to report `completion_tokens_details.reasoning_tokens`;
there is no tokenizer-based estimation here. `prompt_cache_key` and encrypted reasoning includes
remain unsupported; do not route pi through the bridge expecting hosted Responses parity yet.

## Future compaction

Compaction fits best as an **explicit context transformation** and new snapshot, not an eviction
side effect. A future `/v1/responses/compact` adapter could accept/return standard-style compaction
items where possible, while a backend-neutral summarization mode would need a documented local
extension. Hosted opaque/encrypted compaction items are not portable to arbitrary chat models.
Keep a canonical item history/provenance alongside the rendered chat snapshot when implementing
that: summaries should preserve unresolved tool calls, IDs, media references and the instruction
boundary. Do not claim an ordinary model-written summary is a lossless or interoperable opaque
compaction. For now, context overflow is an upstream error; the bridge does not truncate silently.

## Development

```sh
uv sync --group dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Tests use mock Chat Completions transports, including streaming, failures, compressed bodies,
media/tool replay, SDK parsing/accumulation, and parallel cache branches. A real loopback socket
checks incremental delivery and disconnect cleanup. Tested on Python 3.11, 3.14 and 3.15; no live
Basalt/NInfer inference is exercised by the suite.
