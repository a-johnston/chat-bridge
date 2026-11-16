# chat-bridge

A small, single-process adapter that serves the OpenAI **Responses API** on top of a local
**Chat Completions** server. It keeps each response's conversation in memory, so clients can
continue with `previous_response_id` while the backend receives the full `messages` array. It
does not run tools or need a model SDK, database, tokenizer, or GPU.

## Quick start

Requires Python 3.11+.

```sh
uv sync
uv run chat-bridge --profile basalt --model YOUR_MODEL
# Other backends:
uv run chat-bridge --upstream http://127.0.0.1:8000/v1 --profile ninfer
```

```sh
curl -s localhost:8090/v1/responses -H 'Content-Type: application/json' \
  -d '{"model":"YOUR_MODEL","input":"Remember the number 42."}'

curl -s localhost:8090/v1/responses -H 'Content-Type: application/json' \
  -d '{"previous_response_id":"resp_COPY_FROM_ABOVE","input":"What number?"}'
```

Or with the OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8090/v1", api_key="unused")
r = client.responses.create(model="YOUR_MODEL", input="Hello")
r = client.responses.create(model="YOUR_MODEL", previous_response_id=r.id, input="Go on")
print(r.output_text)
```

## Configuration

CLI options override environment variables, which override the defaults below.
`uv run chat-bridge --help` shows the effective values.

| Option | Default | Description |
| --- | --- | --- |
| `--upstream URL` | per [profile](#profiles) | Upstream Chat Completions base URL, normally ending in `/v1` (not the full endpoint). Env: `CHAT_BRIDGE_UPSTREAM`. |
| `--profile NAME` | `generic` | Backend profile: `generic`, `basalt`, or `ninfer`. Env: `CHAT_BRIDGE_PROFILE`. |
| `--model ID` | none | Fallback model for requests that don't name one (directly or via their predecessor). Env: `CHAT_BRIDGE_MODEL`. |
| `--host ADDR` | `127.0.0.1` | Listen address. Non-loopback addresses require an API key or `--allow-unauthenticated`. |
| `--port PORT` | `8090` | Listen port. |
| `--cache-policy POLICY` | `lru` | `lru` keeps earlier responses for branching and regenerate. `replace` drops a response once its successor is stored; use it only for linear clients. |
| `--cache-entries N` | `256` | Maximum number of stored responses. |
| `--cache-mib N` | `256` | Cache budget, in MiB of serialized conversations. |
| `--max-payload-mib N` | `64` | Request size limit, applied to both compressed and decompressed bytes. |
| `--max-upstream-mib N` | `256` | Size limit for one backend response or an entire backend stream. |
| `--timeout SECONDS` | `600` | Upstream timeout per connect/read/write operation, not per generation. |
| `--heartbeat-interval SECONDS` | `15` | Interval between `response.in_progress` keep-alives on Responses streams. |
| `--api-key KEY` | none | Bridge API key that clients must send as a bearer token. Env: `CHAT_BRIDGE_API_KEY`. |
| `--generate-api-key [LENGTH]` | off | Generate an API key of `LENGTH` lowercase letters and digits (default 16) for this run, print it at startup, and require it. It's printed in dash-separated groups of 4, like `k3vq-8m2x-…`; the dashes are part of the key. |
| `--allow-unauthenticated` | off | Accept requests from any client without an API key. Does not allow remote media URLs. |
| `--cors-origin ORIGIN` | none | Browser origin to allow, such as `https://chat.example.com`, or `*` for any. Repeatable. Requires an API key or `--allow-unauthenticated`. |
| `--allow-remote-media-urls` | off | Let remote clients send HTTP(S) media URLs instead of inline `data:` URLs. See [Security](#security). |
| `--media LIST` | per profile | Replace the profile's media support with a comma-separated subset of `images,video,files,tool_media`. `''` disables all media. |

`--api-key`, `--generate-api-key`, and `--allow-unauthenticated` can't be combined; any of them
overrides `CHAT_BRIDGE_API_KEY`. To send a bearer token to the upstream, set
`CHAT_BRIDGE_UPSTREAM_API_KEY`; client `Authorization` headers are never forwarded.

At startup the bridge logs whether the upstream's `/models` endpoint is reachable, and starts
either way.

## Profiles

A profile tells the bridge which Chat Completions extensions the backend accepts. It doesn't change
what the loaded model can do: the backend must still be started with vision enabled for images, for
example. Requests that use a feature the profile doesn't support are rejected.

### `generic` (default)

- Upstream: `http://127.0.0.1:8080/v1`
- Text and function tools only. No media input or answer-now.

### `basalt`

- Upstream: `http://127.0.0.1:8091/v1`
- Media: images, video, files (`input_file`, extracted by Basalt), and media in tool results.
- Enables `POST /v1/answer_now`, which asks Basalt to stop reasoning and answer. Send
  `{"response_id": "resp_..."}` or `{"session_id": "..."}`. To target a request before you have
  its response ID, create it with an `x-client-request-id` header and send that value as
  `request_id`.
- `GET /props` also includes Basalt's native `/props`.

### `ninfer`

- Upstream: `http://127.0.0.1:8080/v1`
- Media: images and video.

## Security

- Without an API key, the bridge only accepts direct local requests: a loopback peer and `Host`, no
  proxy forwarding headers, and no browser `Origin`. `--allow-unauthenticated` lifts this and
  accepts any client. With a key, every route requires it, including `/health`.
- **Set a key before exposing the bridge through any proxy or tunnel**, including a funnel to
  loopback. A proxy that strips forwarding headers is indistinguishable from a local client.
- The key protects one shared cache. There is no per-user isolation or rate limiting, so put an
  exposed bridge behind a proxy that provides them.
- Remote, proxied, and browser clients must send media inline as `data:` URLs, even with
  `--allow-unauthenticated`. Only enable
  `--allow-remote-media-urls` once the upstream restricts which URLs it will fetch (e.g. Basalt
  `--image-url-host`); the bridge does not check DNS or redirects.
- Upstream requests always carry `X-Forwarded-For`, so a backend such as Basalt applies its
  remote-client policy even to local bridge clients.

For a browser frontend behind a funnel:

```sh
uv run chat-bridge --profile basalt --generate-api-key --cors-origin https://YOUR_FRONTEND_ORIGIN
```

The bridge prints the key at startup, and the frontend sends it as `Authorization: Bearer <key>` to
the funnel's `/v1` URL. A generated key changes on every restart; use `--api-key` or
`CHAT_BRIDGE_API_KEY` for a stable one. Don't embed the key in public JavaScript.

## API

| Endpoint | Description |
| --- | --- |
| `POST /v1/responses` | Create a response, as JSON or SSE (`stream: true`). |
| `GET`, `DELETE /v1/responses/{id}` | Fetch or delete a stored response. |
| `POST /v1/chat/completions` | Stateless pass-through to the upstream, unchanged. |
| `POST /v1/answer_now` | Basalt only; see [`basalt`](#basalt). |
| `GET /v1/models`, `GET /v1/status` | Pass-through of the upstream's endpoints. |
| `GET /props` | The bridge's profile, capabilities, and cache settings. |
| `GET /health` | Bridge liveness; does not check the upstream. |

`POST /v1/responses` supports:

- Text and media input (per profile), `instructions`, `previous_response_id`, `store`, `metadata`.
- Function tools, `tool_choice`, and parallel calls. The client runs the tools and sends back
  `function_call_output` items.
- `temperature`, `top_p`, `max_output_tokens`, `reasoning.effort`, and `text.format` (text, JSON
  object, or JSON schema).
- Raw reasoning output as `reasoning` items, from the backend's `reasoning_content`, `reasoning`, or
  `thinking` fields.
- Logprobs, via `include: ["message.output_text.logprobs"]` or `top_logprobs`.
- `backend_options`: extra native fields merged into the upstream request, e.g. `{"top_k": 40}`.
- gzip or zstd request bodies (`Content-Encoding`), on every POST route.

Unsupported fields return an error rather than being dropped. Bridge-specific details, such as
renamed tool call IDs, extra backend message fields, and full logprobs, appear under
`response.bridge`.

Behaviour to know about:

- As in the Responses API, `instructions`, tools, and sampling options apply to one request and
  are not inherited through `previous_response_id`. A chain can't switch models.
- Stored responses live only in memory. An unknown `previous_response_id` returns 404 rather than
  starting a new conversation. Run exactly one worker: each process has its own cache.
- Streams send `response.in_progress` every heartbeat interval. Upstream errors that arrive within
  the first interval keep their HTTP status and `Retry-After`; later ones end the stream with
  `response.failed`.
- A client that disconnects cancels its backend request, and the unfinished response isn't stored.
- Each chain sends a stable `x-session-id` upstream for KV-cache affinity, or reuses the client's
  own session header.

### Not implemented

- Compaction and automatic truncation. A context overflow is returned as the upstream's error.
- Background responses (`background: true`).
- Item references, and custom (free-form) or namespace tools.
- Files API and `file_id` references.
- Audio input.
- `prompt_cache_key`, `service_tier`, `user`, and `safety_identifier`. Pass native equivalents in
  `backend_options`.
- WebSocket transport, and compressed responses.
- Rate limiting, admission control, and per-user cache isolation.
- Multiple workers or replicas, which would need a shared cache.

### Not planned

- Running tools or validating tool arguments against their schemas.
- Hosted tools, encrypted reasoning, billing, or other hosted-service features.
- Durable storage of responses.
- Fetching media, extracting documents, OCR, or sampling video; the backend handles these.
- Probing backend capabilities, or retrying with unsupported fields dropped.
- Estimating token counts or logprobs that the backend doesn't report.
- Answer-now for backends other than Basalt.
- Local file paths or `file:` URLs as media.

## Development

```sh
uv sync --group dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

The tests run against mock Chat Completions backends, plus a real loopback server for streaming and
disconnect handling. No live Basalt or NInfer inference is exercised.
