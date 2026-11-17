# chat-bridge

A small adapter that serves the OpenAI Responses API on top of a Chat Completions server. This allows clients to use
the stateful api with minimal/simple model servers.

## Quick start

Requires Python 3.11+, recommended `uv` to install and run.

```sh
uv tool install .
# Serve traffic from https://chat.example.com with a given api key to a basalt server
CHAT_BRIDGE_API_KEY=fakekey chat-bridge --cors-origin 'https://chat.example.com' --profile basalt
```

## Configuration

CLI options override environment variables, which override the defaults below.

| Option | Default | Description |
| --- | --- | --- |
| `--upstream URL` | per [profile](#profiles) | Upstream Chat Completions base URL. Env: `CHAT_BRIDGE_UPSTREAM`. |
| `--profile NAME` | `generic` | Backend profile: `generic`, `basalt`, or `ninfer`. Env: `CHAT_BRIDGE_PROFILE`. |
| `--model ID` | none | Default model for requests. Env: `CHAT_BRIDGE_MODEL`. |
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
| `--generate-api-key [LENGTH]` | off | Generate print, and use an API key of `LENGTH` lowercase letters and digits (default 16) for this run.  |
| `--allow-unauthenticated` | off | Accept requests from any client without an API key.  |
| `--cors-origin ORIGIN` | none | Browser origin to allow, such as `https://chat.example.com`, or `*` for any. Repeatable. Requires an API key or `--allow-unauthenticated`. |
| `--allow-remote-media-urls` | off | Let remote clients send HTTP(S) media URLs instead of inline `data:` URLs. See [Security](#security). |
| `--media LIST` | per profile | Replace the profile's media support with a comma-separated subset of `images,video,files,tool_media`. `''` disables all media. |

`--api-key`, `--generate-api-key`, and `--allow-unauthenticated` can't be combined and they each override
`CHAT_BRIDGE_API_KEY`. To send a bearer token to the upstream, set `CHAT_BRIDGE_UPSTREAM_API_KEY`. Client
`Authorization` headers are never forwarded.

## Profiles

A profile tells the bridge which Chat Completions extensions the backend accepts. It doesn't change
what the loaded model can do: the backend must still be started with vision enabled for images, for
example. Requests that use a feature the profile doesn't support are rejected.

### `generic` (default)

- Upstream: `http://127.0.0.1:8080/v1`
- Text and function tools only.

### `basalt`

- Upstream: `http://127.0.0.1:8091/v1`
- Media: images, video, files (`input_file`, extracted by Basalt), and media in tool results.
- Enables `POST /v1/answer_now`, which asks Basalt to stop reasoning and answer. Send
  `{"response_id": "resp_..."}` or `{"session_id": "..."}`. To target a request before you have
  its response ID, create it with an `x-client-request-id` header and send that value as `request_id`.
- `GET /props` also includes Basalt's native `/props`.

### `ninfer`

- Upstream: `http://127.0.0.1:8080/v1`
- Media: images and video.

## API

| Endpoint | Description |
| --- | --- |
| `POST /v1/responses` | Create a response, as JSON or SSE (`stream: true`). |
| `GET`, `DELETE /v1/responses/{id}` | Fetch or delete a stored response. |
| `POST /v1/chat/completions` | Stateless pass-through to the upstream. |
| `GET /v1/models`, `GET /v1/status` | Pass-through of the upstream's endpoints. |
| `GET /props` | The bridge's profile, capabilities, and cache settings. |
| `GET /health` | Bridge liveness; does not check the upstream. |
| `POST /v1/answer_now` | Basalt only; see [`basalt`](#basalt). |

`POST /v1/responses` supports:

- Text and media input, `instructions`, `previous_response_id`, `store`, `metadata`.
- Function tools, `tool_choice`, and parallel calls. The client runs the tools and sends back `function_call_output` items.
- `temperature`, `top_p`, `max_output_tokens`, `reasoning.effort`, and `text.format` (text, JSON object, or JSON schema).
- Raw reasoning output as `reasoning` items, from the backend's `reasoning_content`, `reasoning`, or `thinking` fields.
- Logprobs, via `include: ["message.output_text.logprobs"]` or `top_logprobs`.
- `backend_options`: extra native fields merged into the upstream request, e.g. `{"top_k": 40}`.
- gzip or zstd request bodies (`Content-Encoding`), on every POST route.

Bridge-specific details, such as renamed tool call IDs, extra backend message fields, and full logprobs,
appear under `response.bridge`.

Behaviour to know about:

- As in the Responses API, `instructions`, tools, and sampling options apply to one request and
  are not inherited through `previous_response_id`. A chain can't switch models.
- Each chain sends a stable `x-session-id` upstream for KV-cache affinity, or reuses the client's
  own session header.

## Security

- Without an API key, the bridge only accepts direct local requests: a loopback peer and `Host`, no
  proxy forwarding headers, and no browser `Origin`. `--allow-unauthenticated` lifts this and
  accepts any client. With a key, every route requires it, including `/health`.
- Remote, proxied, and browser clients must send media inline as `data:` URLs, even with
  `--allow-unauthenticated`. Only enable
  `--allow-remote-media-urls` once the upstream restricts which URLs it will fetch (e.g. Basalt
  `--image-url-host`); the bridge does not check DNS or redirects.
- Upstream requests always carry `X-Forwarded-For`, so a backend such as Basalt applies its
  remote-client policy even to local bridge clients.

### Not implemented

- Compaction and automatic truncation.
- Background responses (`background: true`).
- Audio input.
- WebSocket transport, and compressed responses.
- Durable storage of responses.

## Development

```sh
uv sync --group dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
```
