# chat-bridge

A small adapter that serves the stateful OpenAI Responses API on top of a stateless Chat Completions server. Stateless API calls are passed through.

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
| `--cache-branches N` | `256` | Maximum number of stored conversation branches. See [stored responses](#stored-responses). |
| `--cache-mib N` | `256` | Cache budget, in MiB of serialized messages and responses. Shared history counts once. |
| `--max-payload-mib N` | `256` | Request size limit, applied to both compressed and decompressed bytes. Matches Basalt's default, so a client that lost its chain can resend the whole history. |
| `--max-upstream-mib N` | `256` | Size limit for one backend response or an entire backend stream. |
| `--timeout SECONDS` | `600` | Upstream timeout per connect/read/write operation, not per generation. |
| `--heartbeat-interval SECONDS` | `15` | Interval between `response.in_progress` keep-alives on Responses streams. |
| `--api-key KEY` | none | Bridge API key that clients must send as a bearer token. Env: `CHAT_BRIDGE_API_KEY`. |
| `--generate-api-key [LENGTH]` | off | Generate, print, and use an API key of `LENGTH` lowercase letters and digits (default 16) for this run. |
| `--keystore` | off | Require [managed keys](#managed-guest-keys) from a local SQLite database. |
| `--keystore-path PATH` | env | Keystore that `--keystore` reads, implying it. Env: `CHAT_BRIDGE_KEYSTORE`, then `~/.local/state/chat-bridge/keys.db`. |
| `--allow-unauthenticated` | off | Accept requests from any client without an API key.  |
| `--cors-origin ORIGIN` | none | Browser origin to allow, such as `https://chat.example.com`, or `*` for any. Repeatable. Requires an API key or `--allow-unauthenticated`. |
| `--allow-remote-media-urls` | off | Let remote clients send HTTP(S) media URLs instead of inline `data:` URLs. See [Security](#security). |
| `--media LIST` | all | Accept only these media kinds, a comma-separated subset of `images,video,files`. `''` disables all media. |

`--api-key`, `--generate-api-key`, `--keystore`, and `--allow-unauthenticated` are mutually exclusive, as is `--keystore-path` with any of them. Each overrides the environment's choice of authentication mode. Without one of those CLI options, `CHAT_BRIDGE_KEYSTORE` takes precedence over `CHAT_BRIDGE_API_KEY`. To send a bearer token to the upstream, set `CHAT_BRIDGE_UPSTREAM_API_KEY`. Client `Authorization` headers are never forwarded.

## Managed guest keys

The `keys` CLI works whether or not the bridge is running. It defaults to `~/.local/state/chat-bridge/keys.db` and respects `$XDG_STATE_HOME`. Use `CHAT_BRIDGE_KEYSTORE` to select a different path for both the CLI and the server, or name it explicitly with `chat-bridge keys --keystore PATH …` and `chat-bridge --keystore-path PATH`.

```sh
# Serve with managed keys from the default store; --keystore-path PATH names another one.
chat-bridge --keystore

# --ttl is required and supports s, m, h, and d up to 365d.
chat-bridge keys add --ttl 24h --label 'guest'
chat-bridge keys list

# Revoking a key cancels any in-progress connections
chat-bridge keys revoke ID/label
chat-bridge keys revoke 'guest-*'  # Supports glob matching *, ?, [..]
chat-bridge keys revoke -y 'guest-202[56]'  # -y or --yes to skip confirmation
```

## Profiles

A profile tells the bridge which Chat Completions extensions the backend accepts, and so how to translate requests for it. The bridge forwards images, video, and files to every backend as inline `data:` URLs (or HTTP(S) URLs, see [Security](#security)), and the backend rejects what its model can't take. Use `--media` to refuse some kinds at the bridge instead.

Standard Chat Completions tool messages hold only text. Unless the profile supports media in tool results, the bridge moves any media from a batch of tool results into one user message right after the results, labelled with each tool call ID, and leaves a note in each tool message.

### `generic` (default)

- Upstream: `http://127.0.0.1:8080/v1`
- Media in tool results moves into a user message.

### `basalt`

- Upstream: `http://127.0.0.1:8091/v1`
- Media in tool results stays in the tool message. Basalt also extracts `input_file` documents.
- Enables `POST /v1/answer_now`, which asks Basalt to stop reasoning and answer. Send
  `{"response_id": "resp_..."}` or `{"session_id": "..."}`. To target a request before you have
  its response ID, create it with an `x-client-request-id` header and send that value as `request_id`.
- `GET /props` also includes Basalt's native `/props`.

### `ninfer`

- Upstream: `http://127.0.0.1:8080/v1`
- Currently the same as `generic`.

## API

| Endpoint | Description |
| --- | --- |
| `POST /v1/responses` | Create a response, as JSON or SSE (`stream: true`). |
| `GET`, `DELETE /v1/responses/{id}` | Fetch or delete a stored response. |
| `POST /v1/chat/completions` | Stateless pass-through to the upstream. |
| `GET /v1/models`, `GET /v1/status` | Pass-through of the upstream's endpoints. |
| `GET /props` | The bridge's profile, accepted media, tool media placement, and cache settings. |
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

### Stored responses

Stored responses form a tree. Each one keeps only the messages it adds to the response it
continues, so continuing, regenerating, or editing from any stored response shares the earlier
history, and every stored response stays available while a later one still needs it.

When the cache reaches `--cache-branches` or `--cache-mib`, the bridge evicts the least recently
used branch tip, one response at a time, until it fits. Using a response also counts as using
everything it continues. Over the branch limit, a stale branch is evicted back to where it joins
another; over the byte limit, eviction stops as soon as the cache fits. Deleting a response that
others continue from makes it unavailable but keeps its messages for them.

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

## Embedding with an upstream router

`create_app(settings, *, router=...)` accepts a `chat_bridge.routing.Router`. The CLI uses a `StaticRouter` around one HTTP handler; it doesn't load plugins or manage backend processes. An embedding application can instead supply three operations, and optionally a fourth:

- `list_models(fetch)` returns the OpenAI model-list object. It can return a local catalog without starting a backend, or `await fetch(target, url)` for a bounded, authenticated upstream GET.
- `acquire(public_model)` is an async context manager. Yield a handler such as `http_upstream("basalt", base_url, model=native_id)` or `http_upstream("generic", base_url)`. Responses options are checked before `acquire`, so an invalid request doesn't start or switch a backend; the lease covers message translation and the entire response stream. The bridge uses the public ID in replies and stored chains. Static Chat Completions remain a pass-through when no alias is configured.
- `inspect()` pins the same active handler instance, or yields `None`. It must not activate a backend. `/props`, `/v1/status`, and `/v1/answer_now` use it. When idle, status is `idle` and props has no profile. With an injected router, interrupts require a matching live Responses request on that handler.
- `reasoning(public_model)` returns a `chat_bridge.routing.Reasoning(levels, default)`, or `None` to forward the client's effort unchanged (the `StaticRouter` behaviour). `levels` maps each effort name to the native Chat Completions fields it adds to the request, such as `{"chat_template_kwargs": {"enable_thinking": true}}`. The bridge replaces `reasoning.effort` and `reasoning_effort` with the requested level's fields, or the default level's when the request names none, and reports the level in the response's `reasoning`. It is called before `acquire`: an effort outside `levels` is a 400. Levels cannot set fields the bridge manages or translates, other than `reasoning_effort`. `backend_options`, and on Chat Completions the request's own fields, can add to a level's objects but not change its fields.

The host owns router startup and shutdown. Put upstream credentials on individual handlers; bridge authentication, media policy, cache and byte limits still come from `Settings`. Serve one worker and use `proxy_headers=False` with uvicorn, as in the CLI.

## Development

```sh
uv sync --group dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## License

Licensed under the [Apache License 2.0](LICENSE).
