import asyncio
import copy
import hashlib
import json
import logging
from contextlib import aclosing, asynccontextmanager

import anyio
import httpx
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .body import json_body
from .cache import Node, ResponseCache
from .config import MEDIA_KINDS, Settings
from .encoding import chat_payload, extended_size, json_bytes
from .errors import APIError, unsupported, upstream_error
from .managed_auth import ManagedKeys
from .output import Assembler, new_id
from .routing import Router, StaticRouter, http_upstream
from .security import AccessControl, validate_media_urls
from .translate import (
    effort_fields,
    input_messages,
    merge_fields,
    request_options,
    requested_effort,
    string,
    validate_tool_history,
)
from .upstream import (
    chat_events,
    client_disconnected,
    parse_json,
    read_limited,
    unless_disconnected,
    wait_for_headers,
    with_heartbeats,
)

logger = logging.getLogger("uvicorn.error")

SESSION_HEADERS = (
    "x-llm-flow-id",
    "x-claude-code-session-id",
    "x-session-id",
    "x-session-affinity",
)


def sse(event):
    return (
        "event: "
        + event["type"]
        + "\ndata: "
        + json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        + "\n\n"
    ).encode()


class UpstreamStream(StreamingResponse):
    """Own resources even if cancellation strikes while sending headers or a chunk."""

    def __init__(self, content, *, cleanup, **kwargs):
        super().__init__(content, **kwargs)
        self.cleanup = cleanup

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    await self.cleanup()


def peer_scoped(peer, value):
    if peer is None:
        return value
    return "bridge-" + hashlib.sha256(peer + value.encode()).hexdigest()


def create_app(
    settings: Settings | None = None,
    upstream_client: httpx.AsyncClient | None = None,
    *,
    router: Router | None = None,
):
    settings = settings or Settings()
    static = router is None
    if router is None:
        router = StaticRouter(
            http_upstream(
                settings.profile, settings.upstream_url, api_key=settings.upstream_api_key
            )
        )
    cache = ResponseCache(settings.cache_branches, settings.cache_bytes)
    managed_keys = ManagedKeys(settings.keystore) if settings.keystore is not None else None
    # Client-chosen IDs are peer-local aliases; upstream always receives our response ID.
    aliases = {}
    live = {}

    async def check_upstream_reachability(client):
        if not static:
            return
        headers = {"x-forwarded-for": "unknown"}
        if settings.upstream_api_key:
            headers["authorization"] = "Bearer " + settings.upstream_api_key
        # Read headers only: a slow or oversized model list must not delay startup.
        try:
            with anyio.fail_after(5):
                async with client.stream(
                    "GET",
                    settings.endpoint("models"),
                    headers=headers,
                    timeout=min(settings.timeout, 5),
                    follow_redirects=False,
                ) as response:
                    status = response.status_code
            # Name the endpoint relative to the configured base URL. Do not log the URL or
            # its path, or exception text: these can contain credentials or tenant tokens.
            if 200 <= status < 300:
                logger.info(
                    "Upstream reachable: startup check GET <upstream>/models returned HTTP %s.",
                    status,
                )
            else:
                logger.warning(
                    "Upstream reachable, but startup check GET <upstream>/models returned "
                    "HTTP %s; check upstream configuration/authentication. Continuing startup.",
                    status,
                )
        except (httpx.HTTPError, TimeoutError) as exc:
            logger.warning(
                "Cannot reach upstream: startup check GET <upstream>/models failed (%s). "
                "Continuing startup; requests will retry the upstream.",
                type(exc).__name__,
            )

    @asynccontextmanager
    async def lifespan(app):
        poller = asyncio.create_task(managed_keys.poll()) if managed_keys is not None else None
        try:
            if upstream_client is not None:
                app.state.client = upstream_client
                await check_upstream_reachability(upstream_client)
                yield
            else:
                async with httpx.AsyncClient(timeout=settings.timeout, trust_env=False) as client:
                    app.state.client = client
                    await check_upstream_reachability(client)
                    yield
        finally:
            if poller is not None:
                poller.cancel()
                with anyio.CancelScope(shield=True):
                    await asyncio.gather(poller, return_exceptions=True)

    def upstream_headers(request, target):
        # Always mark the hop as proxied, even for a local client. Never let an upstream
        # mistake the bridge's loopback connection for direct local access. Do not trust
        # or reflect a client-supplied forwarding chain.
        headers = {
            "content-type": "application/json",
            "x-forwarded-for": request.client.host if request.client else "unknown",
        }
        if target.api_key:
            headers["authorization"] = "Bearer " + target.api_key
        return headers

    async def open_upstream(request, url, payload=None, headers=None, method="POST", content=None):
        client = request.app.state.client
        body = {"json": payload} if content is None else {"content": content}
        built = client.build_request(method, url, **body, headers=headers)
        try:
            return await client.send(built, stream=True)
        except httpx.TimeoutException:
            raise APIError("Backend timed out.", code="upstream_timeout", status=504) from None
        except httpx.HTTPError:
            raise APIError(
                "Could not reach the backend.", code="upstream_unavailable", status=502
            ) from None

    async def check_upstream(response):
        if response.is_success:
            return
        body = await read_limited(response, settings.max_upstream_bytes)
        try:
            detail = parse_json(body).get("error", {})
        except (APIError, AttributeError):
            detail = {}
        error = upstream_error(
            detail,
            response.status_code if 400 <= response.status_code < 600 else 502,
            fallback=f"Backend returned HTTP {response.status_code}.",
        )
        if "retry-after" in response.headers:
            error.headers["retry-after"] = response.headers["retry-after"]
        raise error

    def leased(lease, handle, consumed_request=None):
        # The ASGI call includes streaming the body, not just obtaining its headers.
        async def send_response(scope, receive, send):
            async def run(watcher=None):
                async with lease as target:
                    if watcher is not None:
                        watcher.cancel()
                        await asyncio.gather(watcher, return_exceptions=True)
                    response = await handle(target)
                    await response(scope, receive, send)

            if static or consumed_request is None:
                return await run()
            with anyio.CancelScope() as loading:

                async def watch():
                    await client_disconnected(consumed_request)
                    loading.cancel()

                watcher = asyncio.create_task(watch())
                try:
                    await run(watcher)
                finally:
                    watcher.cancel()
                    with anyio.CancelScope(shield=True):
                        await asyncio.gather(watcher, return_exceptions=True)
            if loading.cancel_called:
                raise APIError("Client disconnected during model selection.", status=499)

        return send_response

    def model_reasoning(model):
        lookup = getattr(router, "reasoning", None)
        return lookup(model) if lookup is not None else None

    async def chat_completions(request: Request):
        # No Responses translation, model fallback, or cache access. A router's reasoning
        # levels replace reasoning_effort before acquire, so a bad effort never starts a backend.
        payload = await json_body(request, settings.max_body_bytes)
        if request.state.remote_reason and not settings.allow_remote_media_urls:
            messages = payload.get("messages", [])
            if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
                raise APIError("messages must be an array of objects.", "messages")
            for message in messages:
                content = message.get("content")
                if isinstance(content, list) and any(not isinstance(p, dict) for p in content):
                    raise APIError("Message content parts must be objects.", "messages")
            validate_media_urls(messages)
        model = payload.get("model")
        if (reasoning := model_reasoning(model)) is not None:
            effort = payload.pop("reasoning_effort", None)
            if effort is not None:
                string(effort, "reasoning_effort", True)
            native, _ = effort_fields(reasoning, model, effort, "reasoning_effort")
            merge_fields(payload, native, "", "This field is set by reasoning_effort; remove it.")
        return leased(
            router.acquire(model), lambda target: forward_chat(request, payload, target), request
        )

    async def forward_chat(request, payload, target):
        public_model = payload.get("model")
        aliased = target.model is not None and public_model != target.model
        if aliased:
            payload["model"] = target.model

        def public_reply(value):
            if isinstance(value, dict) and "model" in value:
                value["model"] = public_model
            return json_bytes(value)

        headers = upstream_headers(request, target)
        peer = request.state.peer_id
        for name in (*SESSION_HEADERS, "x-client-request-id"):
            if name in request.headers:
                value = request.headers[name]
                headers[name] = peer_scoped(peer, value) if value else value
        if peer is not None and isinstance(payload.get("session_id"), str):
            payload["session_id"] = peer_scoped(peer, payload["session_id"])
        body = await anyio.to_thread.run_sync(json_bytes, payload)
        upstream = None

        async def forward():
            # The complete body, or None once SSE headers arrive: the stream is relayed below,
            # where StreamingResponse itself stops on disconnect.
            nonlocal upstream
            upstream = await open_upstream(
                request, target.endpoint("chat/completions"), headers=headers, content=body
            )
            content_type = upstream.headers.get("content-type", "").split(";")[0].strip()
            if content_type == "text/event-stream":
                return None
            try:
                return await read_limited(upstream, settings.max_upstream_bytes)
            finally:
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()

        try:
            data = await unless_disconnected(request, forward())
        except BaseException:
            # Covers an SSE response that opened just as this handler was cancelled.
            if upstream is not None:
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
            raise
        # httpx decodes content encodings; do not forward stale length/encoding headers.
        response_headers = {
            name: upstream.headers[name]
            for name in ("content-type", "x-request-id", "retry-after")
            if name in upstream.headers
        }
        if data is not None:
            if aliased and upstream.is_success:
                data = await anyio.to_thread.run_sync(lambda: public_reply(parse_json(data)))
            return Response(data, status_code=upstream.status_code, headers=response_headers)
        # As for Responses SSE: keep caches and reverse proxies (e.g. nginx) from buffering.
        response_headers.update({"cache-control": "no-cache", "x-accel-buffering": "no"})

        async def chunks():
            if aliased and upstream.is_success:
                async for event in chat_events(upstream, settings.max_upstream_bytes):
                    yield b"data: " + public_reply(event) + b"\n\n"
                yield b"data: [DONE]\n\n"
                return
            size = 0
            async for chunk in upstream.aiter_bytes():
                size += len(chunk)
                if size > settings.max_upstream_bytes:
                    raise APIError("Backend stream exceeds the byte limit.", status=502)
                yield chunk

        return UpstreamStream(
            chunks(),
            status_code=upstream.status_code,
            headers=response_headers,
            cleanup=upstream.aclose,
        )

    async def responses(request: Request):
        req = await json_body(request, settings.max_body_bytes)
        previous = req.get("previous_response_id")
        if previous is not None:
            string(previous, "previous_response_id", True)
        parent = cache.get(previous, request.state.peer_id) if previous else None
        model = req.get("model", parent.model if parent else settings.model)
        string(model, "model", True)
        if parent and model != parent.model:
            raise APIError("Cannot change models within a stored response chain.", "model")
        # Validate the options before acquire: a bad request must not start or switch a backend.
        native = None
        if (reasoning := model_reasoning(model)) is not None:
            native, level = effort_fields(
                reasoning, model, requested_effort(req), "reasoning.effort"
            )
            req = {**req, "reasoning": {"effort": level}}  # the response reports the level used
        payload = request_options(req, model, req.get("stream", False), native)
        if "input" not in req and parent is None:
            raise APIError("input is required.", "input", "missing_required_parameter")
        return leased(
            router.acquire(model),
            lambda target: respond(request, req, parent, model, target, payload),
            request,
        )

    async def respond(request, req, parent, model, target, payload):
        stream = req.get("stream", False)
        payload["model"] = target.model or model
        # A new list over shared message dicts: nothing below mutates a message, only the list.
        history = parent.history() if parent else []
        prefix = len(history)
        history.extend(
            input_messages(req.get("input", []), tool_media=target.tool_media, media=settings.media)
        )
        validate_tool_history(history)
        if request.state.remote_reason and not settings.allow_remote_media_urls:
            validate_media_urls(history)
        # Responses instructions replace, rather than inherit from, the preceding response.
        instructions = req.get("instructions")
        if instructions is not None:
            string(instructions, "instructions")
        session = next(
            (request.headers[h] for h in SESSION_HEADERS if request.headers.get(h)), None
        )
        if session is None:
            session = req.get("session_id", parent.session_id if parent else new_id("flow"))
        string(session, "session_id", True)
        # Reuse the exact UTF-8 history byte count from the wire encoding for both cache
        # checks. In particular, never make httpx encode this large object a second time.
        body, history_size = await anyio.to_thread.run_sync(
            chat_payload, payload, history, instructions
        )
        if req.get("store", True):
            cache.check_fits(parent, history_size)
        peer = request.state.peer_id
        headers = upstream_headers(request, target)
        headers["x-session-id"] = peer_scoped(peer, session)
        rid = new_id("resp")
        headers["x-client-request-id"] = rid
        alias = request.headers.get("x-client-request-id")
        alias_key = (peer, alias)
        if alias:
            if len(alias) > 256 or alias_key in aliases:
                raise APIError(
                    "x-client-request-id is too long or already active.",
                    code="invalid_client_request_id",
                )
            aliases[alias_key] = rid
        used_ids = {c["id"] for m in history for c in m.get("tool_calls", [])}
        assembler = Assembler(rid, model, req, reserved_call_ids=used_ids)

        live[rid] = (peer, session, target)

        def release():
            live.pop(rid, None)
            if alias and aliases.get(alias_key) == rid:
                del aliases[alias_key]

        def encode_result(response):
            data = json_bytes(response)
            if not req.get("store", True):
                return data, None
            message = copy.deepcopy(assembler.message)
            history_bytes = extended_size(history_size, len(history), len(json_bytes(message)))
            # Tool result reordering never reaches into the parent's messages, which end with
            # an assistant turn, so the new messages are exactly those after the prefix.
            node = Node.create(
                parent,
                response,
                history[prefix:] + [message],
                session,
                model,
                history_bytes=history_bytes,
                response_bytes=len(data),
                owner=peer,
            )
            return data, node

        async def commit(response):
            if stream and not req.get("store", True):
                return None
            data, node = await anyio.to_thread.run_sync(encode_result, response)
            await anyio.lowlevel.checkpoint_if_cancelled()
            if node is not None:
                # No await during mutation/eviction: a cancelled preparation never evicts.
                try:
                    cache.put(node)
                except APIError as error:
                    if error.code != "cache_entry_too_large":
                        raise
                    # check_fits could not count the reply before inference. The reply exists
                    # now: return it unstored rather than fail it, and the client's next request
                    # resends the full history. put changes nothing when it refuses.
                    logger.warning("Response %s not stored: over the cache byte budget.", rid)
                    response["store"] = False
                    data = json_bytes(response)
            return data

        upstream = None
        handshake = None

        async def cleanup():
            release()
            with anyio.CancelScope(shield=True):
                if handshake is not None:
                    if not handshake.done():
                        handshake.cancel()
                    await asyncio.gather(handshake, return_exceptions=True)
                if upstream is not None:
                    await upstream.aclose()

        if not stream:

            async def complete():
                nonlocal upstream
                upstream = await open_upstream(
                    request, target.endpoint("chat/completions"), headers=headers, content=body
                )
                await check_upstream(upstream)
                return await read_limited(upstream, settings.max_upstream_bytes)

            try:
                raw = await unless_disconnected(request, complete())
                assembler.feed(parse_json(raw), collected=True)
                response = assembler.finish()
                data = await commit(response)
                return Response(data, media_type="application/json", headers={"x-request-id": rid})
            finally:
                await cleanup()

        async def prepare_upstream():
            nonlocal upstream
            upstream = await open_upstream(
                request, target.endpoint("chat/completions"), headers=headers, content=body
            )
            await check_upstream(upstream)
            content_type = upstream.headers.get("content-type", "").split(";")[0].strip()
            if content_type != "text/event-stream":
                raise APIError(
                    "Backend did not return an SSE stream.",
                    code="invalid_upstream_response",
                    status=502,
                )

        handshake = asyncio.create_task(prepare_upstream())
        try:
            # Keep ordinary HTTP errors (and retry headers) if they arrive promptly. After
            # this bounded grace period the stream owns the pending request and its errors.
            await wait_for_headers(request, handshake, settings.heartbeat_interval)
            if handshake.done():
                handshake.result()
        except BaseException as exc:
            if isinstance(exc, APIError):
                exc.headers.setdefault("x-request-id", rid)
            await cleanup()
            raise

        async def upstream_chunks():
            await handshake
            async for chunk in chat_events(upstream, settings.max_upstream_bytes):
                yield chunk

        async def generate():
            try:
                assembler.start()
                for event in assembler.drain():
                    yield sse(event)
                async with aclosing(
                    with_heartbeats(upstream_chunks(), settings.heartbeat_interval)
                ) as chunks:
                    async for chunk in chunks:
                        if chunk is None:
                            assembler.emit("response.in_progress", response=assembler.response())
                        else:
                            assembler.feed(chunk)
                        for event in assembler.drain():
                            yield sse(event)
                response = assembler.finish()
                await commit(response)
                for event in assembler.drain():
                    yield sse(event)
                assembler.emit("response." + response["status"], response=response)
                for event in assembler.drain():
                    yield sse(event)
            except (APIError, httpx.HTTPError) as exc:
                assembler.drain()
                error = (
                    exc
                    if isinstance(exc, APIError)
                    else APIError(
                        "Backend stream failed.", code="upstream_stream_error", status=502
                    )
                )
                assembler.emit(
                    "response.failed", response=assembler.response("failed", error.body()["error"])
                )
                for event in assembler.drain():
                    yield sse(event)

        return UpstreamStream(
            generate(),
            cleanup=cleanup,
            media_type="text/event-stream",
            headers={"x-request-id": rid, "cache-control": "no-cache", "x-accel-buffering": "no"},
        )

    async def stored_response(request):
        rid = request.path_params["response_id"]
        peer = request.state.peer_id
        node = cache.get(rid, peer)
        if request.method == "DELETE":
            cache.delete(rid, peer)
            return JSONResponse({"id": rid, "object": "response.deleted", "deleted": True})
        return JSONResponse(node.response)

    async def answer_now(request):
        return leased(router.inspect(), lambda target: interrupt(request, target))

    async def interrupt(request, target):
        if target is None or target.interrupt is None:
            unsupported(
                "answer_now requires a supporting backend (e.g. --profile basalt).", "answer_now"
            )
        body = await json_body(request, settings.max_body_bytes)
        if body.keys() - {"request_id", "response_id", "session_id"}:
            raise APIError("Expected request_id, response_id, or session_id.")
        peer = request.state.peer_id
        rid = body.get("response_id", body.get("request_id"))
        if rid is not None:
            string(rid, "request_id", True)
            rid = aliases.get((peer, rid), rid)
            payload = {"request_id": rid}
            entry = live.get(rid)
            matched = entry is not None and entry[0] == peer and entry[2] is target
        else:
            session = next(
                (request.headers[h] for h in SESSION_HEADERS if request.headers.get(h)),
                body.get("session_id"),
            )
            string(session, "session_id", True)
            match = next(
                (
                    r
                    for r, (p, s, t) in reversed(live.items())
                    if p == peer and s == session and t is target
                ),
                None,
            )
            matched = match is not None
            # For managed peers target an exact owned request, not a backend-wide session.
            payload = {"request_id": match} if peer is not None else {"session_id": session}
        if (peer is not None or not static) and not matched:
            raise APIError("No matching live response on this backend.", status=404)
        result = await target.interrupt(
            lambda url, data: fetch(request, target, url, method="POST", payload=data), payload
        )
        if "request_id" in payload:
            result["upstream_request_id"] = result.get("request_id")
            result["request_id"] = payload["request_id"]
        return JSONResponse(result)

    async def status(request):
        return leased(router.inspect(), lambda target: upstream_status(request, target))

    async def upstream_status(request, target):
        if target is None:
            return JSONResponse({"status": "idle"})
        url = httpx.URL(target.endpoint("status")).copy_with(query=request.scope["query_string"])
        response = await open_upstream(
            request, url, headers=upstream_headers(request, target), method="GET"
        )
        try:
            # Preserve backend readiness/error statuses and native payloads without translation.
            data = await read_limited(response, settings.max_upstream_bytes)
            headers = {
                name: response.headers[name]
                for name in ("content-type", "retry-after", "x-request-id", "cache-control")
                if name in response.headers
            }
            return Response(data, status_code=response.status_code, headers=headers)
        finally:
            with anyio.CancelScope(shield=True):
                await response.aclose()

    async def fetch(request, target, url, *, method="GET", payload=None):
        response = await open_upstream(
            request, url, payload, headers=upstream_headers(request, target), method=method
        )
        try:
            await check_upstream(response)
            return parse_json(await read_limited(response, settings.max_upstream_bytes))
        finally:
            with anyio.CancelScope(shield=True):
                await response.aclose()

    async def models(request):
        return JSONResponse(
            await router.list_models(lambda target, url: fetch(request, target, url))
        )

    async def props(request):
        return leased(router.inspect(), lambda target: properties(request, target))

    async def properties(request, target):
        media = [k for k in MEDIA_KINDS if settings.allows(k)]
        native = (
            await target.properties(lambda url: fetch(request, target, url), settings)
            if target
            else {}
        )
        return JSONResponse(
            {
                **native,
                "bridge": {
                    "version": "0.1.0",
                    "profile": target.name if target else None,
                    "capabilities": [
                        "previous_response_id",
                        "compressed_requests",
                        "tools",
                        "reasoning",
                        # Media the bridge forwards; whether the model accepts it is the upstream's.
                        *media,
                        *(["tool_media"] if media else []),
                        *(["answer_now"] if target and target.interrupt is not None else []),
                    ],
                    "tool_media": "tool_message"
                    if target and target.tool_media
                    else "user_message",
                    "content_encodings": ["identity", "gzip", "zstd"],
                    "cache": {
                        "max_branches": settings.cache_branches,
                        "max_bytes": settings.cache_bytes,
                    },
                },
            }
        )

    async def health(request):
        return JSONResponse({"status": "ok"})

    async def api_error(request, error):
        headers = dict(error.headers)
        if error.status == 415:
            headers["accept-encoding"] = "identity, gzip, zstd"
        if error.status == 401:
            headers["www-authenticate"] = "Bearer"
        return JSONResponse(error.body(), status_code=error.status, headers=headers)

    async def transport_error(request, error):
        status = 504 if isinstance(error, httpx.TimeoutException) else 502
        return await api_error(
            request,
            APIError("Backend connection failed.", code="upstream_unavailable", status=status),
        )

    app = Starlette(
        routes=[
            Route("/health", health),
            Route("/props", props),
            Route("/v1/models", models),
            Route("/v1/status", status),
            Route("/v1/chat/completions", chat_completions, methods=["POST"]),
            Route("/v1/chat/completion", chat_completions, methods=["POST"]),
            Route("/v1/responses", responses, methods=["POST"]),
            Route("/v1/responses/{response_id}", stored_response, methods=["GET", "DELETE"]),
            Route("/v1/answer_now", answer_now, methods=["POST"]),
        ],
        lifespan=lifespan,
        middleware=[
            Middleware(
                CORSMiddleware,
                allow_origins=list(settings.cors_origins),
                allow_methods=["GET", "HEAD", "POST", "DELETE", "OPTIONS"],
                allow_headers=[
                    "Authorization",
                    "Content-Type",
                    "Content-Encoding",
                    "X-Client-Request-Id",
                    *SESSION_HEADERS,
                ],
                expose_headers=["X-Request-Id", "Accept-Encoding", "Retry-After"],
            ),
            Middleware(
                AccessControl,
                api_key=settings.api_key,
                allow_unauthenticated=settings.allow_unauthenticated,
                managed_keys=managed_keys,
            ),
        ],
        exception_handlers={APIError: api_error, httpx.HTTPError: transport_error},
    )
    app.state.cache = cache
    return app
