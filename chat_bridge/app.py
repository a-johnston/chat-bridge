import copy
import json
from contextlib import aclosing, asynccontextmanager

import anyio
import httpx
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from .body import json_body
from .cache import ResponseCache, Snapshot
from .config import Settings
from .errors import APIError, unsupported, upstream_error
from .output import Assembler, new_id
from .security import AccessControl, validate_media_urls
from .translate import input_messages, request_options, string, validate_tool_history
from .upstream import chat_events, parse_json, read_limited, with_heartbeats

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


def create_app(settings: Settings | None = None, upstream_client: httpx.AsyncClient | None = None):
    settings = settings or Settings()
    cache = ResponseCache(settings.cache_entries, settings.cache_bytes, settings.cache_policy)
    # Client-chosen IDs are live aliases; the upstream always receives our response ID.
    aliases = {}

    @asynccontextmanager
    async def lifespan(app):
        if upstream_client is not None:
            app.state.client = upstream_client
            yield
        else:
            async with httpx.AsyncClient(timeout=settings.timeout, trust_env=False) as client:
                app.state.client = client
                yield

    def upstream_headers(request):
        # Always mark the hop as proxied, even for a local client. Never let an upstream
        # mistake the bridge's loopback connection for direct local access. Do not trust
        # or reflect a client-supplied forwarding chain.
        headers = {
            "content-type": "application/json",
            "x-forwarded-for": request.client.host if request.client else "unknown",
        }
        if settings.upstream_api_key:
            headers["authorization"] = "Bearer " + settings.upstream_api_key
        return headers

    async def open_upstream(request, url, payload=None, headers=None, method="POST"):
        client = request.app.state.client
        built = client.build_request(
            method, url, json=payload, headers=headers or upstream_headers(request)
        )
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
            detail = json.loads(body).get("error", {})
            if not isinstance(detail, dict):
                detail = {}
        except (ValueError, AttributeError):
            detail = {}
        raise upstream_error(
            detail,
            response.status_code if 400 <= response.status_code < 600 else 502,
            fallback=f"Backend returned HTTP {response.status_code}.",
        )

    async def responses(request: Request):
        req = await json_body(request, settings.max_body_bytes)
        previous = req.get("previous_response_id")
        if previous is not None:
            string(previous, "previous_response_id", True)
        parent = cache.get(previous) if previous else None
        model = req.get("model", parent.model if parent else settings.model)
        string(model, "model", True)
        if parent and model != parent.model:
            raise APIError("Cannot change models within a stored response chain.", "model")
        stream = req.get("stream", False)
        payload = request_options(req, model, stream)
        if "input" not in req and parent is None:
            raise APIError("input is required.", "input", "missing_required_parameter")
        history = copy.deepcopy(parent.messages) if parent else []
        history.extend(input_messages(req.get("input", []), settings.caps))
        validate_tool_history(history)
        if request.state.remote_reason and not settings.allow_remote_media_urls:
            validate_media_urls(history)
        if req.get("store", True):
            cache.check_history(history)
        payload["messages"] = copy.deepcopy(history)
        # Responses instructions replace, rather than inherit from, the preceding response.
        if req.get("instructions") is not None:
            instructions = string(req["instructions"], "instructions")
            payload["messages"].insert(0, {"role": "system", "content": instructions})
        session = next(
            (request.headers[h] for h in SESSION_HEADERS if request.headers.get(h)), None
        )
        if session is None:
            session = req.get("session_id", parent.session_id if parent else new_id("flow"))
        string(session, "session_id", True)
        headers = upstream_headers(request)
        headers["x-session-id"] = session
        rid = new_id("resp")
        headers["x-client-request-id"] = rid
        alias = request.headers.get("x-client-request-id")
        if alias:
            if len(alias) > 256 or alias in aliases:
                raise APIError(
                    "x-client-request-id is too long or already active.",
                    code="invalid_client_request_id",
                )
            aliases[alias] = rid
        used_ids = {c["id"] for m in history for c in m.get("tool_calls", [])}
        assembler = Assembler(rid, model, req, reserved_call_ids=used_ids)

        def release():
            if alias and aliases.get(alias) == rid:
                del aliases[alias]

        def commit(response):
            if req.get("store", True):
                cache.put(
                    Snapshot(
                        history + [copy.deepcopy(assembler.message)], response, session, model
                    ),
                    previous,
                )

        upstream = None
        if not stream:
            try:
                upstream = await open_upstream(
                    request, settings.endpoint("chat/completions"), payload, headers
                )
                await check_upstream(upstream)
                raw = await read_limited(upstream, settings.max_upstream_bytes)
                assembler.feed(parse_json(raw), collected=True)
                response = assembler.finish()
                commit(response)
                return JSONResponse(response, headers={"x-request-id": rid})
            finally:
                release()
                if upstream is not None:
                    with anyio.CancelScope(shield=True):
                        await upstream.aclose()

        async def upstream_chunks():
            nonlocal upstream
            upstream = await open_upstream(
                request, settings.endpoint("chat/completions"), payload, headers
            )
            await check_upstream(upstream)
            content_type = upstream.headers.get("content-type", "").split(";")[0].strip()
            if content_type != "text/event-stream":
                raise APIError(
                    "Backend did not return an SSE stream.",
                    code="invalid_upstream_response",
                    status=502,
                )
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
                commit(response)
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
            finally:
                release()
                if upstream is not None:
                    with anyio.CancelScope(shield=True):
                        await upstream.aclose()

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"x-request-id": rid, "cache-control": "no-cache", "x-accel-buffering": "no"},
        )

    async def stored_response(request):
        rid = request.path_params["response_id"]
        snapshot = cache.get(rid)
        if request.method == "DELETE":
            cache.delete(rid)
            return JSONResponse({"id": rid, "object": "response.deleted", "deleted": True})
        return JSONResponse(snapshot.response)

    async def answer_now(request):
        if not settings.caps.answer_now:
            unsupported(
                "answer_now requires a supporting backend (e.g. --profile basalt).", "answer_now"
            )
        body = await json_body(request, settings.max_body_bytes)
        if body.keys() - {"request_id", "response_id", "session_id"}:
            raise APIError("Expected request_id, response_id, or session_id.")
        rid = body.get("response_id", body.get("request_id"))
        headers = upstream_headers(request)
        if rid is not None:
            string(rid, "request_id", True)
            payload = {"request_id": aliases.get(rid, rid)}
        else:
            session = next(
                (request.headers[h] for h in SESSION_HEADERS if request.headers.get(h)),
                body.get("session_id"),
            )
            payload = {"session_id": string(session, "session_id", True)}
        response = await open_upstream(request, settings.endpoint("answer_now"), payload, headers)
        try:
            await check_upstream(response)
            result = parse_json(await read_limited(response, settings.max_upstream_bytes))
            if not isinstance(result, dict):
                raise APIError(
                    "Invalid backend answer_now response.",
                    code="invalid_upstream_response",
                    status=502,
                )
            if rid is not None:
                result["upstream_request_id"] = result.get("request_id")
                result["request_id"] = aliases.get(rid, rid)
            return JSONResponse(result)
        finally:
            await response.aclose()

    async def models(request):
        response = await open_upstream(request, settings.endpoint("models"), method="GET")
        try:
            await check_upstream(response)
            return JSONResponse(
                parse_json(await read_limited(response, settings.max_upstream_bytes))
            )
        finally:
            await response.aclose()

    async def props(request):
        caps = settings.caps
        native = {}
        if settings.profile == "basalt":
            response = await open_upstream(request, settings.root_endpoint("props"), method="GET")
            try:
                await check_upstream(response)
                native = parse_json(await read_limited(response, settings.max_upstream_bytes))
                if not isinstance(native, dict):
                    raise APIError(
                        "Invalid backend props response.",
                        code="invalid_upstream_response",
                        status=502,
                    )
            finally:
                await response.aclose()
            if isinstance(native.get("basalt"), dict):
                enabled = {"compressed_requests", "logprobs"}
                enabled.update(
                    k
                    for k, flag in (
                        ("answer_now", caps.answer_now),
                        ("documents", caps.files),
                        ("video", caps.video),
                    )
                    if flag
                )
                native["basalt"]["capabilities"] = [
                    c for c in native["basalt"].get("capabilities", []) if c in enabled
                ]
        return JSONResponse(
            {
                **native,
                "bridge": {
                    "version": "0.1.0",
                    "profile": settings.profile,
                    "capabilities": [
                        "previous_response_id",
                        "compressed_requests",
                        "tools",
                        "reasoning",
                        *[
                            k
                            for k in ("images", "video", "files", "tool_media", "answer_now")
                            if getattr(caps, k)
                        ],
                    ],
                    "content_encodings": ["identity", "gzip", "zstd"],
                    "cache": {
                        "policy": settings.cache_policy,
                        "max_entries": settings.cache_entries,
                        "max_bytes": settings.cache_bytes,
                    },
                },
            }
        )

    async def health(request):
        return JSONResponse({"status": "ok"})

    async def api_error(request, error):
        headers = {}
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
                expose_headers=["X-Request-Id", "Accept-Encoding"],
            ),
            Middleware(AccessControl, api_key=settings.api_key),
        ],
        exception_handlers={APIError: api_error, httpx.HTTPError: transport_error},
    )
    app.state.cache = cache
    return app
