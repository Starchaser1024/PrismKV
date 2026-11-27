"""Session-Aware Prewarm & Lifecycle Proxy for Multi-Turn LLM Agents.

Sits cleanly in front of `vllm serve` (OpenAI-compatible `/v1/chat/completions`), providing:
  1. Zero-overhead HTTP / SSE streaming forwarding via persistent `httpx.AsyncClient`.
  2. Automatic Agent Tool-Call Detection: inspects response chunks / payloads for `tool_calls`
     (`finish_reason == "tool_calls"` or tool call deltas) to mark the session `TOOL_WAITING`
     and notify the connector sideband IPC socket to demote idle DRAM slabs to NVMe.
  3. Proactive Prewarm API (`POST /v1/kv/prewarm`): invoked by Agent sandboxes right before
     or upon tool completion so NVMe-spilled blocks promote into Pinned DRAM *before* the next
     turn's LLM prompt arrives.
  4. Prometheus `/metrics` & JSON `/v1/kv/stats` telemetry endpoints.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from prismkv.metrics import PrismKVMetrics


@dataclass
class SessionRecord:
    session_id: str
    state: str = "ACTIVE"  # ACTIVE | TOOL_WAITING | PREWARMING
    turns: int = 0
    tool_pauses: int = 0
    prewarms: int = 0
    last_updated_ts: float = field(default_factory=time.time)


class SidebandIPCClient:
    """Non-blocking Unix Domain Socket / TCP JSON-RPC client to notify Worker/Scheduler store."""

    def __init__(self, ipc_path: str | None = None):
        self.ipc_path = ipc_path

    async def send_command(self, action: str, session_id: str) -> dict[str, object]:
        if not self.ipc_path:
            return {"ok": False, "reason": "no_ipc_configured"}
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(self.ipc_path),
                timeout=0.5,
            )
            payload = json.dumps({"action": action, "session_id": session_id}).encode("utf-8") + b"\n"
            writer.write(payload)
            await writer.drain()
            raw = await asyncio.wait_for(reader.readline(), timeout=1.0)
            writer.close()
            await writer.wait_closed()
            return json.loads(raw.decode("utf-8")) if raw else {"ok": True}
        except (OSError, ValueError, TimeoutError) as exc:  # pragma: no cover
            return {"ok": False, "error": str(exc)}


def create_proxy_app(
    upstream_base_url: str = "http://127.0.0.1:8000",
    ipc_socket_path: str | None = "/tmp/prismkv_sideband.sock",
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    metrics = PrismKVMetrics()
    ipc = SidebandIPCClient(ipc_socket_path)
    sessions: dict[str, SessionRecord] = {}
    http_client: httpx.AsyncClient | None = None

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        nonlocal http_client
        http_client = httpx.AsyncClient(
            base_url=upstream_base_url.rstrip("/"),
            transport=transport,
            timeout=httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=60.0),
            limits=httpx.Limits(max_connections=512, max_keepalive_connections=128),
        )
        try:
            yield
        finally:
            if http_client is not None:
                await http_client.aclose()
                http_client = None

    app = FastAPI(title="PrismKV Session-Aware Gateway", version="0.1.0", lifespan=_lifespan)

    def _get_or_create_session(sid: str) -> SessionRecord:
        rec = sessions.get(sid)
        if rec is None:
            rec = SessionRecord(session_id=sid)
            sessions[sid] = rec
        rec.last_updated_ts = time.time()
        return rec

    @app.post("/v1/kv/prewarm")
    async def prewarm_session(request: Request) -> JSONResponse:
        body = await request.json()
        sid = str(body.get("session_id") or request.headers.get("x-session-id") or "").strip()
        if not sid:
            return JSONResponse({"error": "session_id required"}, status_code=400)

        rec = _get_or_create_session(sid)
        rec.state = "PREWARMING"
        rec.prewarms += 1
        metrics.session_events_total.labels(event="prewarm").inc()
        ipc_res = await ipc.send_command("prewarm", sid)
        return JSONResponse(
            {
                "session_id": sid,
                "state": rec.state,
                "prewarms": rec.prewarms,
                "sideband": ipc_res,
            }
        )

    @app.post("/v1/kv/tool_wait")
    async def mark_tool_wait(request: Request) -> JSONResponse:
        body = await request.json()
        sid = str(body.get("session_id") or request.headers.get("x-session-id") or "").strip()
        if not sid:
            return JSONResponse({"error": "session_id required"}, status_code=400)

        rec = _get_or_create_session(sid)
        rec.state = "TOOL_WAITING"
        rec.tool_pauses += 1
        metrics.session_events_total.labels(event="tool_wait").inc()
        ipc_res = await ipc.send_command("tool_wait", sid)
        return JSONResponse(
            {
                "session_id": sid,
                "state": rec.state,
                "tool_pauses": rec.tool_pauses,
                "sideband": ipc_res,
            }
        )

    @app.get("/v1/kv/stats")
    async def kv_stats() -> JSONResponse:
        ipc_res = await ipc.send_command("stats", "")
        return JSONResponse(
            {
                "tracked_sessions": len(sessions),
                "sessions_by_state": {
                    st: sum(1 for r in sessions.values() if r.state == st)
                    for st in ("ACTIVE", "TOOL_WAITING", "PREWARMING")
                },
                "connector": ipc_res,
            }
        )

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        return Response(
            content=metrics.render_prometheus_text(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.api_route("/v1/{path:path}", methods=["GET", "POST"])
    async def forward_v1(path: str, request: Request) -> Response:
        assert http_client is not None
        sid = request.headers.get("x-session-id", "").strip()
        raw_body = await request.body()

        is_stream = False
        if raw_body and request.method == "POST":
            try:
                parsed = json.loads(raw_body)
                if isinstance(parsed, dict):
                    is_stream = bool(parsed.get("stream", False))
                    if not sid and isinstance(parsed.get("user"), str):
                        sid = parsed["user"].strip()
                    if sid and path == "chat/completions":
                        kv_tp = parsed.get("kv_transfer_params")
                        if not isinstance(kv_tp, dict):
                            kv_tp = {}
                        kv_tp.setdefault("session_id", sid)
                        parsed["kv_transfer_params"] = kv_tp
                        raw_body = json.dumps(parsed).encode()
            except (json.JSONDecodeError, TypeError, ValueError):
                is_stream = False

        if sid:
            rec = _get_or_create_session(sid)
            rec.state = "ACTIVE"
            rec.turns += 1
            metrics.session_events_total.labels(event="turn_start").inc()
            await ipc.send_command("register_active", sid)

        fwd_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in ("host", "content-length")
        }
        if sid:
            fwd_headers["x-session-id"] = sid

        if is_stream:
            req = http_client.build_request(
                request.method,
                f"/v1/{path}",
                headers=fwd_headers,
                content=raw_body,
                params=request.query_params,
            )
            upstream_resp = await http_client.send(req, stream=True)

            async def _sse_generator() -> AsyncIterator[bytes]:
                saw_tool_call = False
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        if b'"tool_calls"' in chunk:
                            saw_tool_call = True
                        yield chunk
                finally:
                    await upstream_resp.aclose()
                    if sid and saw_tool_call:
                        srec = _get_or_create_session(sid)
                        srec.state = "TOOL_WAITING"
                        srec.tool_pauses += 1
                        metrics.session_events_total.labels(event="tool_wait_auto").inc()
                        await ipc.send_command("tool_wait", sid)

            return StreamingResponse(
                _sse_generator(),
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "text/event-stream"),
            )

        resp = await http_client.request(
            request.method,
            f"/v1/{path}",
            headers=fwd_headers,
            content=raw_body,
            params=request.query_params,
        )
        if sid and b'"tool_calls"' in resp.content:
            srec = _get_or_create_session(sid)
            srec.state = "TOOL_WAITING"
            srec.tool_pauses += 1
            metrics.session_events_total.labels(event="tool_wait_auto").inc()
            await ipc.send_command("tool_wait", sid)

        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "application/json"),
        )

    return app
