"""Unit tests for Session-Aware Prewarm Proxy & Sideband IPC."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from prismkv.proxy import create_proxy_app


@pytest.mark.asyncio
async def test_proxy_tool_call_detection_and_prewarm_ipc() -> None:
    received_ipc: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory() as tmpd:
        sock_path = os.path.join(tmpd, "sideband.sock")

        async def _handle_ipc(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            line = await reader.readline()
            if line:
                cmd = json.loads(line.decode("utf-8"))
                received_ipc.append(cmd)
                writer.write(json.dumps({"ok": True, "echo": cmd["action"]}).encode("utf-8") + b"\n")
                await writer.drain()
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_unix_server(_handle_ipc, path=sock_path)

        # Mock upstream vLLM OpenAI endpoint
        upstream = FastAPI()

        @upstream.post("/v1/chat/completions")
        async def _mock_chat(req: Request) -> JSONResponse:
            body = await req.json()
            return JSONResponse(
                {
                    "id": "chatcmpl-1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_sql_1",
                                        "type": "function",
                                        "function": {"name": "run_sql", "arguments": "{}"},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "echo_messages": len(body.get("messages", [])),
                }
            )

        proxy = create_proxy_app(
            upstream_base_url="http://mock-vllm",
            ipc_socket_path=sock_path,
            transport=httpx.ASGITransport(app=upstream),
        )

        async with server, proxy.router.lifespan_context(proxy):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=proxy),
                base_url="http://prismkv-proxy",
            ) as client:
                r1 = await client.post(
                    "/v1/chat/completions",
                    headers={"X-Session-ID": "agent-sess-42"},
                    json={"model": "Qwen3-4B", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r1.status_code == 200
                assert r1.json()["choices"][0]["finish_reason"] == "tool_calls"

                st1 = await client.get("/v1/kv/stats")
                assert st1.json()["sessions_by_state"]["TOOL_WAITING"] == 1

                # Now trigger prewarm right before tool completes
                r_pre = await client.post("/v1/kv/prewarm", json={"session_id": "agent-sess-42"})
                assert r_pre.status_code == 200
                assert r_pre.json()["state"] == "PREWARMING"
                assert r_pre.json()["sideband"]["ok"] is True

                m_resp = await client.get("/metrics")
                assert m_resp.status_code == 200
                assert "prismkv_session_events_total" in m_resp.text

            actions = [str(item["action"]) for item in received_ipc]
            assert "register_active" in actions
            assert "tool_wait" in actions
            assert "prewarm" in actions
