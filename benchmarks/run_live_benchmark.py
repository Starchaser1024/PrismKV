"""End-to-End Live `vllm serve` Multi-Turn Agent Benchmark Suite (100% Wall-Clock).

Benchmarks 4 real production configurations on identical hardware, model, and concurrency:
  1. `native_recompute`   : Native vLLM V1 (HBM Prefix Cache only -> Evict & Recompute)
  2. `vllm_simple_cpu`    : vLLM 0.34.0 Official `SimpleCPUOffloadConnector` (Uncompressed Raw BF16)
  3. `prismkv_bitplane`   : PrismKV (Sync-Free Paged `@triton.jit` Bit-Plane DRAM Tier-2)
  4. `prismkv_3tier_warm` : PrismKV Full 3-Tier (Constrained DRAM + Linux `io_uring` NVMe +
                            Session-Aware Proxy Prewarm 400ms before tool completion)

Strictly adheres to zero-interpolation live HTTP SSE measurement:
  - Measures TTFT (Time-To-First-Token) and TPOT/ITL via `time.perf_counter()` over SSE chunks.
  - Verifies Greedy Token Exact Match (`temperature=0.0`) across all turns against Native vLLM.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
from typing import Any

import httpx

from prismkv.workload import (
    AgentSessionSpec,
    build_agent_sessions,
    inject_live_assistant_reply,
)


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = (len(s) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _query_sideband(sock_path: str) -> dict[str, Any]:
    if not sock_path or not os.path.exists(sock_path):
        return {}
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
            cli.settimeout(2.0)
            cli.connect(sock_path)
            cli.sendall(b'{"action":"stats"}\n')
            raw = b""
            while not raw.endswith(b"\n"):
                chunk = cli.recv(65536)
                if not chunk:
                    break
                raw += chunk
        return json.loads(raw.decode("utf-8")) if raw else {}
    except OSError:
        return {}


async def _wait_http_ready(
    url: str,
    proc: subprocess.Popen[bytes] | None = None,
    timeout_s: float = 180.0,
) -> None:
    deadline = time.perf_counter() + timeout_s
    async with httpx.AsyncClient(timeout=3.0) as client:
        while time.perf_counter() < deadline:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(
                    f"Process exited prematurely with code {proc.returncode} while waiting for {url}"
                )
            try:
                r = await client.get(url)
                if r.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
    raise TimeoutError(f"Service at {url} did not become ready within {timeout_s}s")


async def _stream_one_chat_turn(
    client: httpx.AsyncClient,
    model_name: str,
    session_id: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    send_kv_params: bool,
) -> tuple[str, float, list[float]]:
    """Send streaming `/v1/chat/completions` and measure exact TTFT (ms) + ITLs (ms)."""
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if send_kv_params:
        payload["kv_transfer_params"] = {"session_id": session_id}

    headers = {"X-Session-ID": session_id}
    t_start = time.perf_counter()
    first_tok_ts: float | None = None
    last_tok_ts: float | None = None
    itls_ms: list[float] = []
    pieces: list[str] = []

    async with client.stream("POST", "/v1/chat/completions", json=payload, headers=headers) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content") or delta.get("reasoning_content") or ""
            if content:
                now = time.perf_counter()
                if first_tok_ts is None:
                    first_tok_ts = now
                elif last_tok_ts is not None:
                    itls_ms.append((now - last_tok_ts) * 1000.0)
                last_tok_ts = now
                pieces.append(content)

    t_end = time.perf_counter()
    ttft_ms = ((first_tok_ts if first_tok_ts is not None else t_end) - t_start) * 1000.0
    return "".join(pieces), ttft_ms, itls_ms


async def _run_workload_against_endpoint(
    base_url: str,
    model_name: str,
    sessions: list[AgentSessionSpec],
    max_inflight_llm: int,
    use_proxy_lifecycle: bool,
    send_kv_params: bool,
    prewarm_lead_s: float = 0.45,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(max_inflight_llm)
    turn_records: list[dict[str, Any]] = []
    outputs_by_key: dict[str, str] = {}

    async with httpx.AsyncClient(
        base_url=base_url,
        timeout=httpx.Timeout(connect=10.0, read=300.0, write=60.0, pool=60.0),
        limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
    ) as client:

        async def _run_session(sess: AgentSessionSpec, stagger_s: float) -> None:
            if stagger_s > 0:
                await asyncio.sleep(stagger_s)

            prev_replies: list[str] = []
            for turn in sess.turns:
                msgs = [dict(m) for m in turn.messages]
                for prev_idx, rep in enumerate(prev_replies):
                    msgs = inject_live_assistant_reply(msgs, prev_idx, rep)

                async with sem:
                    text, ttft_ms, itls_ms = await _stream_one_chat_turn(
                        client=client,
                        model_name=model_name,
                        session_id=sess.session_id,
                        messages=msgs,
                        max_tokens=turn.max_tokens,
                        send_kv_params=send_kv_params,
                    )

                prev_replies.append(text)
                outputs_by_key[f"{sess.session_id}:t{turn.turn_idx}"] = text
                turn_records.append(
                    {
                        "session_id": sess.session_id,
                        "turn_idx": turn.turn_idx,
                        "ttft_ms": ttft_ms,
                        "mean_itl_ms": statistics.mean(itls_ms) if itls_ms else 0.0,
                        "itls_ms": itls_ms,
                        "output_chars": len(text),
                    }
                )

                if turn.tool_pause_s > 0:
                    if use_proxy_lifecycle:
                        await client.post(
                            "/v1/kv/tool_wait", json={"session_id": sess.session_id}
                        )
                        wait_main = max(0.05, turn.tool_pause_s - prewarm_lead_s)
                        await asyncio.sleep(wait_main)
                        await client.post(
                            "/v1/kv/prewarm", json={"session_id": sess.session_id}
                        )
                        await asyncio.sleep(min(prewarm_lead_s, turn.tool_pause_s))
                    else:
                        await asyncio.sleep(turn.tool_pause_s)

        # Warmup single short request so Triton/CUDA graph compilation is excluded from timed run
        await _stream_one_chat_turn(
            client=client,
            model_name=model_name,
            session_id="warmup-0",
            messages=[{"role": "user", "content": "SELECT 1;"}],
            max_tokens=8,
            send_kv_params=send_kv_params,
        )

        t_wall_start = time.perf_counter()
        await asyncio.gather(
            *(_run_session(s, idx * 0.08) for idx, s in enumerate(sessions))
        )
        wall_s = time.perf_counter() - t_wall_start

    all_ttfts = [float(r["ttft_ms"]) for r in turn_records]
    resume_ttfts = [float(r["ttft_ms"]) for r in turn_records if int(r["turn_idx"]) > 0]
    cold_ttfts = [float(r["ttft_ms"]) for r in turn_records if int(r["turn_idx"]) == 0]
    all_itls = [x for r in turn_records for x in r["itls_ms"]]

    return {
        "wall_time_s": round(wall_s, 3),
        "turns_completed": len(turn_records),
        "turns_per_min": round(len(turn_records) / wall_s * 60.0, 2),
        "cold_turn0_ttft_p50_ms": round(_percentile(cold_ttfts, 50), 2),
        "resume_ttft_mean_ms": round(statistics.mean(resume_ttfts), 2) if resume_ttfts else 0.0,
        "resume_ttft_p50_ms": round(_percentile(resume_ttfts, 50), 2),
        "resume_ttft_p95_ms": round(_percentile(resume_ttfts, 95), 2),
        "resume_ttft_p99_ms": round(_percentile(resume_ttfts, 99), 2),
        "overall_ttft_p95_ms": round(_percentile(all_ttfts, 95), 2),
        "itl_p50_ms": round(_percentile(all_itls, 50), 2),
        "itl_p95_ms": round(_percentile(all_itls, 95), 2),
        "outputs_by_key": outputs_by_key,
        "turn_records": turn_records,
    }


def _spawn_logged_proc(
    cmd: list[str], log_file: str, env: dict[str, str], append: bool = False
) -> subprocess.Popen[bytes]:
    mode = "ab" if append else "wb"
    with open(log_file, mode) as lf:
        return subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )


def _write_json_sync(path: str, payload: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _terminate_proc(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=15)
    except Exception:  # noqa: BLE001
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            pass


async def run_four_arm_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    os.makedirs(args.output_dir, exist_ok=True)
    sessions = build_agent_sessions(
        num_sessions=args.num_sessions,
        turns_per_session=args.turns_per_session,
        tool_pause_s=args.tool_pause_s,
        max_tokens_per_turn=args.max_tokens,
        base_context_words=args.base_context_words,
        obs_words=args.obs_words,
    )

    venv_bin = os.path.dirname(sys.executable)
    vllm_bin = (
        os.path.join(venv_bin, "vllm")
        if os.path.exists(os.path.join(venv_bin, "vllm"))
        else (shutil.which("vllm") or "vllm")
    )
    prism_bin = (
        os.path.join(venv_bin, "prismkv")
        if os.path.exists(os.path.join(venv_bin, "prismkv"))
        else (shutil.which("prismkv") or "prismkv")
    )

    work_dir = os.path.abspath(args.work_dir)
    os.makedirs(os.path.join(work_dir, "tmp"), exist_ok=True)
    os.makedirs(os.path.join(work_dir, "nvme_pool"), exist_ok=True)

    env = os.environ.copy()
    env["TRITON_CACHE_DIR"] = os.path.join(work_dir, "triton-cache")
    env["VLLM_CACHE_ROOT"] = os.path.join(work_dir, "vllm-cache")
    env["TMPDIR"] = os.path.join(work_dir, "tmp")
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["VLLM_LOGGING_LEVEL"] = "INFO"

    sock_path = os.path.join(work_dir, "tmp", "bench_prismkv.sock")
    nvme_path = os.path.join(work_dir, "nvme_pool", "bench_tier3.bin")

    arms: list[dict[str, Any]] = [
        {
            "name": "native_recompute",
            "label": "Native vLLM V1 (HBM Only / Evict-Recompute)",
            "kv_config": None,
            "use_proxy": False,
            "send_kv_params": False,
        },
        {
            "name": "vllm_simple_cpu",
            "label": "vLLM Official SimpleCPUOffloadConnector (Raw BF16)",
            "kv_config": {
                "kv_connector": "SimpleCPUOffloadConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "cpu_bytes_to_use": int(args.cpu_bytes_gib * (1024**3)),
                },
            },
            "use_proxy": False,
            "send_kv_params": False,
        },
        {
            "name": "prismkv_bitplane_dram",
            "label": "PrismKV v0.4 (Super-Block BatchDMA + Tri-Mode BitPlane + Async Load)",
            "kv_config": {
                "kv_connector": "PrismKVConnector",
                "kv_connector_module_path": "prismkv.vllm_connector",
                "kv_role": "kv_both",
                "kv_load_failure_policy": "recompute",
                "kv_connector_extra_config": {
                    "codec": "bitplane",
                    "dram_slabs": args.dram_slabs,
                    "slab_bytes": args.slab_bytes,
                    "enable_nvme": False,
                    "sideband_sock": sock_path,
                },
            },
            "use_proxy": False,
            "send_kv_params": True,
        },
        {
            "name": "prismkv_3tier_prewarm",
            "label": "PrismKV v0.4 3-Tier (Constrained DRAM + Read-Preemptive io_uring NVMe + Prewarm Proxy)",
            "kv_config": {
                "kv_connector": "PrismKVConnector",
                "kv_connector_module_path": "prismkv.vllm_connector",
                "kv_role": "kv_both",
                "kv_load_failure_policy": "recompute",
                "kv_connector_extra_config": {
                    "codec": "bitplane",
                    "dram_slabs": args.tier3_dram_slabs,
                    "slab_bytes": args.slab_bytes,
                    "enable_nvme": True,
                    "nvme_path": nvme_path,
                    "nvme_slots": args.nvme_slots,
                    "sideband_sock": sock_path,
                },
            },
            "use_proxy": True,
            "send_kv_params": True,
        },
    ]

    if args.only_arms:
        allowed = set(args.only_arms.split(","))
        arms = [a for a in arms if a["name"] in allowed]

    results: dict[str, Any] = {}
    golden_outputs: dict[str, str] | None = None
    raw_offload_outputs: dict[str, str] | None = None

    for arm in arms:
        arm_name = arm["name"]
        print(f"\n{'=' * 78}\n[BENCH] Starting Arm: {arm['label']}\n{'=' * 78}", flush=True)

        if os.path.exists(sock_path):
            os.unlink(sock_path)
        if os.path.exists(nvme_path):
            os.unlink(nvme_path)

        vllm_cmd = [
            vllm_bin,
            "serve",
            args.model,
            "--served-model-name",
            "Qwen2.5-Coder",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.vllm_port),
            "--dtype",
            "bfloat16",
            "--gpu-memory-utilization",
            str(args.gpu_mem_util),
            "--max-model-len",
            str(args.max_model_len),
            "--num-gpu-blocks-override",
            str(args.num_gpu_blocks),
            "--max-num-seqs",
            str(args.max_num_seqs),
            "--enable-prefix-caching",
        ]
        if args.block_size > 0:
            vllm_cmd.extend(["--block-size", str(args.block_size)])
        if arm["kv_config"] is not None:
            vllm_cmd.extend(["--kv-transfer-config", json.dumps(arm["kv_config"])])

        log_file = os.path.join(args.output_dir, f"{arm_name}_vllm.log")
        vllm_proc: subprocess.Popen[bytes] | None = None
        proxy_proc: subprocess.Popen[bytes] | None = None

        try:
            vllm_proc = _spawn_logged_proc(vllm_cmd, log_file, env, append=False)
            await _wait_http_ready(
                f"http://127.0.0.1:{args.vllm_port}/health",
                proc=vllm_proc,
                timeout_s=210.0,
            )

            target_url = f"http://127.0.0.1:{args.vllm_port}"
            if arm["use_proxy"]:
                proxy_cmd = [
                    prism_bin,
                    "proxy",
                    "--upstream",
                    target_url,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(args.proxy_port),
                    "--sideband-sock",
                    sock_path,
                    "--log-level",
                    "warning",
                ]
                proxy_proc = _spawn_logged_proc(proxy_cmd, log_file, env, append=True)
                await _wait_http_ready(
                    f"http://127.0.0.1:{args.proxy_port}/metrics",
                    proc=proxy_proc,
                    timeout_s=30.0,
                )
                target_url = f"http://127.0.0.1:{args.proxy_port}"

            metrics = await _run_workload_against_endpoint(
                base_url=target_url,
                model_name="Qwen2.5-Coder",
                sessions=sessions,
                max_inflight_llm=args.max_inflight_llm,
                use_proxy_lifecycle=arm["use_proxy"],
                send_kv_params=arm["send_kv_params"],
            )

            connector_telemetry = (
                _query_sideband(sock_path) if arm_name.startswith("prismkv") else {}
            )
            metrics["connector_telemetry"] = connector_telemetry

            if golden_outputs is None:
                golden_outputs = dict(metrics["outputs_by_key"])
                metrics["exact_match_rate"] = 1.0
            else:
                matches = sum(
                    1
                    for k, v in metrics["outputs_by_key"].items()
                    if golden_outputs.get(k) == v
                )
                metrics["exact_match_rate"] = round(
                    matches / max(1, len(golden_outputs)), 4
                )

            if arm_name == "vllm_simple_cpu":
                raw_offload_outputs = dict(metrics["outputs_by_key"])
                metrics["exact_match_vs_raw_offload"] = 1.0
            elif raw_offload_outputs is not None:
                off_matches = sum(
                    1
                    for k, v in metrics["outputs_by_key"].items()
                    if raw_offload_outputs.get(k) == v
                )
                metrics["exact_match_vs_raw_offload"] = round(
                    off_matches / max(1, len(raw_offload_outputs)), 4
                )

            # Print concise live summary table row
            print(
                f"[{arm_name}] Wall={metrics['wall_time_s']}s | "
                f"Resume TTFT P50={metrics['resume_ttft_p50_ms']}ms, "
                f"P95={metrics['resume_ttft_p95_ms']}ms, "
                f"Mean={metrics['resume_ttft_mean_ms']}ms | "
                f"ITL P50={metrics['itl_p50_ms']}ms | "
                f"ExactMatch={metrics['exact_match_rate'] * 100:.1f}%",
                flush=True,
            )
            if connector_telemetry:
                print(
                    f"  -> PrismKV Telemetry: loaded_blocks={connector_telemetry.get('loaded_blocks')}, "
                    f"saved_blocks={connector_telemetry.get('saved_blocks')}, "
                    f"comp_ratio={connector_telemetry.get('effective_compression_ratio')}x, "
                    f"pcie_saved_MB={connector_telemetry.get('pcie_bytes_saved', 0) / (1024**2):.2f} MiB",
                    flush=True,
                )

            # Omit bulky per-turn text strings in top-level summary copy if desired, keep in JSON
            results[arm_name] = {
                "label": arm["label"],
                **{k: v for k, v in metrics.items() if k != "outputs_by_key"},
            }
        finally:
            _terminate_proc(proxy_proc)
            _terminate_proc(vllm_proc)
            await asyncio.sleep(2.0)

    summary_path = os.path.join(args.output_dir, "four_arm_benchmark_results.json")
    _write_json_sync(summary_path, results)
    print(f"\n[DONE] Saved full verified benchmark ledger to {summary_path}", flush=True)
    return results


def main() -> int:
    p = argparse.ArgumentParser(description="PrismKV Live 4-Arm vLLM V1 Benchmark")
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    p.add_argument("--work-dir", default="./outputs/work")
    p.add_argument("--output-dir", default="./outputs/benchmarks")
    p.add_argument("--num-sessions", type=int, default=8)
    p.add_argument("--turns-per-session", type=int, default=4)
    p.add_argument("--base-context-words", type=int, default=1700)
    p.add_argument("--obs-words", type=int, default=380)
    p.add_argument("--tool-pause-s", type=float, default=2.0)
    p.add_argument("--max-tokens", type=int, default=24)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--num-gpu-blocks", type=int, default=480)
    p.add_argument("--block-size", type=int, default=0)
    p.add_argument("--gpu-mem-util", type=float, default=0.65)
    p.add_argument("--cpu-bytes-gib", type=float, default=3.0)
    p.add_argument("--slab-bytes", type=int, default=69632)
    p.add_argument("--dram-slabs", type=int, default=50000)
    p.add_argument("--tier3-dram-slabs", type=int, default=15000)
    p.add_argument("--nvme-slots", type=int, default=56000)
    p.add_argument("--max-num-seqs", type=int, default=4)
    p.add_argument("--max-inflight-llm", type=int, default=2)
    p.add_argument("--vllm-port", type=int, default=18901)
    p.add_argument("--proxy-port", type=int, default=18902)
    p.add_argument("--only-arms", default="")
    args = p.parse_args()

    asyncio.run(run_four_arm_benchmark(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
