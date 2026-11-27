"""Realistic Multi-Turn Coding & Data-Warehouse Agent Workload Generator.

Builds deterministic, multi-turn tool-use sessions (3K -> 7K+ tokens per session)
modeling real stop-and-go Agent execution (`LLM Turn -> External Sandbox Pause -> Next Turn`).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AgentTurnSpec:
    turn_idx: int
    messages: list[dict[str, str]]
    tool_pause_s: float
    max_tokens: int


@dataclass(frozen=True)
class AgentSessionSpec:
    session_id: str
    turns: list[AgentTurnSpec]


_SCHEMA_MODULES = [
    (
        "commerce_orders",
        ("dwd_trade_order_di(order_id BIGINT, buyer_id BIGINT, shop_id BIGINT, item_id BIGINT, "
        "pay_amt_cent BIGINT, discount_cent BIGINT, order_status INT, pay_channel STRING, "
        "is_test_acct INT, create_ts BIGINT, dt STRING PARTITIONED)"),
    ),
    (
        "user_growth",
        ("dim_user_profile_df(user_id BIGINT, reg_dt STRING, reg_channel STRING, vip_tier INT, "
        "city_code STRING, risk_flag INT, lifecycle_state STRING, dt STRING PARTITIONED)"),
    ),
    (
        "ad_attribution",
        ("dwd_ad_click_log_di(click_id STRING, campaign_id BIGINT, advertiser_id BIGINT, "
        "user_id BIGINT, bid_ecpm DOUBLE, cost_micros BIGINT, placement_id INT, "
        "device_os STRING, anti_fraud_score DOUBLE, dt STRING PARTITIONED)"),
    ),
    (
        "repo_ci_telemetry",
        ("dwd_ci_pipeline_run_di(run_id BIGINT, repo_id BIGINT, pr_number INT, commit_sha STRING, "
        "runner_arch STRING, duration_ms BIGINT, exit_code INT, fail_stage STRING, dt STRING)"),
    ),
]


def _render_unique_session_context(session_idx: int, target_words: int = 800) -> str:
    """Generate a unique, deterministic enterprise schema + codebase context per session
    so cross-session prefixes do NOT artificially collide, forcing genuine per-session KV capacity!"""
    blocks: list[str] = [
        f"# Enterprise Agent Workspace Context — Session #{session_idx:03d}\n",
        "You are an autonomous production SQL & Reliability Engineering Agent.\n",
        ("Follow partition-pruning rules strictly, convert cents/micros accurately, "
        "and inspect execution diagnostics after every sandbox step.\n\n"),
    ]
    idx = 0
    while len(" ".join(blocks).split()) < target_words:
        mod_name, ddl = _SCHEMA_MODULES[(session_idx + idx) % len(_SCHEMA_MODULES)]
        digest = hashlib.sha256(f"s={session_idx}:m={idx}".encode()).hexdigest()[:12]
        blocks.append(
            f"## Catalog Shard `{mod_name}_v{idx:02d}_{digest}`\n"
            f"- Table DDL: `{ddl}`\n"
            f"- Business Rule {idx}: Filter `dt BETWEEN '20261001' AND '202610{10 + (idx % 18):02d}'`, "
            f"exclude `is_test_acct = 1`, join on `shard_key_{digest[:6]}`, "
            f"aggregate `SUM(pay_amt_cent - discount_cent) / 100.0 AS net_gmv_yuan`, "
            f"and verify p95 latency bounds `{120 + (session_idx * 7 + idx * 13) % 350} ms`.\n\n"
        )
        idx += 1
    return "".join(blocks)


def _render_tool_observation(session_idx: int, turn_idx: int, target_words: int = 260) -> str:
    """Simulate a substantial sandbox execution log (e.g., AST linter + DuckDB sample / pytest trace)."""
    lines = [
        f"[Sandbox Execution Trace | session={session_idx:03d} | step={turn_idx}]",
        "Gateway AST Check: PASSED (partition predicate verified on `dt`).",
        "Sample Probe Rows (top 12 groups):",
    ]
    for row_i in range(28):
        h = hashlib.md5(f"{session_idx}:{turn_idx}:{row_i}".encode()).hexdigest()[:10]
        val = ((session_idx + 3) * (turn_idx + 1) * (row_i + 7)) % 98765
        lines.append(
            f"  row={row_i:02d} | group_key=seg_{h} | distinct_users={val} | "
            f"net_metric={val * 1.37:.2f} | null_ratio=0.0{row_i % 9} | status=VERIFIED"
        )
    lines.append(
        f"Next instruction for step {turn_idx + 1}: refine the aggregation query for anomaly "
        f"cohort #{(session_idx + turn_idx) % 17} and output concise SQL + root-cause verdict."
    )
    text = "\n".join(lines)
    words = text.split()
    if len(words) < target_words:
        pad = " ".join(
            f"metric_col_{k}={((session_idx + k) * 31) % 1000}"
            for k in range(target_words - len(words))
        )
        text = text + "\n" + pad
    return text


def build_agent_sessions(
    num_sessions: int = 12,
    turns_per_session: int = 4,
    tool_pause_s: float = 2.5,
    max_tokens_per_turn: int = 24,
    base_context_words: int = 800,
    obs_words: int = 260,
) -> list[AgentSessionSpec]:
    """Build `num_sessions` deterministic multi-turn Agent trajectories."""
    sessions: list[AgentSessionSpec] = []

    for s_idx in range(num_sessions):
        sid = f"agent-sess-{s_idx:03d}"
        sys_ctx = _render_unique_session_context(s_idx, target_words=base_context_words)
        history: list[dict[str, str]] = [
            {"role": "system", "content": sys_ctx},
            {
                "role": "user",
                "content": (
                    f"Task #{s_idx:03d}: Audit partition anomalies and compute net GMV / fraud "
                    f"exposure across the catalog shards above. Start with Turn 1 probe SQL."
                ),
            },
        ]

        turns: list[AgentTurnSpec] = []
        for t_idx in range(turns_per_session):
            snapshot = [dict(m) for m in history]
            pause = tool_pause_s if t_idx < turns_per_session - 1 else 0.0
            turns.append(
                AgentTurnSpec(
                    turn_idx=t_idx,
                    messages=snapshot,
                    tool_pause_s=pause,
                    max_tokens=max_tokens_per_turn,
                )
            )
            # Deterministic synthetic assistant placeholder for offline message templates;
            # During live replay, the runner replaces this with the ACTUAL model output!
            obs = _render_tool_observation(s_idx, t_idx, target_words=obs_words)
            history.append({"role": "assistant", "content": f"-- Turn {t_idx} SQL probe executed."})
            history.append({"role": "user", "content": obs})

        sessions.append(AgentSessionSpec(session_id=sid, turns=turns))

    return sessions


def inject_live_assistant_reply(
    next_turn_messages: list[dict[str, Any]],
    assistant_turn_idx: int,
    actual_reply_text: str,
) -> list[dict[str, str]]:
    """Replace placeholder assistant message at `2 + 2 * assistant_turn_idx` with actual model reply
    so prefix KV blocks of Turn `t+1` match Turn `t`'s exact generated tokens 100%!"""
    updated = [dict(m) for m in next_turn_messages]
    slot = 2 + 2 * assistant_turn_idx
    if 0 <= slot < len(updated) and updated[slot]["role"] == "assistant":
        updated[slot]["content"] = actual_reply_text
    return updated
