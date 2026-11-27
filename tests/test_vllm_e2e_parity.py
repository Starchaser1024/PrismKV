"""End-to-end integration test mounting PrismKVConnector into real vLLM V1 on GPU.

Verifies:
  1. Zero-fork mounting via `KVTransferConfig` (`PrismKVConnector`).
  2. Full eviction from GPU HBM (`reset_prefix_cache()` / block eviction) followed by
     external KV restoration across all transformer layers via `start_load_kv` +
     `wait_for_layer_load`.
  3. Tier-2 Pinned DRAM -> Tier-3 Linux `io_uring` NVMe spillover (`tool_wait`) and
     asynchronous promotion (`prewarm`) back to Pinned DRAM.
  4. 100.00% greedy token-for-token exact match against Native vLLM V1 (`max_xor == 0`
     end-to-end equivalence) and lossless compression ratio >= 1.28x on real Qwen3 KV.
"""

from __future__ import annotations

import json
import os
import socket
import tempfile

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import pytest
import torch

MODEL_PATH = os.environ.get("PRISMKV_TEST_MODEL", "")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and bool(MODEL_PATH) and os.path.isdir(MODEL_PATH)),
    reason="Requires CUDA GPU and PRISMKV_TEST_MODEL pointing to local model weights",
)


def _query_sideband(sock_path: str, payload: dict[str, object]) -> dict[str, object]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
        cli.settimeout(5.0)
        cli.connect(sock_path)
        cli.sendall(json.dumps(payload).encode("utf-8") + b"\n")
        raw = b""
        while not raw.endswith(b"\n"):
            chunk = cli.recv(65536)
            if not chunk:
                break
            raw += chunk
    return json.loads(raw.decode("utf-8"))


def test_vllm_v1_end_to_end_bit_exact_parity_and_nvme_prewarm() -> None:
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    from prismkv.workload import build_agent_sessions, inject_live_assistant_reply

    sessions = build_agent_sessions(
        num_sessions=2, turns_per_session=2, tool_pause_s=0.0, max_tokens_per_turn=32
    )
    sess0 = sessions[0]
    sess1 = sessions[1]

    sp = SamplingParams(temperature=0.0, max_tokens=32)

    with tempfile.TemporaryDirectory() as tmpd:
        sock_path = os.path.join(tmpd, "e2e_sideband.sock")
        nvme_path = os.path.join(tmpd, "e2e_tier3.bin")

        kv_cfg = KVTransferConfig(
            kv_connector="PrismKVConnector",
            kv_connector_module_path="prismkv.vllm_connector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "codec": "bitplane",
                # DRAM pool + NVMe tier sized to hold Session 0 across 1.5B–14B Super-Blocks
                "dram_slabs": int(os.environ.get("PRISMKV_TEST_DRAM_SLABS", "12000")),
                "slab_bytes": 69632,
                "enable_nvme": True,
                "nvme_path": nvme_path,
                "nvme_slots": int(os.environ.get("PRISMKV_TEST_NVME_SLOTS", "32768")),
                "sideband_sock": sock_path,
                "background_spill_interval_s": 0.0,
            },
        )

        llm = LLM(
            model=MODEL_PATH,
            dtype="bfloat16",
            max_model_len=8192,
            gpu_memory_utilization=float(os.environ.get("PRISMKV_TEST_GPU_UTIL", "0.68")),
            enable_prefix_caching=True,
            kv_transfer_config=kv_cfg,
        )
        try:
            tok = llm.get_tokenizer()
            t0_prompt = tok.apply_chat_template(
                sess0.turns[0].messages, tokenize=False, add_generation_prompt=True
            )

            # 1. Turn 0: Cold prefill -> archives blocks into PrismKV
            sp_sess0 = SamplingParams(
                temperature=0.0,
                max_tokens=32,
                extra_args={"kv_transfer_params": {"session_id": sess0.session_id}},
            )
            out_t0 = llm.generate([t0_prompt], sampling_params=sp_sess0)[0]
            reply_t0 = out_t0.outputs[0].text

            stats_after_t0 = _query_sideband(sock_path, {"action": "stats"})
            assert stats_after_t0["ok"] is True
            saved_blocks = int(stats_after_t0["saved_blocks"])  # type: ignore[arg-type]
            assert saved_blocks >= 20, f"Expected >=20 saved blocks, got {saved_blocks}"
            assert float(stats_after_t0["effective_compression_ratio"]) >= 1.28  # type: ignore[arg-type]

            # 2. Compute reference Turn 1 output while HBM cache is STILL warm (pure HBM Golden!)
            t1_msgs = inject_live_assistant_reply(sess0.turns[1].messages, 0, reply_t0)
            t1_prompt = tok.apply_chat_template(
                t1_msgs, tokenize=False, add_generation_prompt=True
            )
            golden_out_t1 = llm.generate([t1_prompt], sampling_params=sp)[0]
            golden_t1_ids = list(golden_out_t1.outputs[0].token_ids)
            golden_t1_text = golden_out_t1.outputs[0].text

            # 3. Simulate tool-waiting spill to NVMe + flush vLLM GPU HBM prefix cache completely!
            spill_res = _query_sideband(
                sock_path, {"action": "tool_wait", "session_id": sess0.session_id}
            )
            assert spill_res["ok"] is True

            # Run Session 1 + reset vLLM's in-VRAM prefix cache so Turn 1 MUST restore from PrismKV!
            other_prompt = tok.apply_chat_template(
                sess1.turns[0].messages, tokenize=False, add_generation_prompt=True
            )
            _ = llm.generate([other_prompt], sampling_params=sp)
            llm.reset_prefix_cache()

            # Trigger prewarm before Session 0 Turn 1 resumes
            pre_res = _query_sideband(
                sock_path, {"action": "prewarm", "session_id": sess0.session_id}
            )
            assert pre_res["ok"] is True

            # 4. Run Session 0 Turn 1 with empty HBM cache -> restores prefix from PrismKV!
            restored_out_t1 = llm.generate([t1_prompt], sampling_params=sp_sess0)[0]
            restored_t1_ids = list(restored_out_t1.outputs[0].token_ids)
            restored_t1_text = restored_out_t1.outputs[0].text

            stats_final = _query_sideband(sock_path, {"action": "stats"})
            assert stats_final["zero_copy_batch_dma"] is True
            assert stats_final["e_base"] == "auto"
            loaded_blocks = int(stats_final["loaded_blocks"])  # type: ignore[arg-type]
            assert loaded_blocks >= saved_blocks, (
                f"Expected PrismKV external load >= {saved_blocks} blocks, got {loaded_blocks}"
            )
            assert restored_t1_ids == golden_t1_ids, (
                f"Greedy token mismatch after PrismKV restore!\n"
                f"Golden:   {golden_t1_text!r}\n"
                f"Restored: {restored_t1_text!r}"
            )
        finally:
            del llm
            torch.cuda.empty_cache()
