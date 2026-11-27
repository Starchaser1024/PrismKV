"""Cryptographic prefix-chained block hashing and 2-tier (DRAM + NVMe) storage manager."""

from __future__ import annotations

import hashlib
import os
import struct
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from prismkv import _prismkv_C

Key128Tuple = tuple[int, int]


def compute_session_hash(session_id: str | None) -> int:
    """Compute a non-zero 64-bit session hash from an optional session identifier."""
    if not session_id:
        return 0
    digest = hashlib.blake2b(session_id.encode("utf-8"), digest_size=8).digest()
    val = struct.unpack("<Q", digest)[0]
    return val if val != 0 else 1


def compute_prefix_block_hashes(
    token_ids: Sequence[int],
    block_size: int,
    model_tag: str = "default",
    lora_id: int = 0,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> list[Key128Tuple]:
    """Compute causal prefix-chained 128-bit Blake2b hashes for every full KV block.

    Each block's base key depends strictly on:
      - `model_tag`, `tp_rank/tp_size`, `lora_id` & `block_size`
      - parent block's 128-bit digest (enforcing full causal prefix exactness!)
      - exact `block_size` token IDs of the current block
    """
    num_full_blocks = len(token_ids) // block_size
    if num_full_blocks == 0:
        return []

    tp_suffix = f":tp={tp_rank}/{tp_size}" if tp_size > 1 else ""
    seed = hashlib.blake2b(
        f"prismkv:v1:{model_tag}{tp_suffix}:lora={lora_id}:bs={block_size}".encode(),
        digest_size=16,
    ).digest()

    parent_digest = seed
    out: list[Key128Tuple] = []
    # Pack token IDs efficiently in chunks via struct/array
    tok_arr = np.asarray(token_ids[: num_full_blocks * block_size], dtype=np.int32)
    tok_views = tok_arr.reshape(num_full_blocks, block_size)

    for b_idx in range(num_full_blocks):
        h = hashlib.blake2b(digest_size=16)
        h.update(parent_digest)
        h.update(tok_views[b_idx].tobytes())
        digest = h.digest()
        hi, lo = struct.unpack("<QQ", digest)
        out.append((hi, lo))
        parent_digest = digest

    return out


def make_layer_key(base_block_key: Key128Tuple, layer_idx: int) -> Key128Tuple:
    """Derive a collision-free per-layer 128-bit key from a block's prefix key."""
    hi, lo = base_block_key
    # Mix layer_idx with golden-ratio 64-bit constants
    mix = ((layer_idx + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    new_hi = (hi ^ mix) & 0xFFFFFFFFFFFFFFFF
    new_lo = (lo ^ ((mix << 23) | (mix >> 41))) & 0xFFFFFFFFFFFFFFFF
    return (new_hi, new_lo)


@dataclass
class TieredStorageConfig:
    """Configuration for Tier-2 Pinned DRAM and Tier-3 Linux io_uring NVMe storage."""

    dram_slabs: int = 2048
    slab_bytes: int = 69632  # >= max staged packet bytes for 64KiB raw block
    enable_nvme: bool = True
    nvme_path: str = "/tmp/prismkv_tier3.bin"
    nvme_slots: int = 8192
    uring_queue_depth: int = 128
    nvme_direct_io: bool = False
    spill_high_watermark: float = 0.75
    spill_batch_size: int = 64
    background_spill_interval_s: float = 0.05


class TieredKVStore:
    """Coordinates C++17 PinnedSlabPool (DRAM) and UringNvmeTier (NVMe) with PyTorch zero-copy."""

    def __init__(self, config: TieredStorageConfig):
        self.config = config
        if torch.cuda.is_available():
            torch.cuda.init()

        self.pool = _prismkv_C.PinnedSlabPool(
            config.dram_slabs,
            config.slab_bytes,
            True,
        )
        # Zero-copy 1D uint8 PyTorch tensor backed directly by the C++ pinned arena!
        self.arena_tensor = torch.frombuffer(memoryview(self.pool), dtype=torch.uint8)

        self.nvme: _prismkv_C.UringNvmeTier | None = None
        if config.enable_nvme:
            os.makedirs(os.path.dirname(os.path.abspath(config.nvme_path)), exist_ok=True)
            self.nvme = _prismkv_C.UringNvmeTier(
                config.nvme_path,
                config.nvme_slots,
                config.slab_bytes,
                config.uring_queue_depth,
                config.nvme_direct_io,
            )

        # Track known full-block multi-layer availability for O(1) Scheduler queries:
        # A prefix block `base_key` is considered complete once all `num_layers` layer keys exist.
        self._lock = threading.Lock()
        self._session_blocks: dict[str, list[Key128Tuple]] = {}
        self._stop_bg = threading.Event()
        self._bg_thread: threading.Thread | None = None
        if self.nvme is not None and config.background_spill_interval_s > 0:
            self._bg_thread = threading.Thread(
                target=self._background_spill_daemon,
                name="prismkv-spill-daemon",
                daemon=True,
            )
            self._bg_thread.start()

    def close(self) -> None:
        self._stop_bg.set()
        if self._bg_thread is not None and self._bg_thread.is_alive():
            self._bg_thread.join(timeout=2.0)
        if self.nvme is not None:
            self.nvme.flush()

    def _background_spill_daemon(self) -> None:
        while not self._stop_bg.wait(self.config.background_spill_interval_s):
            if self.nvme is None:
                continue
            st = self.pool.stats()
            used_ratio = 1.0 - (st.free_slabs / max(1, st.num_slabs))
            if used_ratio >= self.config.spill_high_watermark:
                self.nvme.spill_from_pool_async(self.pool, self.config.spill_batch_size)

    def slab_view(self, slab_id: int, length: int | None = None) -> torch.Tensor:
        """Return a zero-copy `uint8` PyTorch tensor slice into Pinned DRAM slab `slab_id`."""
        start = slab_id * self.pool.slab_bytes
        end = start + (length if length is not None else self.pool.slab_bytes)
        return self.arena_tensor[start:end]

    def has_full_block(
        self,
        base_block_key: Key128Tuple,
        num_layers: int,
        promote_if_nvme: bool = True,
        session_hash: int = 0,
    ) -> tuple[bool, bool]:
        """Check if all `num_layers` slices of `base_block_key` exist in DRAM or NVMe.

        Returns `(in_dram, in_nvme)`. If `in_nvme` and `promote_if_nvme`, triggers async
        C++ `io_uring` promotion into DRAM immediately!
        """
        if self.pool.has_all_layers(base_block_key, num_layers):
            return True, False

        if self.nvme is None:
            return False, False

        missing_in_dram: list[Key128Tuple] = []
        for l_idx in range(num_layers):
            lk = make_layer_key(base_block_key, l_idx)
            if not self.pool.contains(lk):
                if not self.nvme.contains(lk):
                    return False, False
                missing_in_dram.append(lk)

        if not missing_in_dram:
            return True, False

        if promote_if_nvme:
            self.nvme.promote_to_pool_async(self.pool, missing_in_dram, session_hash)
        return False, True

    def query_contiguous_hits(
        self,
        candidate_keys: list[Key128Tuple],
        num_layers: int,
        promote_if_nvme: bool = True,
        session_hash: int = 0,
    ) -> tuple[int, int]:
        """Fast C++ prefix scan for contiguous DRAM hits followed by NVMe fallback."""
        if not candidate_keys or num_layers <= 0:
            return 0, 0
        dram_cnt = int(self.pool.count_contiguous_multilayer_hits(candidate_keys, num_layers))
        if dram_cnt >= len(candidate_keys) or self.nvme is None:
            return dram_cnt, 0
        nvme_cnt = 0
        for bk in candidate_keys[dram_cnt:]:
            in_dram, in_nvme = self.has_full_block(
                bk, num_layers, promote_if_nvme=promote_if_nvme, session_hash=session_hash
            )
            if in_dram:
                dram_cnt += 1
            elif in_nvme:
                nvme_cnt += 1
            else:
                break
        return dram_cnt, nvme_cnt

    def register_session_blocks(self, session_id: str, block_keys: Iterable[Key128Tuple]) -> None:
        if not session_id:
            return
        with self._lock:
            existing = self._session_blocks.setdefault(session_id, [])
            seen = set(existing)
            for k in block_keys:
                if k not in seen:
                    existing.append(k)
                    seen.add(k)

    def mark_session_tool_waiting(self, session_id: str) -> int:
        """Demote session DRAM slabs to cold LRU tail and trigger async NVMe spillover."""
        sh = compute_session_hash(session_id)
        demoted = int(self.pool.demote_session(sh))
        if demoted > 0 and self.nvme is not None:
            self.nvme.spill_from_pool_async(
                self.pool,
                max(demoted, self.config.spill_batch_size),
            )
        return demoted

    def prewarm_session(self, session_id: str, num_layers: int) -> int:
        """Asynchronously promote all NVMe-resident blocks of `session_id` back into Pinned DRAM."""
        if self.nvme is None or not session_id:
            return 0
        with self._lock:
            bkeys = list(self._session_blocks.get(session_id, ()))
        if not bkeys:
            return 0

        layer_keys: list[Key128Tuple] = []
        for bk in bkeys:
            for l_idx in range(num_layers):
                lk = make_layer_key(bk, l_idx)
                if not self.pool.contains(lk) and self.nvme.contains(lk):
                    layer_keys.append(lk)

        if not layer_keys:
            return 0
        sh = compute_session_hash(session_id)
        return int(self.nvme.promote_to_pool_async(self.pool, layer_keys, sh))

    def snapshot_stats(self) -> dict[str, object]:
        ps = self.pool.stats()
        out: dict[str, object] = {
            "dram": {
                "num_slabs": ps.num_slabs,
                "slab_bytes": ps.slab_bytes,
                "free_slabs": ps.free_slabs,
                "ready_slabs": ps.ready_slabs,
                "pinned_slabs": ps.pinned_slabs,
                "hits": ps.hits,
                "misses": ps.misses,
                "evictions": ps.evictions,
                "rejected_allocs": ps.rejected_allocs,
                "gpu_pinned": ps.gpu_pinned,
                "pin_backend": ps.pin_backend,
            }
        }
        if self.nvme is not None:
            ns = self.nvme.stats()
            out["nvme"] = {
                "backend": ns.backend,
                "max_slots": ns.max_slots,
                "slot_bytes": ns.slot_bytes,
                "used_slots": ns.used_slots,
                "writes_completed": ns.writes_completed,
                "reads_completed": ns.reads_completed,
                "bytes_written": ns.bytes_written,
                "bytes_read": ns.bytes_read,
                "crc_errors": ns.crc_errors,
                "evictions": ns.evictions,
                "inflight_ops": ns.inflight_ops,
            }
        return out
