"""PrismKV Native Connector for vLLM V1 (`KVConnectorBase_V1` + `SupportsHMA`).

Mounts zero-fork into `vllm serve` via `--kv-transfer-config`:
  - Scheduler Role: Causal prefix-chained 128-bit block hashing, True Async KV Loading
    (`load_kv_async=True`), Tier-2 (Pinned DRAM) + Tier-3 (Linux `io_uring` NVMe) lookup,
    and O(N) Append-Only Dirty-Delta save planning.
  - Worker Role: Zero-Copy Hardware Scatter-Gather DMA (`cuMemcpyBatchAsync` / `hipMemcpyBatchAsync`)
    directly from C++17 `PinnedSlabPool` slabs + 3D Multi-Layer `@triton.jit` Adaptive Bit-Plane
    Codec (`0` host `memcpy` bytes, `0` main-thread GPU syncs, 4-wave overlapped save committer),
    SSE4.2 `CRC-32C` silent-corruption self-healing (`get_block_ids_with_load_errors`), and
    first-party `vllm:prismkv_*` Prometheus telemetry.
"""

from __future__ import annotations

import json
import os
import queue
import socket
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_events import KVCacheEvent
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorWorkerMetadata,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput

from prismkv.batch_dma import (
    CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
    CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
    BatchDmaSubmitter,
    has_batch_memcpy,
)
from prismkv.kernels.bitplane_codec import (
    MultiLayerBitPlaneWorkspace,
    PagedBitPlaneWorkspace,
    PagedKVLayout,
    compute_max_superblock_stride,
    decode_flat_packets_async,
    decode_multilayer_paged_async,
    decode_multilayer_superblocks_async,
    decode_paged_blocks_async,
    encode_multilayer_paged_async,
    encode_multilayer_superblocks_async,
    encode_paged_blocks_flat_async,
    inspect_paged_kv_layout,
)
from prismkv.metrics import PrismKVMetrics
from prismkv.storage.tiered_store import (
    Key128Tuple,
    TieredKVStore,
    TieredStorageConfig,
    compute_prefix_block_hashes,
    compute_session_hash,
    make_layer_key,
)
from prismkv.vllm_stats import (
    PrismKVConnectorStats,
    PrismKVMetricName,
    PrismKVPromMetrics,
)

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger("vllm.distributed.kv_transfer.prismkv")

_INPROC_WORKER_REF: PrismKVWorkerEngine | None = None
SAVE_RING_SLOTS = 4
ASYNC_SAVE_WAVES = 3
ASYNC_LOAD_SLOTS = 2
LOAD_BID_RING_CAP = 16384


@dataclass
class PrismKVConnectorMetadata(KVConnectorMetadata):
    """Step-level batch transfer plan sent from Scheduler to Worker."""

    load_phys_blocks: list[int] = field(default_factory=list)
    load_block_keys: list[Key128Tuple] = field(default_factory=list)
    load_is_async: bool = False
    load_req_ids: list[str] = field(default_factory=list)

    save_phys_blocks: list[int] = field(default_factory=list)
    save_block_keys: list[Key128Tuple] = field(default_factory=list)
    save_session_ids: list[str] = field(default_factory=list)

    @property
    def has_loads(self) -> bool:
        return len(self.load_phys_blocks) > 0

    @property
    def has_saves(self) -> bool:
        return len(self.save_phys_blocks) > 0


@dataclass
class PrismKVWorkerMetadata(KVConnectorWorkerMetadata):
    """Reports newly archived block keys from Worker back to Scheduler."""

    stored_block_keys: set[Key128Tuple] = field(default_factory=set)

    def aggregate(self, other: KVConnectorWorkerMetadata) -> KVConnectorWorkerMetadata:
        assert isinstance(other, PrismKVWorkerMetadata)
        return PrismKVWorkerMetadata(
            stored_block_keys=self.stored_block_keys & other.stored_block_keys
        )


@dataclass
class _PendingLoadPlan:
    start_block: int
    end_block: int
    block_keys: list[Key128Tuple]
    from_nvme_blocks: int = 0


@dataclass
class _AsyncLoadReqState:
    req_id: str
    end_block: int
    phys_blocks: list[int]
    block_keys: list[Key128Tuple]
    dispatched: bool = False


@dataclass
class _ActiveReqTracker:
    req_id: str
    session_id: str
    lora_id: int
    allocated_blocks: list[int]
    scheduled_tokens: int
    archived_blocks: int


def _extract_session_id(request: Request, bkeys: list[Key128Tuple]) -> str:
    if getattr(request, "session_id", None):
        return str(request.session_id)
    kv_params = getattr(request, "kv_transfer_params", None)
    if isinstance(kv_params, dict) and kv_params.get("session_id"):
        return str(kv_params["session_id"])
    headers = getattr(request, "trace_headers", None)
    if isinstance(headers, dict):
        for k in ("x-session-id", "X-Session-ID"):
            if headers.get(k):
                return str(headers[k])
    if bkeys:
        return f"prefix-{bkeys[0][0]:016x}"
    return f"req-{request.request_id}"


def _gather_raw_paged_blocks(
    kv_layer: torch.Tensor,
    block_ids_gpu: torch.Tensor,
    layout: PagedKVLayout,
    out_u8: torch.Tensor,
) -> None:
    if kv_layer.shape[0] == 2:
        k_sel = kv_layer[0].index_select(0, block_ids_gpu)
        v_sel = kv_layer[1].index_select(0, block_ids_gpu)
        stacked = torch.stack((k_sel, v_sel), dim=1).contiguous()
    else:
        stacked = kv_layer.index_select(0, block_ids_gpu).contiguous()
    b = int(block_ids_gpu.numel())
    flat_u8 = stacked.view(torch.uint8).view(b, layout.raw_block_bytes)
    out_u8[:b, : layout.raw_block_bytes].copy_(flat_u8)


def _scatter_raw_paged_blocks(
    in_u8: torch.Tensor,
    block_ids_gpu: torch.Tensor,
    kv_layer: torch.Tensor,
    layout: PagedKVLayout,
) -> None:
    b = int(block_ids_gpu.numel())
    raw_slice = in_u8[:b, : layout.raw_block_bytes].contiguous()
    if kv_layer.shape[0] == 2:
        inner_shape = kv_layer.shape[2:]
        restored = raw_slice.view(torch.bfloat16).view(b, 2, *inner_shape)
        kv_layer[0].index_copy_(0, block_ids_gpu, restored[:, 0])
        kv_layer[1].index_copy_(0, block_ids_gpu, restored[:, 1])
    else:
        inner_shape = kv_layer.shape[1:]
        restored = raw_slice.view(torch.bfloat16).view(b, *inner_shape)
        kv_layer.index_copy_(0, block_ids_gpu, restored)


class PrismKVWorkerEngine:
    """Worker-side Zero-Copy Scatter-Gather DMA + 3D Paged Triton Bit-Plane Engine."""

    def __init__(self, vllm_config: VllmConfig, extra: dict[str, Any]):
        self.vllm_config = vllm_config
        self.codec = str(extra.get("codec", "bitplane")).lower()
        if self.codec not in ("bitplane", "raw"):
            raise ValueError(f"Unsupported PrismKV codec: {self.codec!r}")
        # Default e_base=0 activates adaptive per-subchunk exponent window calibration!
        self.e_base = int(extra.get("e_base", 0))
        self.max_batch_blocks = int(extra.get("max_batch_blocks", 256))
        self._explicit_load_chunk = "ml_load_chunk_blocks" in extra
        self._explicit_save_chunk = "async_save_max_blocks" in extra
        self.ml_load_chunk_blocks = int(extra.get("ml_load_chunk_blocks", 16))
        self.async_save_max_blocks = int(extra.get("async_save_max_blocks", 16))
        self.use_layerwise_pipelining = bool(extra.get("use_layerwise_pipelining", False))
        self.enable_zero_copy_batch_dma = bool(extra.get("enable_zero_copy_batch_dma", True))
        self.enable_superblocks = bool(extra.get("enable_superblocks", True))
        self.sideband_sock = str(extra.get("sideband_sock", "") or "")

        storage_cfg = TieredStorageConfig(
            dram_slabs=int(extra.get("dram_slabs", 2048)),
            slab_bytes=int(extra.get("slab_bytes", 69632)),
            enable_nvme=bool(extra.get("enable_nvme", True)),
            nvme_path=str(extra.get("nvme_path", "/tmp/prismkv_tier3.bin")),
            nvme_slots=int(extra.get("nvme_slots", 8192)),
            uring_queue_depth=int(extra.get("uring_queue_depth", 128)),
            nvme_direct_io=bool(extra.get("nvme_direct_io", False)),
            spill_high_watermark=float(extra.get("spill_high_watermark", 0.75)),
            spill_batch_size=int(extra.get("spill_batch_size", 64)),
            background_spill_interval_s=float(extra.get("background_spill_interval_s", 0.05)),
        )
        self.store = TieredKVStore(storage_cfg)
        self.metrics = PrismKVMetrics()

        self.device: torch.device | None = None
        self.kv_caches: dict[str, torch.Tensor] = {}
        self.layer_names: list[str] = []
        self.layer_to_idx: dict[str, int] = {}
        self.layout: PagedKVLayout | None = None
        self.num_layers: int = 0
        self.kv_layer_ptrs_u64: torch.Tensor | None = None

        self.use_batch_dma: bool = False
        self.use_superblocks: bool = False
        self.max_super_stride: int = 0
        self.h2d_dma: BatchDmaSubmitter | None = None
        self.d2h_dma: BatchDmaSubmitter | None = None

        self.load_stream: torch.cuda.Stream | None = None
        self.save_stream: torch.cuda.Stream | None = None
        self.d2h_stream: torch.cuda.Stream | None = None

        # Multi-layer zero-copy load buffers (2 slots for back-to-back async loads)
        self.ml_load_packets: list[torch.Tensor] = []
        self.ml_load_slot_events: list[torch.cuda.Event] = []
        self._ml_load_slot_busy: list[bool] = [False] * ASYNC_LOAD_SLOTS
        self._ml_load_slot_cursor: int = 0
        self._h2d_srcs: np.ndarray | None = None
        self._h2d_dsts: np.ndarray | None = None
        self._h2d_sizes: np.ndarray | None = None
        self._h2d_slab_ids: np.ndarray | None = None
        self._pinned_load_bids: torch.Tensor | None = None
        self._gpu_load_bids: torch.Tensor | None = None
        self._load_bid_cursor: int = 0

        # Fallback / layerwise single-layer workspaces
        self.load_workspace: PagedBitPlaneWorkspace | None = None
        self.pinned_load_flat: torch.Tensor | None = None
        self.pinned_load_offsets: torch.Tensor | None = None
        self.load_bounce_events: list[torch.cuda.Event] = []
        self._load_slot_busy: list[bool] = [False] * SAVE_RING_SLOTS
        self._load_slot_cursor: int = 0

        self.save_ring: list[PagedBitPlaneWorkspace] = []
        self.save_encode_events: list[torch.cuda.Event] = []
        self.save_d2h_events: list[torch.cuda.Event] = []
        self.save_ring_pending: list[dict[str, Any] | None] = [None] * SAVE_RING_SLOTS
        self._save_slot_cursor: int = 0
        self.pinned_save_flat: torch.Tensor | None = None
        self.pinned_save_offsets: torch.Tensor | None = None
        self.pinned_save_sizes: torch.Tensor | None = None
        self.pinned_save_total_bytes: torch.Tensor | None = None

        self.layer_load_events: dict[str, torch.cuda.Event] = {}
        self.layer_compute_events: list[torch.cuda.Event] = []

        # 4-Wave non-blocking overlapped save ring (0 main-thread stalls across chunked prefill!)
        self.ml_save_workspace: MultiLayerBitPlaneWorkspace | None = None
        self.async_wave_packets_gpu: torch.Tensor | None = None
        self.async_wave_sizes_gpu: torch.Tensor | None = None
        self.async_wave_sizes_cpu: torch.Tensor | None = None
        self.async_wave_encode_evs: list[torch.cuda.Event] = []
        self.async_wave_free_evs: list[threading.Event] = []
        for _ in range(ASYNC_SAVE_WAVES):
            ev = threading.Event()
            ev.set()
            self.async_wave_free_evs.append(ev)
        self._save_wave_cursor: int = 0
        self._last_encode_ev: torch.cuda.Event | None = None
        self._has_unwaited_kv_read: bool = False
        self._save_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._save_drain_thread: threading.Thread | None = None
        self._inflight_saving_keys: dict[Key128Tuple, int] = {}

        # Async load completion queue & self-healing error block tracker
        self._inflight_async_loads: list[tuple[torch.cuda.Event, np.ndarray, list[str]]] = []
        self._load_error_block_ids: set[int] = set()

        # Per-step runtime state
        self._meta: PrismKVConnectorMetadata | None = None
        self._active_loads: bool = False
        self._inflight_read_pins: list[int] = []
        self._save_block_ids_gpu: torch.Tensor | None = None
        self._newly_stored_keys: set[Key128Tuple] = set()
        self._current_step_saved_layers: dict[Key128Tuple, int] = {}
        self._telemetry_lock = threading.Lock()

        # Cumulative & interval telemetry
        self.pcie_h2d_bytes: int = 0
        self.pcie_d2h_bytes: int = 0
        self.pcie_raw_equiv_h2d_bytes: int = 0
        self.pcie_raw_equiv_d2h_bytes: int = 0
        self.loaded_blocks_count: int = 0
        self.saved_blocks_count: int = 0
        self._prev_stat_loaded: int = 0
        self._prev_stat_saved: int = 0
        self._prev_stat_bytes_saved: int = 0
        self._prev_stat_nvme_reads: int = 0
        self._prev_stat_crc_errors: int = 0

        self._ipc_stop = threading.Event()
        self._ipc_thread: threading.Thread | None = None
        if self.sideband_sock:
            self._start_sideband_server()

    @property
    def store_layers(self) -> int:
        return 1 if self.use_superblocks else self.num_layers

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if not kv_caches:
            return
        self.kv_caches = dict(kv_caches)
        self.layer_names = list(kv_caches.keys())
        self.layer_to_idx = {name: i for i, name in enumerate(self.layer_names)}
        self.num_layers = len(self.layer_names)

        first_tensor = next(iter(kv_caches.values()))
        self.device = first_tensor.device
        self.layout = inspect_paged_kv_layout(first_tensor)

        vram_gib = torch.cuda.get_device_properties(self.device).total_memory / (1024**3)
        if vram_gib >= 25.0:
            if not self._explicit_load_chunk:
                self.ml_load_chunk_blocks = 32
            if not self._explicit_save_chunk:
                self.async_save_max_blocks = 32

        # Ensure PinnedSlabPool is GPU-registered now that CUDA context is active
        if not self.store.pool.is_gpu_pinned:
            self.store.pool.register_gpu_pinned()

        self.use_batch_dma = (
            self.enable_zero_copy_batch_dma
            and self.codec == "bitplane"
            and not self.use_layerwise_pipelining
            and self.store.pool.is_gpu_pinned
            and has_batch_memcpy()
        )
        self.use_superblocks = self.use_batch_dma and self.enable_superblocks
        self.max_super_stride = (
            compute_max_superblock_stride(self.layout, self.num_layers)
            if self.use_superblocks
            else 0
        )

        target_min_slab = (
            self.max_super_stride if self.use_superblocks else self.layout.max_staged_block_bytes
        )
        if self.store.pool.slab_bytes < target_min_slab:
            new_slab_bytes = ((target_min_slab + 4095) // 4096) * 4096
            old_cfg = self.store.config
            new_dram_slabs = max(
                16, (old_cfg.dram_slabs * old_cfg.slab_bytes) // new_slab_bytes
            )
            new_nvme_slots = max(
                32, (old_cfg.nvme_slots * old_cfg.slab_bytes) // new_slab_bytes
            )
            new_spill_batch = max(
                4, (old_cfg.spill_batch_size * old_cfg.slab_bytes) // new_slab_bytes
            )
            logger.info(
                "Auto-converting PrismKV slabs to Super-Blocks: dram_slabs %d->%d, slab_bytes %d->%d, nvme_slots %d->%d, spill_batch %d->%d",
                old_cfg.dram_slabs,
                new_dram_slabs,
                old_cfg.slab_bytes,
                new_slab_bytes,
                old_cfg.nvme_slots,
                new_nvme_slots,
                old_cfg.spill_batch_size,
                new_spill_batch,
            )
            self.store.close()
            old_cfg.dram_slabs = new_dram_slabs
            old_cfg.slab_bytes = new_slab_bytes
            old_cfg.nvme_slots = new_nvme_slots
            old_cfg.spill_batch_size = new_spill_batch
            self.store = TieredKVStore(old_cfg)
            if not self.store.pool.is_gpu_pinned:
                self.store.pool.register_gpu_pinned()

        if self.use_batch_dma:
            self.h2d_dma = BatchDmaSubmitter(CU_MEMCPY_SRC_ACCESS_ORDER_ANY)
            self.d2h_dma = BatchDmaSubmitter(CU_MEMCPY_SRC_ACCESS_ORDER_STREAM)

        layer_u32_ptrs = [
            int(t.untyped_storage().data_ptr()) + int(t.storage_offset()) * 2
            for t in self.kv_caches.values()
        ]

        with torch.cuda.device(self.device):
            self.kv_layer_ptrs_u64 = torch.tensor(
                layer_u32_ptrs, dtype=torch.uint64, device=self.device
            )
            low_pri, high_pri = torch.cuda.Stream.priority_range()
            self.load_stream = torch.cuda.Stream(
                device=self.device,
                priority=high_pri if self.use_layerwise_pipelining else low_pri,
            )
            self.save_stream = torch.cuda.Stream(device=self.device, priority=low_pri)
            self.d2h_stream = torch.cuda.Stream(device=self.device, priority=low_pri)

            self.ml_save_workspace = MultiLayerBitPlaneWorkspace(
                self.layout, self.num_layers, self.async_save_max_blocks, self.device
            )
            eff_stride = (
                self.max_super_stride
                if self.use_superblocks
                else self.ml_save_workspace.max_packet_stride
            )
            max_load_pkts = self.store_layers * self.ml_load_chunk_blocks

            if self.use_batch_dma:
                self.ml_load_packets = [
                    torch.empty(
                        (max_load_pkts, eff_stride), dtype=torch.uint8, device=self.device
                    )
                    for _ in range(ASYNC_LOAD_SLOTS)
                ]
                self.ml_load_slot_events = [
                    torch.cuda.Event(enable_timing=False) for _ in range(ASYNC_LOAD_SLOTS)
                ]
                self._h2d_srcs = np.empty(max_load_pkts, dtype=np.uint64)
                self._h2d_dsts = np.empty(max_load_pkts, dtype=np.uint64)
                self._h2d_sizes = np.empty(max_load_pkts, dtype=np.uint64)
                self._h2d_slab_ids = np.empty(max_load_pkts, dtype=np.int32)
                self._pinned_load_bids = torch.empty(
                    (LOAD_BID_RING_CAP,), dtype=torch.int32, device="cpu", pin_memory=True
                )
                self._gpu_load_bids = torch.empty(
                    (LOAD_BID_RING_CAP,), dtype=torch.int32, device=self.device
                )

                wave_pkts = self.store_layers * self.async_save_max_blocks
                self.async_wave_packets_gpu = torch.empty(
                    (ASYNC_SAVE_WAVES, wave_pkts, eff_stride),
                    dtype=torch.uint8,
                    device=self.device,
                )
                self.async_wave_sizes_gpu = torch.empty(
                    (ASYNC_SAVE_WAVES, wave_pkts),
                    dtype=torch.int32,
                    device=self.device,
                )
                self.async_wave_sizes_cpu = torch.empty(
                    (ASYNC_SAVE_WAVES, wave_pkts),
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=True,
                )
                self.async_wave_encode_evs = [
                    torch.cuda.Event(enable_timing=False) for _ in range(ASYNC_SAVE_WAVES)
                ]
            else:
                self.load_workspace = PagedBitPlaneWorkspace(
                    self.layout, self.max_batch_blocks, self.device
                )
                flat_cap = self.max_batch_blocks * self.load_workspace.max_packet_stride
                self.pinned_load_flat = torch.empty(
                    (SAVE_RING_SLOTS, flat_cap),
                    dtype=torch.uint8,
                    device="cpu",
                    pin_memory=True,
                )
                self.pinned_load_offsets = torch.empty(
                    (SAVE_RING_SLOTS, self.max_batch_blocks),
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=True,
                )
                self.load_bounce_events = [
                    torch.cuda.Event(enable_timing=False) for _ in range(SAVE_RING_SLOTS)
                ]
                self.save_ring = [
                    PagedBitPlaneWorkspace(self.layout, self.max_batch_blocks, self.device)
                    for _ in range(SAVE_RING_SLOTS)
                ]
                self.save_encode_events = [
                    torch.cuda.Event(enable_timing=False) for _ in range(SAVE_RING_SLOTS)
                ]
                self.save_d2h_events = [
                    torch.cuda.Event(enable_timing=False) for _ in range(SAVE_RING_SLOTS)
                ]
                self.pinned_save_flat = torch.empty(
                    (SAVE_RING_SLOTS, flat_cap),
                    dtype=torch.uint8,
                    device="cpu",
                    pin_memory=True,
                )
                self.pinned_save_offsets = torch.empty(
                    (SAVE_RING_SLOTS, self.max_batch_blocks),
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=True,
                )
                self.pinned_save_sizes = torch.empty(
                    (SAVE_RING_SLOTS, self.max_batch_blocks),
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=True,
                )
                self.pinned_save_total_bytes = torch.empty(
                    (SAVE_RING_SLOTS, 1),
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=True,
                )

            self.layer_load_events = {
                name: torch.cuda.Event(enable_timing=False) for name in self.layer_names
            }
            self.layer_compute_events = [
                torch.cuda.Event(enable_timing=False) for _ in range(self.num_layers)
            ]

            # Pre-warm Triton kernels directly on live int64 KV cache pointers across
            # all Triton integer specialization buckets (B==1, B>1 unaligned, B>=16 aligned)
            avail_blocks = int(
                first_tensor.shape[1]
                if first_tensor.shape[0] == 2
                else first_tensor.shape[0]
            )
            max_warm = min(
                avail_blocks,
                self.async_save_max_blocks,
                self.ml_load_chunk_blocks if self.use_batch_dma else self.max_batch_blocks,
                16,
            )
            if max_warm >= 1:
                warm_counts = sorted({1, min(3, max_warm), max_warm})
                dummy_all = torch.arange(max_warm, dtype=torch.int32, device=self.device)
                with torch.cuda.stream(self.save_stream):
                    for wc in warm_counts:
                        d_ids = dummy_all[:wc]
                        if (
                            self.use_superblocks
                            and self.async_wave_packets_gpu is not None
                            and self.async_wave_sizes_gpu is not None
                        ):
                            encode_multilayer_superblocks_async(
                                self.kv_layer_ptrs_u64,
                                d_ids,
                                self.ml_save_workspace,
                                self.async_wave_packets_gpu[0],
                                self.async_wave_sizes_gpu[0],
                                self.max_super_stride,
                                e_base=self.e_base,
                            )
                            decode_multilayer_superblocks_async(
                                self.async_wave_packets_gpu[0],
                                d_ids,
                                self.kv_layer_ptrs_u64,
                                self.layout,
                                self.max_super_stride,
                            )
                        else:
                            pkts_w, _ = encode_multilayer_paged_async(
                                self.kv_layer_ptrs_u64,
                                d_ids,
                                self.ml_save_workspace,
                                e_base=self.e_base,
                            )
                            decode_multilayer_paged_async(
                                pkts_w,
                                d_ids,
                                self.kv_layer_ptrs_u64,
                                self.layout,
                                self.ml_save_workspace.max_packet_stride,
                            )
                        if self.load_workspace is not None:
                            flat_w, off_w, _, _ = encode_paged_blocks_flat_async(
                                first_tensor, d_ids, self.load_workspace, e_base=self.e_base
                            )
                            decode_flat_packets_async(
                                flat_w, off_w, d_ids, first_tensor, self.layout
                            )
                            decode_paged_blocks_async(
                                self.load_workspace.encode_packets[:wc],
                                d_ids,
                                first_tensor,
                                self.layout,
                                self.load_workspace.max_packet_stride,
                            )
                    for kv_t in self.kv_caches.values():
                        if kv_t.shape[0] == 2:
                            kv_t[:, :max_warm].zero_()
                        else:
                            kv_t[:max_warm].zero_()
                self.save_stream.synchronize()
                del dummy_all

        if self.use_batch_dma and self._save_drain_thread is None:
            self._save_drain_thread = threading.Thread(
                target=self._async_batch_save_drain_loop,
                name="prismkv-zero-copy-save",
                daemon=True,
            )
            self._save_drain_thread.start()

        logger.info(
            "PrismKVWorkerEngine initialized: %d layers, raw_block=%d B, codec=%s (e_base=%s), "
            "zero_copy_batch_dma=%s, layerwise=%s, gpu_pinned=%s (%s), nvme=%s",
            self.num_layers,
            self.layout.raw_block_bytes,
            self.codec,
            "auto" if self.e_base == 0 else str(self.e_base),
            self.use_batch_dma,
            self.use_layerwise_pipelining,
            self.store.pool.is_gpu_pinned,
            self.store.pool.pin_backend,
            self.store.nvme.backend_name if self.store.nvme is not None else "disabled",
        )

    def has_inflight_save_for_any(self, keys: list[Key128Tuple]) -> bool:
        with self._telemetry_lock:
            if not self._inflight_saving_keys:
                return False
            return any(k in self._inflight_saving_keys for k in keys)

    def flush_async_saves(self) -> None:
        for ev in self.async_wave_free_evs:
            ev.wait()

    def bind_metadata(self, meta: PrismKVConnectorMetadata) -> None:
        if self._has_unwaited_kv_read and self._last_encode_ev is not None:
            torch.cuda.current_stream().wait_event(self._last_encode_ev)
            if self.load_stream is not None:
                self.load_stream.wait_event(self._last_encode_ev)
            self._has_unwaited_kv_read = False
        self._meta = meta
        self._active_loads = False
        self._save_block_ids_gpu = None
        self._current_step_saved_layers.clear()

    def clear_metadata(self) -> None:
        self._release_inflight_read_pins()
        self._meta = None
        self._active_loads = False
        self._save_block_ids_gpu = None

    def _release_inflight_read_pins(self) -> None:
        if not self._inflight_read_pins:
            return
        if self.load_stream is not None:
            self.load_stream.synchronize()
        for sid in self._inflight_read_pins:
            self.store.pool.release_pin(sid)
        self._inflight_read_pins.clear()

    def _promote_missing_from_nvme(self, bkeys: list[Key128Tuple]) -> None:
        if self.store.nvme is None:
            return
        s_layers = self.store_layers
        if int(self.store.pool.count_contiguous_multilayer_hits(bkeys, s_layers)) == len(
            bkeys
        ):
            return
        self.store.nvme.flush_reads()
        if int(self.store.pool.count_contiguous_multilayer_hits(bkeys, s_layers)) == len(
            bkeys
        ):
            return
        missing_lks = [
            make_layer_key(bk, l_idx)
            for bk in bkeys
            if not self.store.pool.has_all_layers(bk, s_layers)
            for l_idx in range(s_layers)
            if not self.store.pool.contains(make_layer_key(bk, l_idx))
        ]
        if missing_lks:
            self.store.nvme.promote_to_pool_async(self.store.pool, missing_lks, 0)
            self.store.nvme.flush_reads()

    def _start_load_zero_copy_multilayer(self, meta: PrismKVConnectorMetadata) -> None:
        assert self.load_stream is not None and self.h2d_dma is not None
        assert self.kv_layer_ptrs_u64 is not None and self.layout is not None
        assert self.ml_save_workspace is not None and self.device is not None
        assert self._h2d_srcs is not None and self._h2d_dsts is not None
        assert self._h2d_sizes is not None and self._h2d_slab_ids is not None
        assert self._pinned_load_bids is not None and self._gpu_load_bids is not None

        if self.has_inflight_save_for_any(meta.load_block_keys):
            self.flush_async_saves()

        num_blocks = len(meta.load_phys_blocks)
        s_layers = self.store_layers
        eff_stride = (
            self.max_super_stride
            if self.use_superblocks
            else self.ml_save_workspace.max_packet_stride
        )
        raw_unit = (
            self.num_layers * self.layout.raw_block_bytes
            if self.use_superblocks
            else self.layout.raw_block_bytes
        )

        if not meta.load_is_async:
            self.load_stream.wait_stream(torch.cuda.current_stream())

        all_pinned_slabs: list[np.ndarray] = []
        loaded_valid_blocks = 0

        for chunk_start in range(0, num_blocks, self.ml_load_chunk_blocks):
            chunk_end = min(num_blocks, chunk_start + self.ml_load_chunk_blocks)
            chunk_phys = meta.load_phys_blocks[chunk_start:chunk_end]
            chunk_bkeys = meta.load_block_keys[chunk_start:chunk_end]
            chunk_len = len(chunk_bkeys)

            self._promote_missing_from_nvme(chunk_bkeys)

            # Reuse GPU packet slot in strict `load_stream` order (0 CPU `.synchronize()` stall!)
            slot = self._ml_load_slot_cursor % ASYNC_LOAD_SLOTS
            self._ml_load_slot_cursor += 1
            dst_gpu_buf = self.ml_load_packets[slot]

            total_bytes, hit_cnt = self.store.pool.prepare_multilayer_h2d(
                chunk_bkeys,
                s_layers,
                int(dst_gpu_buf.data_ptr()),
                eff_stride,
                self._h2d_srcs.ctypes.data,
                self._h2d_dsts.ctypes.data,
                self._h2d_sizes.ctypes.data,
                self._h2d_slab_ids.ctypes.data,
            )

            expected_pkts = s_layers * chunk_len
            if hit_cnt < expected_pkts:
                # Self-healing path: isolate corrupted/evicted blocks & report to vLLM V1!
                if hit_cnt > 0:
                    self.store.pool.release_pins_batch(self._h2d_slab_ids.ctypes.data, hit_cnt)
                valid_phys: list[int] = []
                valid_bkeys: list[Key128Tuple] = []
                for p_id, bk in zip(chunk_phys, chunk_bkeys):
                    if self.store.pool.has_all_layers(bk, s_layers):
                        valid_phys.append(p_id)
                        valid_bkeys.append(bk)
                    else:
                        logger.warning(
                            "PrismKV self-healing: marking block %d (key=%s) for recompute",
                            p_id,
                            bk,
                        )
                        self._load_error_block_ids.add(p_id)
                if not valid_bkeys:
                    continue
                chunk_phys = valid_phys
                chunk_bkeys = valid_bkeys
                chunk_len = len(chunk_bkeys)
                total_bytes, hit_cnt = self.store.pool.prepare_multilayer_h2d(
                    chunk_bkeys,
                    s_layers,
                    int(dst_gpu_buf.data_ptr()),
                    eff_stride,
                    self._h2d_srcs.ctypes.data,
                    self._h2d_dsts.ctypes.data,
                    self._h2d_sizes.ctypes.data,
                    self._h2d_slab_ids.ctypes.data,
                )

            if hit_cnt == 0 or total_bytes == 0:
                continue

            pinned_copy = self._h2d_slab_ids[:hit_cnt].copy()
            all_pinned_slabs.append(pinned_copy)
            loaded_valid_blocks += chunk_len

            if self._load_bid_cursor + chunk_len > LOAD_BID_RING_CAP:
                self._load_bid_cursor = 0
            bid_off = self._load_bid_cursor
            self._load_bid_cursor += chunk_len
            self._pinned_load_bids[bid_off : bid_off + chunk_len].copy_(
                torch.as_tensor(chunk_phys, dtype=torch.int32)
            )

            with torch.cuda.stream(self.load_stream):
                block_ids_gpu = self._gpu_load_bids[bid_off : bid_off + chunk_len]
                block_ids_gpu.copy_(
                    self._pinned_load_bids[bid_off : bid_off + chunk_len], non_blocking=True
                )
                self.h2d_dma.submit(
                    self._h2d_dsts,
                    self._h2d_srcs,
                    self._h2d_sizes,
                    hit_cnt,
                    self.load_stream,
                )
                if self.use_superblocks:
                    decode_multilayer_superblocks_async(
                        dst_gpu_buf,
                        block_ids_gpu,
                        self.kv_layer_ptrs_u64,
                        self.layout,
                        eff_stride,
                    )
                else:
                    decode_multilayer_paged_async(
                        dst_gpu_buf,
                        block_ids_gpu,
                        self.kv_layer_ptrs_u64,
                        self.layout,
                        eff_stride,
                    )

            with self._telemetry_lock:
                self.pcie_h2d_bytes += total_bytes
                self.pcie_raw_equiv_h2d_bytes += hit_cnt * raw_unit

        merged_pins = (
            np.concatenate(all_pinned_slabs)
            if all_pinned_slabs
            else np.empty(0, dtype=np.int32)
        )
        if meta.load_is_async:
            done_ev = torch.cuda.Event(enable_timing=False)
            done_ev.record(self.load_stream)
            self._inflight_async_loads.append(
                (done_ev, merged_pins, list(meta.load_req_ids))
            )
        else:
            torch.cuda.current_stream().wait_stream(self.load_stream)
            if merged_pins.size > 0:
                self._inflight_read_pins.extend(int(x) for x in merged_pins.tolist())

        with self._telemetry_lock:
            self.loaded_blocks_count += loaded_valid_blocks
            saved_diff = max(0, self.pcie_raw_equiv_h2d_bytes - self.pcie_h2d_bytes)
        self.metrics.pcie_bytes_h2d_total._value.set(self.pcie_h2d_bytes)
        self.metrics.pcie_bytes_saved_total.labels(direction="h2d")._value.set(saved_diff)

    def start_load_kv(self, _forward_context: ForwardContext) -> None:
        meta = self._meta
        if meta is None or not meta.has_loads or self.layout is None or self.device is None:
            self._active_loads = False
            return

        if self.use_batch_dma:
            self._active_loads = False
            self._start_load_zero_copy_multilayer(meta)
            return

        # Fallback coalesced flat DMA path (`codec == 'raw'` or layerwise mode)
        self.flush_async_saves()
        assert self.load_stream is not None and self.load_workspace is not None
        assert self.pinned_load_flat is not None and self.pinned_load_offsets is not None
        num_blocks = len(meta.load_phys_blocks)
        ws = self.load_workspace
        flat_cap = int(self.pinned_load_flat.shape[1])

        self._promote_missing_from_nvme(meta.load_block_keys)
        if not meta.load_is_async:
            self.load_stream.wait_stream(torch.cuda.current_stream())
        block_ids_gpu = torch.tensor(
            meta.load_phys_blocks, dtype=torch.int32, device=self.device
        )

        self._active_loads = self.use_layerwise_pipelining and not meta.load_is_async
        for layer_name in self.layer_names:
            l_idx = self.layer_to_idx[layer_name]
            kv_tensor = self.kv_caches[layer_name]

            for chunk_start in range(0, num_blocks, self.max_batch_blocks):
                chunk_end = min(num_blocks, chunk_start + self.max_batch_blocks)
                chunk_len = chunk_end - chunk_start
                sub_block_ids = block_ids_gpu[chunk_start:chunk_end]
                chunk_bkeys = meta.load_block_keys[chunk_start:chunk_end]
                layer_keys = [make_layer_key(bk, l_idx) for bk in chunk_bkeys]

                slot = self._load_slot_cursor % SAVE_RING_SLOTS
                self._load_slot_cursor += 1
                if self._load_slot_busy[slot]:
                    self.load_bounce_events[slot].synchronize()
                    self._load_slot_busy[slot] = False

                total_bytes, hit_cnt = self.store.pool.gather_batch_contiguous(
                    layer_keys,
                    self.pinned_load_flat[slot].data_ptr(),
                    flat_cap,
                    self.pinned_load_offsets[slot].data_ptr(),
                )
                if hit_cnt < chunk_len and l_idx == 0:
                    for i in range(chunk_len):
                        if int(self.pinned_load_offsets[slot, i].item()) < 0:
                            self._load_error_block_ids.add(
                                meta.load_phys_blocks[chunk_start + i]
                            )
                if hit_cnt == 0 or total_bytes == 0:
                    continue

                with torch.cuda.stream(self.load_stream):
                    ws.flat_decode_buf[:total_bytes].copy_(
                        self.pinned_load_flat[slot, :total_bytes], non_blocking=True
                    )
                    if self.codec == "bitplane":
                        valid_idx = (
                            list(range(chunk_len))
                            if hit_cnt == chunk_len
                            else [
                                i
                                for i in range(chunk_len)
                                if int(self.pinned_load_offsets[slot, i].item()) >= 0
                            ]
                        )
                        ws.decode_offsets_gpu[: len(valid_idx)].copy_(
                            self.pinned_load_offsets[slot, valid_idx], non_blocking=True
                        )
                        self.load_bounce_events[slot].record(self.load_stream)
                        self._load_slot_busy[slot] = True
                        decode_flat_packets_async(
                            ws.flat_decode_buf,
                            ws.decode_offsets_gpu[: len(valid_idx)],
                            sub_block_ids[valid_idx],
                            kv_tensor,
                            self.layout,
                        )
                    else:
                        self.load_bounce_events[slot].record(self.load_stream)
                        self._load_slot_busy[slot] = True
                        active_ids = (
                            sub_block_ids
                            if hit_cnt == chunk_len
                            else sub_block_ids[
                                [
                                    i
                                    for i in range(chunk_len)
                                    if int(self.pinned_load_offsets[slot, i].item()) >= 0
                                ]
                            ]
                        )
                        raw_mat = ws.flat_decode_buf[
                            : hit_cnt * self.layout.raw_block_bytes
                        ].view(hit_cnt, self.layout.raw_block_bytes)
                        _scatter_raw_paged_blocks(
                            raw_mat, active_ids, kv_tensor, self.layout
                        )

                with self._telemetry_lock:
                    self.pcie_h2d_bytes += total_bytes
                    self.pcie_raw_equiv_h2d_bytes += hit_cnt * self.layout.raw_block_bytes

            if self._active_loads:
                self.layer_load_events[layer_name].record(self.load_stream)

        if meta.load_is_async:
            done_ev = torch.cuda.Event(enable_timing=False)
            done_ev.record(self.load_stream)
            self._inflight_async_loads.append(
                (done_ev, np.empty(0, dtype=np.int32), list(meta.load_req_ids))
            )
        elif not self.use_layerwise_pipelining:
            torch.cuda.current_stream().wait_stream(self.load_stream)

        with self._telemetry_lock:
            self.loaded_blocks_count += num_blocks

    def poll_finished_loads(self) -> set[str] | None:
        if not self._inflight_async_loads:
            return None
        done_reqs: set[str] = set()
        remaining: list[tuple[torch.cuda.Event, np.ndarray, list[str]]] = []
        for idx, (ev, pinned_slabs, req_ids) in enumerate(self._inflight_async_loads):
            if ev.query():
                if pinned_slabs.size > 0:
                    self.store.pool.release_pins_batch(
                        pinned_slabs.ctypes.data, int(pinned_slabs.size)
                    )
                done_reqs.update(req_ids)
            else:
                remaining.extend(self._inflight_async_loads[idx:])
                break
        self._inflight_async_loads = remaining
        return done_reqs or None

    def pop_load_error_blocks(self) -> set[int]:
        if not self._load_error_block_ids:
            return set()
        out = set(self._load_error_block_ids)
        self._load_error_block_ids.clear()
        return out

    def wait_for_layer_load(self, layer_name: str) -> None:
        if not self._active_loads:
            return
        ev = self.layer_load_events.get(layer_name)
        if ev is not None:
            t0 = time.perf_counter()
            torch.cuda.current_stream().wait_event(ev)
            elapsed_us = (time.perf_counter() - t0) * 1e6
            self.metrics.layer_load_wait_us.observe(elapsed_us)

    def _async_batch_save_drain_loop(self) -> None:
        """Zero-copy background committer: 1 `cuMemcpyBatchAsync` directly into C++ slabs + CRC32C."""
        if self.device is not None:
            torch.cuda.set_device(self.device)
        assert self.ml_save_workspace is not None
        s_layers = self.store_layers
        max_wave_pkts = s_layers * self.async_save_max_blocks
        d2h_dsts = np.empty(max_wave_pkts, dtype=np.uint64)
        d2h_srcs = np.empty(max_wave_pkts, dtype=np.uint64)
        d2h_sizes = np.empty(max_wave_pkts, dtype=np.uint64)
        d2h_slabs = np.empty(max_wave_pkts, dtype=np.int32)

        while True:
            job = self._save_queue.get()
            if job is None:
                break
            wave: int = job["wave"]
            bkeys: list[Key128Tuple] = job["block_keys"]
            sids: list[str] = job["session_ids"]
            try:
                assert self.d2h_stream is not None and self.d2h_dma is not None
                assert self.async_wave_packets_gpu is not None
                assert self.async_wave_sizes_cpu is not None and self.layout is not None

                self.async_wave_encode_evs[wave].synchronize()

                count = len(bkeys)
                eff_stride = (
                    self.max_super_stride
                    if self.use_superblocks
                    else self.ml_save_workspace.max_packet_stride
                )
                raw_unit = (
                    self.num_layers * self.layout.raw_block_bytes
                    if self.use_superblocks
                    else self.layout.raw_block_bytes
                )
                sh_list = [compute_session_hash(sid) for sid in sids]

                tot_bytes, alloc_cnt = self.store.pool.prepare_multilayer_d2h(
                    bkeys,
                    s_layers,
                    sh_list,
                    self.async_wave_sizes_cpu[wave].data_ptr(),
                    int(self.async_wave_packets_gpu[wave].data_ptr()),
                    eff_stride,
                    0,
                    d2h_dsts.ctypes.data,
                    d2h_srcs.ctypes.data,
                    d2h_sizes.ctypes.data,
                    d2h_slabs.ctypes.data,
                )

                if alloc_cnt > 0 and tot_bytes > 0:
                    with torch.cuda.stream(self.d2h_stream):
                        self.d2h_dma.submit(
                            d2h_dsts,
                            d2h_srcs,
                            d2h_sizes,
                            alloc_cnt,
                            self.d2h_stream,
                        )
                    self.d2h_stream.synchronize()
                    self.store.pool.commit_batch_d2h(
                        d2h_slabs.ctypes.data,
                        d2h_sizes.ctypes.data,
                        alloc_cnt,
                        0,
                        True,
                    )

                by_sess: dict[str, list[Key128Tuple]] = {}
                for bk, sid in zip(bkeys, sids):
                    by_sess.setdefault(sid, []).append(bk)
                for sid, keys in by_sess.items():
                    self.store.register_session_blocks(sid, keys)

                fully_stored = (
                    list(bkeys)
                    if alloc_cnt == s_layers * count
                    else [
                        bk
                        for bk in bkeys
                        if self.store.pool.has_all_layers(bk, s_layers)
                    ]
                )

                with self._telemetry_lock:
                    if tot_bytes > 0:
                        self.pcie_d2h_bytes += tot_bytes
                        self.pcie_raw_equiv_d2h_bytes += alloc_cnt * raw_unit
                    if fully_stored:
                        self._newly_stored_keys.update(fully_stored)
                        self.saved_blocks_count += len(fully_stored)
                        self.metrics.saved_blocks_total.labels(codec=self.codec).inc(
                            len(fully_stored)
                        )
                    saved_diff = max(0, self.pcie_raw_equiv_d2h_bytes - self.pcie_d2h_bytes)
                    self.metrics.pcie_bytes_d2h_total._value.set(self.pcie_d2h_bytes)
                    self.metrics.pcie_bytes_saved_total.labels(direction="d2h")._value.set(
                        saved_diff
                    )
                self.metrics.dram_free_slabs.set(self.store.pool.stats().free_slabs)
                if self.store.nvme is not None:
                    self.metrics.nvme_used_slots.set(self.store.nvme.stats().used_slots)
            except Exception as exc:  # noqa: BLE001
                logger.error("PrismKV zero-copy save wave error: %s", exc)
            finally:
                with self._telemetry_lock:
                    for bk in bkeys:
                        rem = self._inflight_saving_keys.get(bk, 1) - 1
                        if rem <= 0:
                            self._inflight_saving_keys.pop(bk, None)
                        else:
                            self._inflight_saving_keys[bk] = rem
                self.async_wave_free_evs[wave].set()

    def _launch_zero_copy_save_wave(
        self,
        sub_ids: torch.Tensor,
        bkeys: list[Key128Tuple],
        sids: list[str],
    ) -> None:
        assert self.save_stream is not None and self.ml_save_workspace is not None
        assert self.kv_layer_ptrs_u64 is not None
        assert self.async_wave_packets_gpu is not None
        assert self.async_wave_sizes_gpu is not None
        assert self.async_wave_sizes_cpu is not None

        wave = self._save_wave_cursor % ASYNC_SAVE_WAVES
        self._save_wave_cursor += 1
        self.async_wave_free_evs[wave].wait()
        self.async_wave_free_evs[wave].clear()

        total_pkts = self.store_layers * len(bkeys)
        with self._telemetry_lock:
            for bk in bkeys:
                self._inflight_saving_keys[bk] = self._inflight_saving_keys.get(bk, 0) + 1

        with torch.cuda.stream(self.save_stream):
            self.save_stream.wait_stream(torch.cuda.current_stream())
            if self.use_superblocks:
                _, sz_gpu = encode_multilayer_superblocks_async(
                    self.kv_layer_ptrs_u64,
                    sub_ids,
                    self.ml_save_workspace,
                    self.async_wave_packets_gpu[wave],
                    self.async_wave_sizes_gpu[wave],
                    self.max_super_stride,
                    e_base=self.e_base,
                )
            else:
                _, sz_gpu = encode_multilayer_paged_async(
                    self.kv_layer_ptrs_u64,
                    sub_ids,
                    self.ml_save_workspace,
                    out_packets_buf=self.async_wave_packets_gpu[wave],
                    out_sizes_gpu=self.async_wave_sizes_gpu[wave],
                    e_base=self.e_base,
                )
            self.async_wave_sizes_cpu[wave, :total_pkts].copy_(sz_gpu, non_blocking=True)
            self.async_wave_encode_evs[wave].record(self.save_stream)

        self._last_encode_ev = self.async_wave_encode_evs[wave]
        self._has_unwaited_kv_read = True
        self._save_queue.put(
            {
                "wave": wave,
                "block_keys": list(bkeys),
                "session_ids": list(sids),
            }
        )

    def _kick_d2h_for_slot(self, slot: int) -> None:
        pending = self.save_ring_pending[slot]
        if pending is None or pending["stage"] != "encoding":
            return
        assert self.d2h_stream is not None and self.pinned_save_flat is not None
        assert self.pinned_save_total_bytes is not None and self.layout is not None

        self.save_encode_events[slot].synchronize()
        ws = self.save_ring[slot]
        count: int = len(pending["block_keys"])
        tot_bytes = (
            int(self.pinned_save_total_bytes[slot, 0].item())
            if self.codec == "bitplane"
            else count * self.layout.raw_block_bytes
        )
        pending["tot_bytes"] = tot_bytes
        if tot_bytes > 0:
            with torch.cuda.stream(self.d2h_stream):
                self.pinned_save_flat[slot, :tot_bytes].copy_(
                    ws.flat_encode_buf[:tot_bytes], non_blocking=True
                )
                self.save_d2h_events[slot].record(self.d2h_stream)
        pending["stage"] = "transferring"

    def _commit_save_ring_slot(self, slot: int) -> None:
        pending = self.save_ring_pending[slot]
        if pending is None:
            return
        if pending["stage"] == "encoding":
            self._kick_d2h_for_slot(slot)

        assert self.pinned_save_flat is not None and self.pinned_save_offsets is not None
        assert self.pinned_save_sizes is not None and self.layout is not None

        tot_bytes: int = pending["tot_bytes"]
        if tot_bytes > 0:
            self.save_d2h_events[slot].synchronize()

        l_idx: int = pending["layer_idx"]
        bkeys: list[Key128Tuple] = pending["block_keys"]
        sids: list[str] = pending["session_ids"]
        count = len(bkeys)

        if count > 0 and tot_bytes > 0:
            layer_keys = [make_layer_key(bk, l_idx) for bk in bkeys]
            sh_list = [compute_session_hash(sid) for sid in sids]
            mode_flag = 0 if self.codec == "bitplane" else 1

            _, stored_cnt = self.store.pool.store_batch_flat(
                layer_keys,
                sh_list,
                self.pinned_save_flat[slot].data_ptr(),
                self.pinned_save_offsets[slot].data_ptr(),
                self.pinned_save_sizes[slot].data_ptr(),
                mode_flag,
            )
            with self._telemetry_lock:
                self.pcie_d2h_bytes += tot_bytes
                self.pcie_raw_equiv_d2h_bytes += count * self.layout.raw_block_bytes
                if stored_cnt > 0:
                    for bk, lk in zip(bkeys, layer_keys):
                        if stored_cnt == count or self.store.pool.contains(lk):
                            done_layers = self._current_step_saved_layers.get(bk, 0) + 1
                            self._current_step_saved_layers[bk] = done_layers
                            if done_layers == self.num_layers:
                                self._newly_stored_keys.add(bk)
                                self.saved_blocks_count += 1
                                self.metrics.saved_blocks_total.labels(codec=self.codec).inc()

        self.save_ring_pending[slot] = None

    def _enqueue_layer_save(
        self,
        l_idx: int,
        kv_layer: torch.Tensor,
        comp_ev: torch.cuda.Event | None,
    ) -> None:
        meta = self._meta
        assert meta is not None and self.layout is not None and self.device is not None
        assert self.save_stream is not None and self.pinned_save_offsets is not None
        assert self.pinned_save_sizes is not None and self.pinned_save_total_bytes is not None

        total_save = len(meta.save_phys_blocks)
        if self._save_block_ids_gpu is None:
            self._save_block_ids_gpu = torch.tensor(
                meta.save_phys_blocks, dtype=torch.int32, device=self.device
            )

        for chunk_start in range(0, total_save, self.max_batch_blocks):
            chunk_end = min(total_save, chunk_start + self.max_batch_blocks)
            chunk_len = chunk_end - chunk_start
            slot = self._save_slot_cursor % SAVE_RING_SLOTS
            self._save_slot_cursor += 1

            prev2 = (slot - 2) % SAVE_RING_SLOTS
            if (
                self.save_ring_pending[prev2] is not None
                and self.save_ring_pending[prev2]["stage"] == "encoding"
            ):
                self._kick_d2h_for_slot(prev2)

            if self.save_ring_pending[slot] is not None:
                self._commit_save_ring_slot(slot)

            ws = self.save_ring[slot]
            sub_ids = self._save_block_ids_gpu[chunk_start:chunk_end]

            with torch.cuda.stream(self.save_stream):
                if comp_ev is not None:
                    self.save_stream.wait_event(comp_ev)
                if self.codec == "bitplane":
                    _, off_gpu, sz_gpu, tot_gpu = encode_paged_blocks_flat_async(
                        kv_layer, sub_ids, ws, e_base=self.e_base
                    )
                    self.pinned_save_offsets[slot, :chunk_len].copy_(
                        off_gpu, non_blocking=True
                    )
                    self.pinned_save_sizes[slot, :chunk_len].copy_(
                        sz_gpu, non_blocking=True
                    )
                    self.pinned_save_total_bytes[slot, :1].copy_(
                        tot_gpu, non_blocking=True
                    )
                else:
                    raw_b = self.layout.raw_block_bytes
                    raw_mat = ws.flat_encode_buf[: chunk_len * raw_b].view(
                        chunk_len, raw_b
                    )
                    _gather_raw_paged_blocks(kv_layer, sub_ids, self.layout, raw_mat)
                    for i in range(chunk_len):
                        self.pinned_save_offsets[slot, i] = i * raw_b
                        self.pinned_save_sizes[slot, i] = raw_b
                self.save_encode_events[slot].record(self.save_stream)

            self.save_ring_pending[slot] = {
                "stage": "encoding",
                "tot_bytes": 0,
                "seq": self._save_slot_cursor,
                "layer_idx": l_idx,
                "block_keys": meta.save_block_keys[chunk_start:chunk_end],
                "session_ids": meta.save_session_ids[chunk_start:chunk_end],
            }

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        _attn_metadata: AttentionMetadata,
    ) -> None:
        if not self.use_layerwise_pipelining:
            return
        meta = self._meta
        if meta is None or not meta.has_saves or self.layout is None or self.device is None:
            return
        l_idx = self.layer_to_idx.get(layer_name)
        if l_idx is None:
            return
        comp_ev = self.layer_compute_events[l_idx]
        comp_ev.record(torch.cuda.current_stream())
        self._enqueue_layer_save(l_idx, kv_layer, comp_ev)

    def wait_for_save(self) -> None:
        self._release_inflight_read_pins()
        meta = self._meta
        if meta is None or not meta.has_saves or self.save_stream is None or self.device is None:
            return

        if self.use_batch_dma:
            all_ids_gpu = torch.tensor(
                meta.save_phys_blocks, dtype=torch.int32, device=self.device
            )
            total_save = len(meta.save_phys_blocks)
            for w_start in range(0, total_save, self.async_save_max_blocks):
                w_end = min(total_save, w_start + self.async_save_max_blocks)
                self._launch_zero_copy_save_wave(
                    all_ids_gpu[w_start:w_end],
                    meta.save_block_keys[w_start:w_end],
                    meta.save_session_ids[w_start:w_end],
                )
            return

        if not self.use_layerwise_pipelining:
            self.save_stream.wait_stream(torch.cuda.current_stream())
            for l_idx, layer_name in enumerate(self.layer_names):
                self._enqueue_layer_save(l_idx, self.kv_caches[layer_name], None)

        active_slots = sorted(
            (s for s in range(SAVE_RING_SLOTS) if self.save_ring_pending[s] is not None),
            key=lambda s: int(self.save_ring_pending[s]["seq"]),  # type: ignore[index]
        )
        for slot in active_slots:
            self._kick_d2h_for_slot(slot)
        for slot in active_slots:
            self._commit_save_ring_slot(slot)

        by_sess: dict[str, list[Key128Tuple]] = {}
        for bk, sid in zip(meta.save_block_keys, meta.save_session_ids):
            if bk in self._newly_stored_keys or self.store.pool.contains(make_layer_key(bk, 0)):
                by_sess.setdefault(sid, []).append(bk)
        for sid, keys in by_sess.items():
            self.store.register_session_blocks(sid, keys)

    def collect_stats(self) -> PrismKVConnectorStats | None:
        with self._telemetry_lock:
            d_load = self.loaded_blocks_count - self._prev_stat_loaded
            d_save = self.saved_blocks_count - self._prev_stat_saved
            total_xfer = self.pcie_h2d_bytes + self.pcie_d2h_bytes
            total_raw = self.pcie_raw_equiv_h2d_bytes + self.pcie_raw_equiv_d2h_bytes
            cur_saved_bytes = max(0, total_raw - total_xfer)
            d_bytes_saved = cur_saved_bytes - self._prev_stat_bytes_saved

            self._prev_stat_loaded = self.loaded_blocks_count
            self._prev_stat_saved = self.saved_blocks_count
            self._prev_stat_bytes_saved = cur_saved_bytes

        if d_load == 0 and d_save == 0 and d_bytes_saved == 0:
            return None

        st = PrismKVConnectorStats()
        st.inc_counter(PrismKVMetricName.LOADED_BLOCKS, d_load)
        st.inc_counter(PrismKVMetricName.SAVED_BLOCKS, d_save)
        st.inc_counter(PrismKVMetricName.PCIE_BYTES_SAVED, d_bytes_saved)

        comp_ratio = round((total_raw / total_xfer), 4) if total_xfer > 0 else 1.0
        st.set_gauge(PrismKVMetricName.COMPRESSION_RATIO, comp_ratio)
        st.set_gauge(PrismKVMetricName.DRAM_READY_SLABS, self.store.pool.stats().ready_slabs)

        if self.store.nvme is not None:
            nst = self.store.nvme.stats()
            d_reads = int(nst.reads_completed) - self._prev_stat_nvme_reads
            d_crc = int(nst.crc_errors) - self._prev_stat_crc_errors
            self._prev_stat_nvme_reads = int(nst.reads_completed)
            self._prev_stat_crc_errors = int(nst.crc_errors)
            st.inc_counter(PrismKVMetricName.NVME_PROMOTIONS, d_reads)
            st.inc_counter(PrismKVMetricName.CRC_ERRORS, d_crc)
            st.set_gauge(PrismKVMetricName.NVME_USED_SLOTS, int(nst.used_slots))
        return st

    def pop_worker_meta(self) -> PrismKVWorkerMetadata | None:
        with self._telemetry_lock:
            if not self._newly_stored_keys:
                return None
            out = PrismKVWorkerMetadata(stored_block_keys=set(self._newly_stored_keys))
            self._newly_stored_keys.clear()
            return out

    def _start_sideband_server(self) -> None:
        sock_path = self.sideband_sock
        os.makedirs(os.path.dirname(os.path.abspath(sock_path)), exist_ok=True)
        try:
            if os.path.exists(sock_path):
                os.unlink(sock_path)
        except OSError:
            pass

        def _serve() -> None:
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(sock_path)
            srv.listen(64)
            srv.settimeout(0.25)
            try:
                while not self._ipc_stop.is_set():
                    try:
                        conn, _ = srv.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    with conn:
                        try:
                            data = b""
                            while not data.endswith(b"\n"):
                                chunk = conn.recv(65536)
                                if not chunk:
                                    break
                                data += chunk
                            if not data:
                                continue
                            req = json.loads(data.decode("utf-8"))
                            resp = self._handle_sideband_cmd(req)
                            conn.sendall(json.dumps(resp).encode("utf-8") + b"\n")
                        except (OSError, ValueError, KeyError, RuntimeError) as exc:
                            conn.sendall(
                                json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                                + b"\n"
                            )
            finally:
                srv.close()
                try:
                    if os.path.exists(sock_path):
                        os.unlink(sock_path)
                except OSError:
                    pass

        self._ipc_thread = threading.Thread(
            target=_serve, name="prismkv-sideband-ipc", daemon=True
        )
        self._ipc_thread.start()

    def _handle_sideband_cmd(self, req: dict[str, Any]) -> dict[str, Any]:
        action = str(req.get("action", ""))
        sid = str(req.get("session_id", ""))
        if action in ("tool_wait", "prewarm", "stats"):
            self.flush_async_saves()
        if action == "tool_wait":
            demoted = self.store.mark_session_tool_waiting(sid)
            return {"ok": True, "demoted_slabs": demoted}
        if action == "prewarm":
            promoted = self.store.prewarm_session(sid, max(1, self.store_layers))
            if promoted > 0:
                self.metrics.nvme_promotions_total.labels(trigger="prewarm").inc(promoted)
            return {"ok": True, "promoted_layer_blocks": promoted}
        if action == "query_blocks":
            keys_raw = [(int(hi), int(lo)) for hi, lo in req.get("keys", [])]
            if self.has_inflight_save_for_any(keys_raw):
                self.flush_async_saves()
            sh = compute_session_hash(sid)
            matched_dram, matched_nvme = self.store.query_contiguous_hits(
                keys_raw,
                max(1, self.store_layers),
                promote_if_nvme=True,
                session_hash=sh,
            )
            return {
                "ok": True,
                "matched_dram": matched_dram,
                "matched_nvme": matched_nvme,
            }
        if action == "stats":
            with self._telemetry_lock:
                total_xfer = self.pcie_h2d_bytes + self.pcie_d2h_bytes
                total_raw = self.pcie_raw_equiv_h2d_bytes + self.pcie_raw_equiv_d2h_bytes
                comp_ratio = (total_raw / total_xfer) if total_xfer > 0 else 1.0
                return {
                    "ok": True,
                    "codec": self.codec,
                    "e_base": "auto" if self.e_base == 0 else self.e_base,
                    "zero_copy_batch_dma": self.use_batch_dma,
                    "superblocks": self.use_superblocks,
                    "num_layers": self.num_layers,
                    "loaded_blocks": self.loaded_blocks_count,
                    "saved_blocks": self.saved_blocks_count,
                    "pcie_h2d_bytes": self.pcie_h2d_bytes,
                    "pcie_d2h_bytes": self.pcie_d2h_bytes,
                    "pcie_raw_equiv_h2d_bytes": self.pcie_raw_equiv_h2d_bytes,
                    "pcie_raw_equiv_d2h_bytes": self.pcie_raw_equiv_d2h_bytes,
                    "pcie_bytes_saved": max(0, total_raw - total_xfer),
                    "effective_compression_ratio": round(comp_ratio, 4),
                    "storage": self.store.snapshot_stats(),
                }
        return {"ok": True, "action": action}

    def shutdown(self) -> None:
        self.flush_async_saves()
        self._save_queue.put(None)
        if self._save_drain_thread is not None and self._save_drain_thread.is_alive():
            self._save_drain_thread.join(timeout=2.0)
        if self.load_stream is not None and self._inflight_async_loads:
            self.load_stream.synchronize()
            for _ev, pinned_slabs, _reqs in self._inflight_async_loads:
                if pinned_slabs.size > 0:
                    self.store.pool.release_pins_batch(
                        pinned_slabs.ctypes.data, int(pinned_slabs.size)
                    )
            self._inflight_async_loads.clear()
        self._ipc_stop.set()
        if self._ipc_thread is not None and self._ipc_thread.is_alive():
            self._ipc_thread.join(timeout=1.5)
        self._release_inflight_read_pins()
        self.store.close()


class PrismKVSchedulerManager:
    """Scheduler-side async KV load orchestrator, HMA integration, and Dirty-Delta planner."""

    def __init__(self, vllm_config: VllmConfig, extra: dict[str, Any]):
        self.vllm_config = vllm_config
        self.block_size = vllm_config.cache_config.block_size
        tp_size = getattr(vllm_config.parallel_config, "tensor_parallel_size", 1)
        base_model_tag = str(vllm_config.model_config.model)
        self.model_tag = f"{base_model_tag}:tp_sz={tp_size}" if tp_size > 1 else base_model_tag
        self.sideband_sock = str(extra.get("sideband_sock", "") or "")
        self.save_decode_blocks = bool(extra.get("save_decode_blocks", True))
        self.enable_async_load = bool(
            extra.get("async_load", not bool(extra.get("use_layerwise_pipelining", False)))
        )
        self.metrics = PrismKVMetrics()

        self._gpu_block_pool: BlockPool | None = None
        self._known_blocks_mp: set[Key128Tuple] = set()
        self._pending_loads: dict[str, _PendingLoadPlan] = {}
        self._reqs_to_async_load: dict[str, _AsyncLoadReqState] = {}
        self._completed_async_end_block: dict[str, int] = {}
        self._unfinished_requests: dict[str, Request] = {}
        self._active_trackers: dict[str, _ActiveReqTracker] = {}
        self._last_hit_sources: dict[str, tuple[int, int]] = {}

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        self._gpu_block_pool = gpu_block_pool

    def _cleanup_async_load_req(self, req_id: str) -> None:
        state = self._reqs_to_async_load.pop(req_id, None)
        if state is not None and self._gpu_block_pool is not None and state.phys_blocks:
            self._gpu_block_pool.free_blocks(
                [self._gpu_block_pool.blocks[bid] for bid in state.phys_blocks]
            )

    def _query_contiguous_hits(
        self,
        candidate_keys: list[Key128Tuple],
        session_id: str,
    ) -> tuple[int, int]:
        if not candidate_keys:
            return 0, 0

        if _INPROC_WORKER_REF is not None and _INPROC_WORKER_REF.num_layers > 0:
            if _INPROC_WORKER_REF.has_inflight_save_for_any(candidate_keys):
                _INPROC_WORKER_REF.flush_async_saves()
            sh = compute_session_hash(session_id)
            return _INPROC_WORKER_REF.store.query_contiguous_hits(
                candidate_keys,
                _INPROC_WORKER_REF.store_layers,
                promote_if_nvme=True,
                session_hash=sh,
            )

        if self.sideband_sock and os.path.exists(self.sideband_sock):
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
                    cli.settimeout(0.2)
                    cli.connect(self.sideband_sock)
                    payload = json.dumps(
                        {
                            "action": "query_blocks",
                            "session_id": session_id,
                            "keys": [[k[0], k[1]] for k in candidate_keys],
                        }
                    ).encode("utf-8") + b"\n"
                    cli.sendall(payload)
                    raw = b""
                    while not raw.endswith(b"\n"):
                        chunk = cli.recv(16384)
                        if not chunk:
                            break
                        raw += chunk
                    if raw:
                        resp = json.loads(raw.decode("utf-8"))
                        if resp.get("ok"):
                            return int(resp["matched_dram"]), int(resp["matched_nvme"])
            except OSError:
                pass

        dram_cnt = 0
        for bk in candidate_keys:
            if bk in self._known_blocks_mp:
                dram_cnt += 1
            else:
                break
        return dram_cnt, 0

    def _block_exists_anywhere(self, bk: Key128Tuple) -> bool:
        if bk in self._known_blocks_mp:
            if _INPROC_WORKER_REF is None or _INPROC_WORKER_REF.num_layers == 0:
                return True
            if _INPROC_WORKER_REF.has_inflight_save_for_any([bk]):
                return True
        if _INPROC_WORKER_REF is not None and _INPROC_WORKER_REF.num_layers > 0:
            in_dram, in_nvme = _INPROC_WORKER_REF.store.has_full_block(
                bk, _INPROC_WORKER_REF.store_layers, promote_if_nvme=False
            )
            return in_dram or in_nvme
        return bk in self._known_blocks_mp

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        total_tokens = request.num_tokens
        if total_tokens <= 1:
            return 0, False

        max_matchable_tokens = ((total_tokens - 1) // self.block_size) * self.block_size
        if num_computed_tokens >= max_matchable_tokens:
            return 0, False

        lora_id = request.lora_request.lora_int_id if request.lora_request else 0
        all_tokens = list(request.all_token_ids[:max_matchable_tokens])
        bkeys = compute_prefix_block_hashes(
            all_tokens, self.block_size, self.model_tag, lora_id
        )
        start_b = num_computed_tokens // self.block_size
        if start_b >= len(bkeys):
            return 0, False

        sid = _extract_session_id(request, bkeys)
        dram_b, nvme_b = self._query_contiguous_hits(bkeys[start_b:], sid)
        matched_b = dram_b + nvme_b
        if matched_b <= 0:
            return 0, False

        end_b = start_b + matched_b
        new_tokens = matched_b * self.block_size
        self._pending_loads[request.request_id] = _PendingLoadPlan(
            start_block=start_b,
            end_block=end_b,
            block_keys=bkeys[start_b:end_b],
            from_nvme_blocks=nvme_b,
        )
        self._last_hit_sources[request.request_id] = (
            dram_b * self.block_size,
            nvme_b * self.block_size,
        )
        if dram_b > 0:
            self.metrics.matched_tokens_total.labels(tier="dram").inc(dram_b * self.block_size)
        if nvme_b > 0:
            self.metrics.matched_tokens_total.labels(tier="nvme").inc(nvme_b * self.block_size)
            self.metrics.nvme_promotions_total.labels(trigger="reactive_hit").inc(nvme_b)

        return new_tokens, self.enable_async_load

    def get_external_cache_hit_sources(
        self,
        request: Request,
        num_external_tokens: int,
    ) -> dict[CacheHitSource, int]:
        if num_external_tokens <= 0:
            return {}
        dram_t, nvme_t = self._last_hit_sources.pop(
            request.request_id, (num_external_tokens, 0)
        )
        if dram_t + nvme_t != num_external_tokens:
            return {CacheHitSource.HOST: num_external_tokens}
        out: dict[CacheHitSource, int] = {}
        if dram_t > 0:
            out[CacheHitSource.HOST] = dram_t
        if nvme_t > 0:
            out[CacheHitSource.DISK] = nvme_t
        return out

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        req_id = request.request_id
        self._unfinished_requests[req_id] = request
        if num_external_tokens <= 0:
            self._pending_loads.pop(req_id, None)
            self._last_hit_sources.pop(req_id, None)
            return

        if not self.enable_async_load:
            return

        plan = self._pending_loads.pop(req_id, None)
        if plan is None:
            return

        n_ext_blocks = num_external_tokens // self.block_size
        if n_ext_blocks <= 0:
            return

        block_ids_by_group = blocks.get_block_ids()
        all_gpu_ids = list(block_ids_by_group[0])
        sb = plan.start_block
        eb = min(sb + n_ext_blocks, len(all_gpu_ids))
        phys_blocks = all_gpu_ids[sb:eb]
        load_keys = plan.block_keys[: len(phys_blocks)]
        if not phys_blocks:
            return

        if self._gpu_block_pool is not None:
            self._gpu_block_pool.touch(
                [self._gpu_block_pool.blocks[bid] for bid in phys_blocks]
            )

        self._known_blocks_mp.update(load_keys)
        self._reqs_to_async_load[req_id] = _AsyncLoadReqState(
            req_id=req_id,
            end_block=eb,
            phys_blocks=phys_blocks,
            block_keys=load_keys,
            dispatched=False,
        )

    def _plan_dirty_delta_saves(
        self,
        tracker: _ActiveReqTracker,
        token_ids: list[int],
        meta: PrismKVConnectorMetadata,
    ) -> None:
        full_blocks = min(len(token_ids) // self.block_size, len(tracker.allocated_blocks))
        if full_blocks <= tracker.archived_blocks:
            return

        bkeys = compute_prefix_block_hashes(
            token_ids[: full_blocks * self.block_size],
            self.block_size,
            self.model_tag,
            tracker.lora_id,
        )
        for b_idx in range(tracker.archived_blocks, full_blocks):
            bk = bkeys[b_idx]
            if self._block_exists_anywhere(bk):
                self.metrics.skipped_clean_blocks_total.inc()
                continue
            meta.save_phys_blocks.append(tracker.allocated_blocks[b_idx])
            meta.save_block_keys.append(bk)
            meta.save_session_ids.append(tracker.session_id)
            self._known_blocks_mp.add(bk)

        tracker.archived_blocks = full_blocks

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        meta = PrismKVConnectorMetadata()

        for fin_id in scheduler_output.finished_req_ids:
            self._cleanup_async_load_req(fin_id)
            self._completed_async_end_block.pop(fin_id, None)
            self._active_trackers.pop(fin_id, None)
            self._unfinished_requests.pop(fin_id, None)
            self._pending_loads.pop(fin_id, None)
            self._last_hit_sources.pop(fin_id, None)

        # 0. Dispatch queued async loads (`WAITING_FOR_REMOTE_KVS`) concurrently with compute!
        for req_id, astate in self._reqs_to_async_load.items():
            if astate.dispatched:
                continue
            astate.dispatched = True
            meta.load_is_async = True
            meta.load_phys_blocks.extend(astate.phys_blocks)
            meta.load_block_keys.extend(astate.block_keys)
            meta.load_req_ids.append(req_id)

        # 1. Newly scheduled requests
        for new_req in scheduler_output.scheduled_new_reqs:
            req_id = new_req.req_id
            alloc_blocks = (
                list(new_req.block_ids[0])
                if isinstance(new_req.block_ids, (tuple, list))
                and len(new_req.block_ids) > 0
                and isinstance(new_req.block_ids[0], list)
                else list(new_req.block_ids)  # type: ignore[arg-type]
            )
            req_obj = self._unfinished_requests.get(req_id)
            lora_id = new_req.lora_request.lora_int_id if new_req.lora_request else 0

            num_sched = scheduler_output.num_scheduled_tokens.get(req_id, 0)
            total_computed_after_step = new_req.num_computed_tokens + num_sched
            full_tokens = (
                list(req_obj.all_token_ids[:total_computed_after_step])
                if req_obj is not None
                else list((new_req.prompt_token_ids or [])[:total_computed_after_step])
            )
            bkeys_preview = compute_prefix_block_hashes(
                full_tokens, self.block_size, self.model_tag, lora_id
            )
            sid = (
                _extract_session_id(req_obj, bkeys_preview)
                if req_obj is not None
                else (f"prefix-{bkeys_preview[0][0]:016x}" if bkeys_preview else f"req-{req_id}")
            )

            already_archived = max(
                new_req.num_computed_tokens // self.block_size,
                self._completed_async_end_block.pop(req_id, 0),
            )
            load_plan = self._pending_loads.pop(req_id, None)
            if load_plan is not None and not meta.load_is_async:
                sb, eb = load_plan.start_block, load_plan.end_block
                if eb <= len(alloc_blocks):
                    meta.load_phys_blocks.extend(alloc_blocks[sb:eb])
                    meta.load_block_keys.extend(load_plan.block_keys)
                    self._known_blocks_mp.update(load_plan.block_keys)
                    already_archived = max(already_archived, eb)

            tracker = _ActiveReqTracker(
                req_id=req_id,
                session_id=sid,
                lora_id=lora_id,
                allocated_blocks=alloc_blocks,
                scheduled_tokens=total_computed_after_step,
                archived_blocks=0,
            )
            self._plan_dirty_delta_saves(tracker, full_tokens, meta)
            tracker.archived_blocks = max(tracker.archived_blocks, already_archived)
            self._active_trackers[req_id] = tracker

        # 2. Ongoing cached requests (Chunked Prefill continuation + Decode block completions)
        cached = scheduler_output.scheduled_cached_reqs
        for idx, req_id in enumerate(cached.req_ids):
            tracker = self._active_trackers.get(req_id)
            req_obj = self._unfinished_requests.get(req_id)
            if tracker is None or req_obj is None:
                continue

            new_blks = cached.new_block_ids[idx]
            if new_blks:
                unfolded = new_blks[0] if isinstance(new_blks, tuple) else new_blks
                tracker.allocated_blocks.extend(unfolded)

            num_sched = scheduler_output.num_scheduled_tokens.get(req_id, 0)
            is_decode = num_sched == 1 and not cached.is_context_phase(req_id)
            tracker.scheduled_tokens += num_sched

            if is_decode and not self.save_decode_blocks:
                continue

            tokens_now = list(req_obj.all_token_ids[: tracker.scheduled_tokens])
            self._plan_dirty_delta_saves(tracker, tokens_now, meta)

        return meta

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        for req_id in list(connector_output.finished_recving or ()):
            state = self._reqs_to_async_load.get(req_id)
            if state is not None:
                self._completed_async_end_block[req_id] = state.end_block
            self._cleanup_async_load_req(req_id)

        wmeta = connector_output.kv_connector_worker_meta
        if isinstance(wmeta, PrismKVWorkerMetadata):
            self._known_blocks_mp.update(wmeta.stored_block_keys)


class PrismKVConnector(KVConnectorBase_V1, SupportsHMA):
    """Production `KVConnectorBase_V1` plugin for Bit-Exact Tiered KV Caching."""

    _cache_hit_source = CacheHitSource.HOST

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        return bool((extra_config or {}).get("use_layerwise_pipelining", False))

    @property
    def requires_kv_delivery(self) -> bool:
        return False

    @classmethod
    def supports_lookahead_block_hashes(cls, _kv_transfer_config: KVTransferConfig) -> bool:
        return False

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        global _INPROC_WORKER_REF
        extra = self._kv_transfer_config.kv_connector_extra_config or {}

        self._scheduler_mgr: PrismKVSchedulerManager | None = None
        self._worker_eng: PrismKVWorkerEngine | None = None

        if role == KVConnectorRole.SCHEDULER:
            self._scheduler_mgr = PrismKVSchedulerManager(vllm_config, extra)
        elif role == KVConnectorRole.WORKER:
            self._worker_eng = PrismKVWorkerEngine(vllm_config, extra)
            _INPROC_WORKER_REF = self._worker_eng

    # ==============================
    # Worker-side methods
    # ==============================

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if self._worker_eng is not None:
            self._worker_eng.register_kv_caches(kv_caches)

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        if self._worker_eng is not None and isinstance(
            connector_metadata, PrismKVConnectorMetadata
        ):
            self._worker_eng.bind_metadata(connector_metadata)

    def clear_connector_metadata(self) -> None:
        super().clear_connector_metadata()
        if self._worker_eng is not None:
            self._worker_eng.clear_metadata()

    def start_load_kv(self, forward_context: ForwardContext, **_kwargs: Any) -> None:
        if self._worker_eng is not None:
            self._worker_eng.start_load_kv(forward_context)

    def wait_for_layer_load(self, layer_name: str) -> None:
        if self._worker_eng is not None:
            self._worker_eng.wait_for_layer_load(layer_name)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **_kwargs: Any,
    ) -> None:
        if self._worker_eng is not None:
            self._worker_eng.save_kv_layer(layer_name, kv_layer, attn_metadata)

    def wait_for_save(self) -> None:
        if self._worker_eng is not None:
            self._worker_eng.wait_for_save()

    def get_finished(
        self,
        _finished_req_ids: set[str],
    ) -> tuple[set[str] | None, set[str] | None]:
        if self._worker_eng is not None:
            return None, self._worker_eng.poll_finished_loads()
        return None, None

    def get_block_ids_with_load_errors(self) -> set[int]:
        if self._worker_eng is not None:
            return self._worker_eng.pop_load_error_blocks()
        return set()

    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        if self._worker_eng is not None:
            return self._worker_eng.pop_worker_meta()
        return None

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        if self._worker_eng is not None:
            return self._worker_eng.collect_stats()
        return None

    @classmethod
    def build_kv_connector_stats(
        cls,
        data: dict[str, Any] | None = None,
    ) -> KVConnectorStats | None:
        return PrismKVConnectorStats(data=data) if data is not None else PrismKVConnectorStats()

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics | None:
        return PrismKVPromMetrics(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )

    def shutdown(self) -> None:
        global _INPROC_WORKER_REF
        if self._worker_eng is not None:
            if _INPROC_WORKER_REF is self._worker_eng:
                _INPROC_WORKER_REF = None
            self._worker_eng.shutdown()

    # ==============================
    # Scheduler-side methods
    # ==============================

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        if self._scheduler_mgr is not None:
            self._scheduler_mgr.bind_gpu_block_pool(gpu_block_pool)

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        if self._scheduler_mgr is not None:
            return self._scheduler_mgr.get_num_new_matched_tokens(
                request, num_computed_tokens
            )
        return 0, False

    def get_external_cache_hit_sources(
        self,
        request: Request,
        num_external_tokens: int,
    ) -> dict[CacheHitSource, int]:
        if self._scheduler_mgr is not None:
            return self._scheduler_mgr.get_external_cache_hit_sources(
                request, num_external_tokens
            )
        return {}

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        if self._scheduler_mgr is not None:
            self._scheduler_mgr.update_state_after_alloc(
                request, blocks, num_external_tokens
            )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        if self._scheduler_mgr is not None:
            return self._scheduler_mgr.build_connector_meta(scheduler_output)
        return PrismKVConnectorMetadata()

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        if self._scheduler_mgr is not None:
            self._scheduler_mgr.update_connector_output(connector_output)

    def request_finished(
        self,
        request: Request,
        _block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        if self._scheduler_mgr is not None:
            self._scheduler_mgr._cleanup_async_load_req(request.request_id)
        return False, None

    def request_finished_all_groups(
        self,
        request: Request,
        _block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        if self._scheduler_mgr is not None:
            self._scheduler_mgr._cleanup_async_load_req(request.request_id)
        return False, None

    def take_events(self) -> Iterable[KVCacheEvent]:
        return ()
