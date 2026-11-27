"""First-Party `vLLM V1` Observability Integration (`KVConnectorStats` + `KVConnectorPromMetrics`).

Exports native `vllm:prismkv_*` Prometheus counters and gauges directly through `vllm serve`'s
built-in `/metrics` endpoint and periodic engine transfer logs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)


class PrismKVMetricName:
    LOADED_BLOCKS = "vllm:prismkv_loaded_blocks_total"
    SAVED_BLOCKS = "vllm:prismkv_saved_blocks_total"
    PCIE_BYTES_SAVED = "vllm:prismkv_pcie_bytes_saved_total"
    NVME_PROMOTIONS = "vllm:prismkv_nvme_promotions_total"
    COMPRESSION_RATIO = "vllm:prismkv_effective_compression_ratio"
    DRAM_READY_SLABS = "vllm:prismkv_dram_ready_slabs"
    NVME_USED_SLOTS = "vllm:prismkv_nvme_used_slots"
    CRC_ERRORS = "vllm:prismkv_nvme_crc_errors_total"


_COUNTER = "counter"
_GAUGE = "gauge"


@dataclass
class PrismKVConnectorStats(KVConnectorStats):
    """Serializable per-interval telemetry container sent from Worker/Scheduler to vLLM logger."""

    def __post_init__(self) -> None:
        if "data" not in self.data:
            self.reset()

    def reset(self) -> None:
        self.data = {"types": {}, "data": {}}

    def is_empty(self) -> bool:
        return not self.data.get("data")

    def inc_counter(self, name: str, delta: float) -> None:
        if delta <= 0:
            return
        self.data["types"][name] = _COUNTER
        cur = self.data["data"].get(name, 0)
        self.data["data"][name] = cur + delta

    def set_gauge(self, name: str, value: float) -> None:
        self.data["types"][name] = _GAUGE
        self.data["data"][name] = value

    def aggregate(self, other: KVConnectorStats) -> KVConnectorStats:
        if other.is_empty() or not isinstance(other, PrismKVConnectorStats):
            return self
        other_types = other.data.get("types", {})
        other_vals = other.data.get("data", {})
        for k, v in other_vals.items():
            t = other_types.get(k, _GAUGE)
            self.data["types"][k] = t
            if t == _COUNTER:
                self.data["data"][k] = self.data["data"].get(k, 0) + v
            else:
                self.data["data"][k] = v
        return self

    def reduce(self) -> dict[str, int | float]:
        return dict(self.data.get("data", {}))


class PrismKVPromMetrics(KVConnectorPromMetrics):
    """Registers and updates `vllm:prismkv_*` metrics inside `vllm serve`'s `/metrics` registry."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ):
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)
        self._bound: dict[tuple[int, str], PromMetricT] = {}
        self._defs: dict[str, PromMetricT] = {
            PrismKVMetricName.LOADED_BLOCKS: self._counter_cls(
                name=PrismKVMetricName.LOADED_BLOCKS,
                documentation="Total KV blocks restored from PrismKV tiered storage into GPU HBM.",
                labelnames=self._labelnames,
            ),
            PrismKVMetricName.SAVED_BLOCKS: self._counter_cls(
                name=PrismKVMetricName.SAVED_BLOCKS,
                documentation="Total dirty-delta KV blocks archived from GPU HBM into PrismKV.",
                labelnames=self._labelnames,
            ),
            PrismKVMetricName.PCIE_BYTES_SAVED: self._counter_cls(
                name=PrismKVMetricName.PCIE_BYTES_SAVED,
                documentation="Cumulative PCIe bytes saved by PrismKV lossless bit-plane compression.",
                labelnames=self._labelnames,
            ),
            PrismKVMetricName.NVME_PROMOTIONS: self._counter_cls(
                name=PrismKVMetricName.NVME_PROMOTIONS,
                documentation="Total layer-slabs promoted from Linux io_uring NVMe Tier-3 to Pinned DRAM.",
                labelnames=self._labelnames,
            ),
            PrismKVMetricName.CRC_ERRORS: self._counter_cls(
                name=PrismKVMetricName.CRC_ERRORS,
                documentation="Total NVMe silent data corruptions caught and quarantined by SSE4.2 CRC-32C.",
                labelnames=self._labelnames,
            ),
            PrismKVMetricName.COMPRESSION_RATIO: self._gauge_cls(
                name=PrismKVMetricName.COMPRESSION_RATIO,
                documentation="Live lossless bit-plane KV compression ratio.",
                labelnames=self._labelnames,
                multiprocess_mode="mostrecent",
            ),
            PrismKVMetricName.DRAM_READY_SLABS: self._gauge_cls(
                name=PrismKVMetricName.DRAM_READY_SLABS,
                documentation="Number of READY compressed KV slabs in C++17 PinnedSlabPool.",
                labelnames=self._labelnames,
                multiprocess_mode="mostrecent",
            ),
            PrismKVMetricName.NVME_USED_SLOTS: self._gauge_cls(
                name=PrismKVMetricName.NVME_USED_SLOTS,
                documentation="Number of occupied KV slots in Linux io_uring NVMe Tier-3.",
                labelnames=self._labelnames,
                multiprocess_mode="mostrecent",
            ),
        }

    def observe(self, transfer_stats_data: dict[str, Any], engine_idx: int = 0) -> None:
        mtypes = transfer_stats_data.get("types", {})
        mvals = transfer_stats_data.get("data", {})
        eng_labels = self.per_engine_labelvalues[engine_idx]
        for key, val in mvals.items():
            prom = self._defs.get(key)
            if prom is None:
                continue
            child = self._bound.get((engine_idx, key))
            if child is None:
                child = prom.labels(*eng_labels) if eng_labels else prom
                self._bound[(engine_idx, key)] = child
            if mtypes.get(key) == _COUNTER:
                child.inc(val)
            else:
                child.set(val)
