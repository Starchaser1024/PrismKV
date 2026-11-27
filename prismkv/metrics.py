"""Prometheus observability metrics for PrismKV."""

from __future__ import annotations

from prometheus_client import REGISTRY, Counter, Gauge, Histogram, generate_latest
from typing_extensions import Self


class PrismKVMetrics:
    """Singleton Prometheus metrics registry for PrismKV Connector and Proxy."""

    _instance: PrismKVMetrics | None = None

    def __new__(cls) -> Self:
        if cls._instance is None:
            inst = super().__new__(cls)
            inst._init_metrics()
            cls._instance = inst
        return cls._instance

    def _init_metrics(self) -> None:
        self.matched_tokens_total = Counter(
            "prismkv_matched_tokens_total",
            "Total prompt tokens matched by PrismKV external tiers",
            ["tier"],
        )
        self.saved_blocks_total = Counter(
            "prismkv_saved_blocks_total",
            "Total dirty-delta KV blocks archived from GPU HBM to Pinned DRAM",
            ["codec"],
        )
        self.skipped_clean_blocks_total = Counter(
            "prismkv_skipped_clean_blocks_total",
            "Total prefix blocks skipped during save via Append-Only Dirty-Delta deduplication",
        )
        self.pcie_bytes_h2d_total = Counter(
            "prismkv_pcie_bytes_h2d_total",
            "Actual compressed bytes transferred Host-to-Device over PCIe",
        )
        self.pcie_bytes_d2h_total = Counter(
            "prismkv_pcie_bytes_d2h_total",
            "Actual compressed bytes transferred Device-to-Host over PCIe",
        )
        self.pcie_bytes_saved_total = Counter(
            "prismkv_pcie_bytes_saved_total",
            "PCIe bytes saved compared to uncompressed BF16 transfer",
            ["direction"],
        )
        self.nvme_promotions_total = Counter(
            "prismkv_nvme_promotions_total",
            "Total KV blocks promoted asynchronously from Linux io_uring NVMe to Pinned DRAM",
            ["trigger"],
        )
        self.session_events_total = Counter(
            "prismkv_session_events_total",
            "Agent session lifecycle transitions tracked by PrismKV",
            ["event"],
        )
        self.layer_load_wait_us = Histogram(
            "prismkv_layer_load_wait_microseconds",
            "Host dispatch latency (microseconds) for wait_for_layer_load",
            buckets=(1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 5000),
        )
        self.dram_free_slabs = Gauge(
            "prismkv_dram_free_slabs",
            "Currently free slabs in C++ PinnedSlabPool",
        )
        self.nvme_used_slots = Gauge(
            "prismkv_nvme_used_slots",
            "Currently occupied slots in Linux io_uring NVMe tier",
        )

    def render_prometheus_text(self) -> bytes:
        return generate_latest(REGISTRY)
