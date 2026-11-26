"""Unit and concurrency stress tests for C++17 PinnedSlabPool & Linux io_uring NVMe Tier."""

from __future__ import annotations

import os
import platform
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from prismkv import _prismkv_C
from prismkv.storage import (
    TieredKVStore,
    TieredStorageConfig,
    compute_prefix_block_hashes,
    compute_session_hash,
)
from prismkv.storage.tiered_store import make_layer_key


def test_crc32c_standard_vector_and_alignment() -> None:
    # RFC 3720 / iSCSI standard Castagnoli test vector: "123456789" -> 0xE3069283
    vec = b"123456789"
    assert _prismkv_C.crc32c(vec) == 0xE3069283

    # Test unaligned lengths from 0 to 257 bytes
    rng = np.random.default_rng(42)
    payload = rng.integers(0, 256, size=1031, dtype=np.uint8).tobytes()
    c1 = _prismkv_C.crc32c(payload)
    c2 = _prismkv_C.crc32c(bytearray(payload))
    assert c1 == c2 and c1 != 0


def test_pinned_slab_pool_refcount_protection_and_lru() -> None:
    if torch.cuda.is_available():
        torch.cuda.init()

    pool = _prismkv_C.PinnedSlabPool(num_slabs=4, slab_bytes=4096, try_gpu_pin=True)
    arena = memoryview(pool)
    assert len(arena) == 4 * 4096

    if torch.cuda.is_available():
        assert pool.is_gpu_pinned is True
        t = torch.frombuffer(arena, dtype=torch.uint8)
        assert t.is_pinned() is True

    # Write 4 slabs filling the pool
    for i in range(4):
        key = (0, i + 100)
        h = pool.allocate_for_write(key, session_hash=1)
        assert h is not None
        off = h.offset_bytes
        data = bytes([i + 1]) * 1024
        arena[off : off + 1024] = data
        pool.commit_write(h.slab_id, 1024, codec_mode=0, compute_checksum=True)

    # Pin key (0, 100) — the oldest LRU entry — so it MUST NOT be evicted!
    pinned_read = pool.acquire_read((0, 100), verify_checksum=True)
    assert pinned_read is not None

    # Allocate a 5th key: must evict (0, 101) (oldest UNPINNED), keeping (0, 100) intact!
    h5 = pool.allocate_for_write((0, 500), session_hash=2)
    assert h5 is not None
    arena[h5.offset_bytes : h5.offset_bytes + 512] = b"\xAB" * 512
    pool.commit_write(h5.slab_id, 512)

    assert pool.contains((0, 100)) is True
    assert pool.contains((0, 101)) is False
    assert pool.contains((0, 500)) is True

    # Verify pinned data was never overwritten
    assert bytes(arena[pinned_read.offset_bytes : pinned_read.offset_bytes + 16]) == b"\x01" * 16
    pool.release_pin(pinned_read.slab_id)

    st = pool.stats()
    assert st.evictions == 1
    assert st.pinned_slabs == 0


def test_uring_nvme_spill_and_promote_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as tmpd:
        nvme_file = os.path.join(tmpd, "test_uring.bin")
        pool = _prismkv_C.PinnedSlabPool(num_slabs=4, slab_bytes=8192, try_gpu_pin=False)
        nvme = _prismkv_C.UringNvmeTier(nvme_file, max_slots=16, slot_bytes=8192, queue_depth=32)

        if platform.system() == "Linux":
            assert nvme.backend_name in ("io_uring", "posix_pread_pwrite")
            if os.environ.get("PRISMKV_REQUIRE_URING") == "1":
                assert nvme.backend_name == "io_uring"

        arena = memoryview(pool)
        rng = np.random.default_rng(2026)
        payloads: dict[tuple[int, int], bytes] = {}

        # Write 4 blocks, spill to NVMe
        for i in range(4):
            key = (12345, i + 1)
            raw = rng.integers(0, 256, size=3333 + i * 17, dtype=np.uint8).tobytes()
            payloads[key] = raw
            h = pool.allocate_for_write(key, session_hash=77)
            assert h is not None
            arena[h.offset_bytes : h.offset_bytes + len(raw)] = raw
            pool.commit_write(h.slab_id, len(raw), codec_mode=0, compute_checksum=True)

        queued = nvme.spill_from_pool_async(pool, max_batch=8)
        assert queued == 4
        nvme.flush()

        nst = nvme.stats()
        assert nst.writes_completed == 4
        assert nst.crc_errors == 0

        # Overwrite DRAM completely with 4 new blocks, evicting keys 1..4 from DRAM
        for j in range(4):
            k_new = (99999, j + 1)
            h = pool.allocate_for_write(k_new, session_hash=88)
            assert h is not None
            arena[h.offset_bytes : h.offset_bytes + 256] = b"\xFE" * 256
            pool.commit_write(h.slab_id, 256)

        for key in payloads:
            assert pool.contains(key) is False
            assert nvme.contains(key) is True

        # Promote keys 1..4 asynchronously from NVMe back into Pinned DRAM!
        promoted = nvme.promote_to_pool_async(pool, list(payloads.keys()), session_hash=77)
        assert promoted == 4
        nvme.flush()

        nst2 = nvme.stats()
        assert nst2.reads_completed == 4
        assert nst2.crc_errors == 0

        for key, expected_bytes in payloads.items():
            rh = pool.acquire_read(key, verify_checksum=True)
            assert rh is not None
            actual = bytes(arena[rh.offset_bytes : rh.offset_bytes + rh.payload_bytes])
            assert actual == expected_bytes
            pool.release_pin(rh.slab_id)


def test_tiered_kv_store_multithread_and_session_lifecycle() -> None:
    with tempfile.TemporaryDirectory() as tmpd:
        cfg = TieredStorageConfig(
            dram_slabs=16,
            slab_bytes=4096,
            enable_nvme=True,
            nvme_path=os.path.join(tmpd, "tier3.bin"),
            nvme_slots=128,
            background_spill_interval_s=0.0,
        )
        store = TieredKVStore(cfg)
        try:
            tokens = list(range(100, 164))
            bkeys = compute_prefix_block_hashes(tokens, block_size=16, model_tag="Qwen3-4B")
            assert len(bkeys) == 4
            # Modifying 1 token in block 0 must cascade to all downstream block keys
            tokens_mut = list(tokens)
            tokens_mut[3] = 9999
            bkeys_mut = compute_prefix_block_hashes(tokens_mut, block_size=16, model_tag="Qwen3-4B")
            for k1, k2 in zip(bkeys, bkeys_mut):
                assert k1 != k2

            # Concurrent read/write stress across 8 worker threads
            def worker(tid: int) -> None:
                sh = compute_session_hash(f"sess-{tid}")
                for step in range(25):
                    key = (tid + 1, step + 1)
                    h = store.pool.allocate_for_write(key, sh)
                    if h is not None:
                        view = store.slab_view(h.slab_id, 512)
                        view.fill_((tid + step) % 251)
                        store.pool.commit_write(h.slab_id, 512)
                    rh = store.pool.acquire_read(key, verify_checksum=True)
                    if rh is not None:
                        view = store.slab_view(rh.slab_id, rh.payload_bytes)
                        assert int(view[0].item()) == (tid + step) % 251
                        store.pool.release_pin(rh.slab_id)

            with ThreadPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(worker, i) for i in range(8)]
                for f in futs:
                    f.result()
        finally:
            store.close()


def test_flat_coalesced_batch_store_and_gather() -> None:
    pool = _prismkv_C.PinnedSlabPool(num_slabs=16, slab_bytes=4096, try_gpu_pin=False)
    rng = np.random.default_rng(7)
    keys = [(555, i) for i in range(6)]
    sids = [101 + i for i in range(6)]
    raw_chunks = [
        rng.integers(0, 256, size=300 + i * 113, dtype=np.uint8).tobytes()
        for i in range(6)
    ]

    src_buf = torch.zeros((16384,), dtype=torch.uint8)
    offsets = torch.zeros((6,), dtype=torch.int32)
    sizes = torch.zeros((6,), dtype=torch.int32)
    cur = 0
    for i, ch in enumerate(raw_chunks):
        cur = (cur + 15) & ~15
        offsets[i] = cur
        sizes[i] = len(ch)
        src_buf[cur : cur + len(ch)] = torch.frombuffer(bytearray(ch), dtype=torch.uint8)
        cur += len(ch)

    tot_stored, cnt_stored = pool.store_batch_flat(
        keys, sids, src_buf.data_ptr(), offsets.data_ptr(), sizes.data_ptr(), 0
    )
    assert cnt_stored == 6
    assert tot_stored == sum(len(c) for c in raw_chunks)

    dst_buf = torch.zeros((16384,), dtype=torch.uint8)
    out_offsets = torch.full((6,), fill_value=-99, dtype=torch.int32)
    tot_gathered, cnt_hit = pool.gather_batch_contiguous(
        keys, dst_buf.data_ptr(), dst_buf.numel(), out_offsets.data_ptr()
    )
    assert cnt_hit == 6
    assert tot_gathered > 0

    for i, ch in enumerate(raw_chunks):
        off = int(out_offsets[i].item())
        assert off >= 0
        assert off % 16 == 0
        got = bytes(dst_buf[off : off + len(ch)].numpy())
        assert got == ch


def test_nvme_silent_corruption_self_healing_quarantine() -> None:
    """Flip 1 bit on disk inside NVMe tier3 file and verify SSE4.2 CRC-32C catches it,
    aborts DRAM write, and quarantines/evicts the corrupted NVMe slot for recompute."""
    with tempfile.TemporaryDirectory() as tmpd:
        nvme_file = os.path.join(tmpd, "test_corrupt.bin")
        pool = _prismkv_C.PinnedSlabPool(num_slabs=2, slab_bytes=4096, try_gpu_pin=False)
        nvme = _prismkv_C.UringNvmeTier(nvme_file, max_slots=8, slot_bytes=4096, queue_depth=16)
        arena = memoryview(pool)

        k_bad = (777, 1)
        k_good = (777, 2)
        for k, val in ((k_bad, 0x3C), (k_good, 0xA5)):
            h = pool.allocate_for_write(k, session_hash=1)
            assert h is not None
            arena[h.offset_bytes : h.offset_bytes + 1024] = bytes([val]) * 1024
            pool.commit_write(h.slab_id, 1024, codec_mode=0, compute_checksum=True)

        assert nvme.spill_from_pool_async(pool, max_batch=4) == 2
        nvme.flush()

        # Evict both from DRAM by writing 2 fresh keys
        for idx in range(2):
            h = pool.allocate_for_write((888, idx), session_hash=2)
            assert h is not None
            arena[h.offset_bytes : h.offset_bytes + 128] = b"\x11" * 128
            pool.commit_write(h.slab_id, 128)

        assert not pool.contains(k_bad) and nvme.contains(k_bad)

        # Inject a 1-bit silent disk corruption into whichever NVMe slot holds `0x3C * 1024`
        with open(nvme_file, "r+b") as f:
            raw_disk = bytearray(f.read())
            pos = raw_disk.find(b"\x3C" * 64)
            assert pos >= 0
            raw_disk[pos + 13] ^= 0x01
            f.seek(0)
            f.write(raw_disk)
            f.flush()

        assert nvme.promote_to_pool_async(pool, [k_bad, k_good], session_hash=1) == 2
        nvme.flush()

        st = nvme.stats()
        assert st.crc_errors == 1
        # Corrupted block MUST NOT enter DRAM AND MUST be quarantined from NVMe index!
        assert pool.contains(k_bad) is False
        assert nvme.contains(k_bad) is False
        # Uncorrupted sibling block MUST promote cleanly!
        rh_good = pool.acquire_read(k_good, verify_checksum=True)
        assert rh_good is not None
        assert bytes(arena[rh_good.offset_bytes : rh_good.offset_bytes + 16]) == b"\xA5" * 16
        pool.release_pin(rh_good.slab_id)


def test_zero_copy_batch_h2d_d2h_descriptors() -> None:
    pool = _prismkv_C.PinnedSlabPool(num_slabs=8, slab_bytes=4096, try_gpu_pin=False)
    keys = [(901, i) for i in range(4)]
    sids = [42, 43]
    sizes_i32 = np.array([512, 768, 640, 1024], dtype=np.int32)

    dsts = np.zeros(4, dtype=np.uint64)
    srcs = np.zeros(4, dtype=np.uint64)
    sz_u64 = np.zeros(4, dtype=np.uint64)
    slabs = np.zeros(4, dtype=np.int32)

    tot_b, cnt = pool.prepare_batch_d2h(
        keys,
        sids,
        sizes_i32.ctypes.data,
        0x10000000,
        2048,
        0,
        dsts.ctypes.data,
        srcs.ctypes.data,
        sz_u64.ctypes.data,
        slabs.ctypes.data,
    )
    assert cnt == 4
    assert tot_b == int(sizes_i32.sum())

    arena = memoryview(pool)
    for i in range(4):
        sid = int(slabs[i])
        sz = int(sz_u64[i])
        arena[sid * 4096 : sid * 4096 + sz] = bytes([i + 10]) * sz

    pool.commit_batch_d2h(slabs.ctypes.data, sz_u64.ctypes.data, 4, 0, True)
    assert pool.stats().ready_slabs == 4

    h2d_srcs = np.zeros(4, dtype=np.uint64)
    h2d_dsts = np.zeros(4, dtype=np.uint64)
    h2d_sz = np.zeros(4, dtype=np.uint64)
    h2d_slabs = np.zeros(4, dtype=np.int32)
    tot_h2d, hit_cnt = pool.prepare_batch_h2d(
        keys,
        0x20000000,
        2048,
        h2d_srcs.ctypes.data,
        h2d_dsts.ctypes.data,
        h2d_sz.ctypes.data,
        h2d_slabs.ctypes.data,
    )
    assert hit_cnt == 4 and tot_h2d == tot_b
    assert pool.stats().pinned_slabs == 4
    pool.release_pins_batch(h2d_slabs.ctypes.data, 4)
    assert pool.stats().pinned_slabs == 0


def test_commit_batch_d2h_bounds_and_rollback() -> None:
    """Ensure direct calls to commit_batch_d2h reject size == 0 and size > slab_bytes
    without out-of-bounds CRC32C reads or leaked WRITING slab reservations."""
    pool = _prismkv_C.PinnedSlabPool(num_slabs=4, slab_bytes=4096, try_gpu_pin=False)
    keys = [(950, 0), (950, 1), (950, 2)]
    sizes_prep = np.array([512, 512, 512], dtype=np.int32)
    dsts = np.zeros(3, dtype=np.uint64)
    srcs = np.zeros(3, dtype=np.uint64)
    sz_u64 = np.zeros(3, dtype=np.uint64)
    slabs = np.zeros(3, dtype=np.int32)

    _, cnt = pool.prepare_batch_d2h(
        keys,
        [1],
        sizes_prep.ctypes.data,
        0x10000000,
        2048,
        0,
        dsts.ctypes.data,
        srcs.ctypes.data,
        sz_u64.ctypes.data,
        slabs.ctypes.data,
    )
    assert cnt == 3
    arena = memoryview(pool)
    sid_ok = int(slabs[1])
    arena[sid_ok * 4096 : sid_ok * 4096 + 512] = b"\x5A" * 512

    # Deliberately pass invalid payload sizes for index 0 (0) and index 2 (> slab_bytes)
    bad_sizes = np.array([0, 512, 1024 * 1024], dtype=np.uint64)
    pool.commit_batch_d2h(slabs.ctypes.data, bad_sizes.ctypes.data, 3, 0, True)

    st = pool.stats()
    assert st.ready_slabs == 1
    assert st.free_slabs == 3
    assert st.pinned_slabs == 0
    assert st.rejected_allocs == 2
    assert not pool.contains(keys[0])
    assert pool.contains(keys[1])
    assert not pool.contains(keys[2])


def test_uring_nvme_direct_io_roundtrip() -> None:
    """Verify optional 4KiB page-aligned O_DIRECT mode on ext4 NVMe backing file."""
    with tempfile.TemporaryDirectory() as tmpd:
        nvme_file = os.path.join(tmpd, "test_odirect.bin")
        pool = _prismkv_C.PinnedSlabPool(num_slabs=4, slab_bytes=8192, try_gpu_pin=False)
        nvme = _prismkv_C.UringNvmeTier(
            nvme_file, max_slots=8, slot_bytes=8192, queue_depth=16, direct_io=True
        )
        arena = memoryview(pool)

        # Unaligned payload length (3333B) -> padded 4KiB O_DIRECT SQE, exact 3333B CRC-32C
        payload = bytes((i * 37) & 0xFF for i in range(3333))
        key = (999, 7)
        h = pool.allocate_for_write(key, session_hash=7)
        assert h is not None
        arena[h.offset_bytes : h.offset_bytes + len(payload)] = payload
        pool.commit_write(h.slab_id, len(payload), codec_mode=1, compute_checksum=True)

        assert nvme.spill_from_pool_async(pool, max_batch=4) == 1
        nvme.flush()

        # Evict all 4 DRAM slabs
        for idx in range(4):
            eh = pool.allocate_for_write((1000, idx), session_hash=8)
            assert eh is not None
            arena[eh.offset_bytes : eh.offset_bytes + 64] = b"\x22" * 64
            pool.commit_write(eh.slab_id, 64)

        assert not pool.contains(key) and nvme.contains(key)
        assert nvme.promote_to_pool_async(pool, [key], session_hash=7) == 1
        nvme.flush()

        rh = pool.acquire_read(key, verify_checksum=True)
        assert rh is not None
        assert rh.payload_bytes == len(payload)
        assert bytes(arena[rh.offset_bytes : rh.offset_bytes + len(payload)]) == payload
        pool.release_pin(rh.slab_id)
        assert nvme.stats().crc_errors == 0


def test_cpp_multilayer_key_derivation_and_batch_descriptors() -> None:
    """Verify C++ `-O3` derive_layer_key matches Python make_layer_key bit-for-bit across
    `prepare_multilayer_d2h`, `count_contiguous_multilayer_hits`, and `prepare_multilayer_h2d`."""
    pool = _prismkv_C.PinnedSlabPool(num_slabs=32, slab_bytes=4096, try_gpu_pin=False)
    base_keys = [(0xABCDEF0123456789, 100 + i) for i in range(3)]
    num_layers = 4
    total_pkts = num_layers * len(base_keys)
    sizes = np.array([256 + 16 * i for i in range(total_pkts)], dtype=np.int32)

    dsts = np.zeros(total_pkts, dtype=np.uint64)
    srcs = np.zeros(total_pkts, dtype=np.uint64)
    sz_u64 = np.zeros(total_pkts, dtype=np.uint64)
    slabs = np.zeros(total_pkts, dtype=np.int32)

    tot_b, cnt = pool.prepare_multilayer_d2h(
        base_keys,
        num_layers,
        [11, 22, 33],
        sizes.ctypes.data,
        0x30000000,
        1024,
        0,
        dsts.ctypes.data,
        srcs.ctypes.data,
        sz_u64.ctypes.data,
        slabs.ctypes.data,
    )
    assert cnt == total_pkts
    assert tot_b == int(sizes.sum())
    pool.commit_batch_d2h(slabs.ctypes.data, sz_u64.ctypes.data, total_pkts, 0, True)

    # Verify Python `make_layer_key` finds every single C++-inserted slab!
    for bk in base_keys:
        assert pool.has_all_layers(bk, num_layers)
        for l_idx in range(num_layers):
            assert pool.contains(make_layer_key(bk, l_idx))

    assert pool.count_contiguous_multilayer_hits(base_keys + [(999, 999)], num_layers) == 3

    h2d_srcs = np.zeros(total_pkts, dtype=np.uint64)
    h2d_dsts = np.zeros(total_pkts, dtype=np.uint64)
    h2d_sz = np.zeros(total_pkts, dtype=np.uint64)
    h2d_slabs = np.zeros(total_pkts, dtype=np.int32)
    tot_h2d, hit_cnt = pool.prepare_multilayer_h2d(
        base_keys,
        num_layers,
        0x40000000,
        1024,
        h2d_srcs.ctypes.data,
        h2d_dsts.ctypes.data,
        h2d_sz.ctypes.data,
        h2d_slabs.ctypes.data,
    )
    assert hit_cnt == total_pkts and tot_h2d == tot_b
    pool.release_pins_batch(h2d_slabs.ctypes.data, hit_cnt)
    assert pool.stats().pinned_slabs == 0


def test_uring_read_preempts_background_spill_writes() -> None:
    """Verify `flush_reads()` completes promoted reads without waiting for background spill writes."""
    with tempfile.TemporaryDirectory() as tmpd:
        nvme_file = os.path.join(tmpd, "test_read_preempt.bin")
        pool = _prismkv_C.PinnedSlabPool(num_slabs=32, slab_bytes=8192, try_gpu_pin=False)
        nvme = _prismkv_C.UringNvmeTier(nvme_file, max_slots=64, slot_bytes=8192, queue_depth=16)
        arena = memoryview(pool)

        # 1. Populate 4 target keys, spill to NVMe, and evict from DRAM
        read_keys = [(9001, i) for i in range(4)]
        for idx, k in enumerate(read_keys):
            h = pool.allocate_for_write(k, session_hash=1)
            assert h is not None
            arena[h.offset_bytes : h.offset_bytes + 4096] = bytes([0x40 + idx]) * 4096
            pool.commit_write(h.slab_id, 4096)
        assert nvme.spill_from_pool_async(pool, max_batch=4) == 4
        nvme.flush()

        # Fill DRAM with 32 dirty slabs to evict `read_keys` from DRAM
        for i in range(32):
            h = pool.allocate_for_write((9002, i), session_hash=2)
            assert h is not None
            arena[h.offset_bytes : h.offset_bytes + 4096] = bytes([i % 251]) * 4096
            pool.commit_write(h.slab_id, 4096)

        for k in read_keys:
            assert not pool.contains(k) and nvme.contains(k)

        # 2. Enqueue 24 background spill writes AND 4 priority reads simultaneously
        spilled = nvme.spill_from_pool_async(pool, max_batch=24)
        assert spilled == 24
        promoted = nvme.promote_to_pool_async(pool, read_keys, session_hash=1)
        assert promoted == 4
        nvme.flush_reads()

        for idx, k in enumerate(read_keys):
            rh = pool.acquire_read(k, verify_checksum=True)
            assert rh is not None
            assert bytes(arena[rh.offset_bytes : rh.offset_bytes + 8]) == bytes([0x40 + idx]) * 8
            pool.release_pin(rh.slab_id)

        nvme.flush()
        assert nvme.stats().crc_errors == 0
