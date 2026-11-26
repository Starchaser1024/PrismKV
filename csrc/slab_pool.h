#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace prismkv {

struct Key128 {
    uint64_t hi{0};
    uint64_t lo{0};

    bool operator==(const Key128& other) const noexcept {
        return hi == other.hi && lo == other.lo;
    }
};

// Bit-exact match with Python `prismkv.storage.tiered_store.make_layer_key`
inline Key128 derive_layer_key(const Key128& base, uint32_t layer_idx) noexcept {
    const uint64_t mix = static_cast<uint64_t>(layer_idx + 1) * 0x9E3779B97F4A7C15ULL;
    const uint64_t new_hi = base.hi ^ mix;
    const uint64_t new_lo = base.lo ^ ((mix << 23) | (mix >> 41));
    return Key128{new_hi, new_lo};
}

struct Key128Hasher {
    size_t operator()(const Key128& k) const noexcept {
        // Mix hi and lo using SplitMix64 finalizer
        uint64_t x = k.lo ^ (k.hi + 0x9e3779b97f4a7c15ULL + (k.lo << 6) + (k.lo >> 2));
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<size_t>(x ^ (x >> 31));
    }
};

enum class SlabState : uint8_t {
    FREE = 0,
    WRITING = 1,
    READY = 2,
};

struct SlabHandle {
    int32_t slab_id{-1};
    size_t offset_bytes{0};
    uint32_t payload_bytes{0};
    uint32_t crc32c{0};
    uint8_t codec_mode{0};
};

struct SlabStats {
    size_t num_slabs{0};
    size_t slab_bytes{0};
    size_t free_slabs{0};
    size_t ready_slabs{0};
    size_t pinned_slabs{0};
    uint64_t hits{0};
    uint64_t misses{0};
    uint64_t evictions{0};
    uint64_t rejected_allocs{0};
    bool gpu_pinned{false};
    std::string pin_backend;
};

class PinnedSlabPool {
public:
    PinnedSlabPool(size_t num_slabs, size_t slab_bytes, bool try_gpu_pin = true);
    ~PinnedSlabPool();

    PinnedSlabPool(const PinnedSlabPool&) = delete;
    PinnedSlabPool& operator=(const PinnedSlabPool&) = delete;

    // Attempt to register the contiguous arena with CUDA/HIP runtime (idempotent).
    bool register_gpu_pinned();

    uint8_t* base_ptr() noexcept { return arena_; }
    const uint8_t* base_ptr() const noexcept { return arena_; }
    size_t total_bytes() const noexcept { return total_bytes_; }
    size_t num_slabs() const noexcept { return num_slabs_; }
    size_t slab_bytes() const noexcept { return slab_bytes_; }
    bool is_gpu_pinned() const noexcept { return gpu_pinned_; }
    const std::string& pin_backend() const noexcept { return pin_backend_; }

    // Fast membership query without modifying LRU or pin count.
    bool contains(const Key128& key) const;
    bool has_all_layers(const Key128& base_key, uint32_t num_layers) const;
    size_t count_contiguous_multilayer_hits(
        const std::vector<Key128>& base_keys,
        uint32_t num_layers
    ) const;

    // Allocate a slab in WRITING state with pin_count = 1.
    // If key already exists in READY state, returns nullopt (caller can skip duplicate write).
    // Evicts unpinned LRU READY slabs if freelist is empty.
    // If evicted_out is provided and a dirty slab is evicted, copies its metadata/bytes out?
    // Better: caller or background daemon spills cold slabs BEFORE eviction via peek_cold_dirty().
    std::optional<SlabHandle> allocate_for_write(
        const Key128& key,
        uint64_t session_hash = 0
    );

    // Commit a WRITING slab to READY state and release the writer's initial pin (or keep_pinned=true).
    void commit_write(
        int32_t slab_id,
        uint32_t payload_bytes,
        uint8_t codec_mode = 0,
        bool compute_checksum = true,
        uint32_t precomputed_crc = 0,
        bool nvme_synced = false,
        bool keep_pinned = false
    );

    // Abort an uncommitted WRITING slab and return it to FREE list.
    void abort_write(int32_t slab_id);

    // Acquire a READY slab for reading (increments pin_count so DMA / io_uring read is 100% safe).
    std::optional<SlabHandle> acquire_read(const Key128& key, bool verify_checksum = false);

    // Decrement pin_count when async CUDA stream event or io_uring write finishes.
    void release_pin(int32_t slab_id);

    // Demote all READY slabs belonging to a session (e.g. when Agent enters tool-waiting state)
    // to the cold end of the LRU list so active decoding sessions stay hot.
    size_t demote_session(uint64_t session_hash);

    // Collect up to `max_items` coldest READY slabs with nvme_synced == false,
    // pinning them (`pin_count++`) so the NVMe Tier-3 engine can safely flush them asynchronously.
    struct ColdDirtyItem {
        Key128 key;
        int32_t slab_id;
        size_t offset_bytes;
        uint32_t payload_bytes;
        uint32_t crc32c;
        uint8_t codec_mode;
    };
    std::vector<ColdDirtyItem> acquire_cold_dirty_batch(size_t max_items);

    // Mark a slab as synced to NVMe and optionally release the pin acquired by acquire_cold_dirty_batch.
    void mark_nvme_synced(int32_t slab_id, bool release_acquired_pin = true);

    // Coalesced batch gather: copies `keys` payloads end-to-end (16-byte aligned) into `dst_buf`,
    // writing each packet's byte offset into `out_offsets[i]`. Returns `(total_bytes, hit_count)`.
    std::pair<size_t, size_t> gather_batch_contiguous(
        const std::vector<Key128>& keys,
        uint8_t* dst_buf,
        size_t dst_capacity,
        int32_t* out_offsets
    );

    // Coalesced batch store from flat contiguous buffer (`src_buf + offsets[i]`, length `sizes[i]`).
    std::pair<size_t, size_t> store_batch_flat(
        const std::vector<Key128>& keys,
        const std::vector<uint64_t>& session_hashes,
        const uint8_t* src_buf,
        const int32_t* offsets,
        const int32_t* sizes,
        uint8_t codec_mode = 0
    );

    // Zero-copy scatter-gather descriptor builder for CUDA 12.8+ `cuMemcpyBatchAsync` (H2D).
    // Pins all matched READY slabs in one mutex lock and populates `out_srcs`, `out_dsts`,
    // `out_sizes`, and `out_slab_ids` with 0 bytes of host `memcpy`.
    std::pair<size_t, size_t> prepare_batch_h2d(
        const std::vector<Key128>& keys,
        uint64_t dst_gpu_base,
        size_t max_packet_stride,
        uint64_t* out_srcs,
        uint64_t* out_dsts,
        uint64_t* out_sizes,
        int32_t* out_slab_ids
    );

    // Release `count` read pins acquired by `prepare_batch_h2d` in a single mutex lock.
    void release_pins_batch(const int32_t* slab_ids, size_t count);

    // Zero-copy scatter-gather descriptor builder for CUDA 12.8+ `cuMemcpyBatchAsync` (D2H).
    std::pair<size_t, size_t> prepare_batch_d2h(
        const std::vector<Key128>& keys,
        const std::vector<uint64_t>& session_hashes,
        const int32_t* sizes,
        uint64_t src_gpu_base,
        size_t max_packet_stride,
        uint8_t codec_mode,
        uint64_t* out_dsts,
        uint64_t* out_srcs,
        uint64_t* out_sizes,
        int32_t* out_slab_ids
    );

    // Commit `count` slabs written by `cuMemcpyBatchAsync` (computes SSE4.2 CRC-32C outside mutex).
    void commit_batch_d2h(
        const int32_t* slab_ids,
        const uint64_t* sizes,
        size_t count,
        uint8_t codec_mode = 0,
        bool compute_checksum = true
    );

    // Multi-layer C++ key-expansion zero-copy descriptor builders (eliminates L*B Python hashing).
    std::pair<size_t, size_t> prepare_multilayer_h2d(
        const std::vector<Key128>& base_keys,
        uint32_t num_layers,
        uint64_t dst_gpu_base,
        size_t max_packet_stride,
        uint64_t* out_srcs,
        uint64_t* out_dsts,
        uint64_t* out_sizes,
        int32_t* out_slab_ids
    );

    std::pair<size_t, size_t> prepare_multilayer_d2h(
        const std::vector<Key128>& base_keys,
        uint32_t num_layers,
        const std::vector<uint64_t>& session_hashes,
        const int32_t* sizes,
        uint64_t src_gpu_base,
        size_t max_packet_stride,
        uint8_t codec_mode,
        uint64_t* out_dsts,
        uint64_t* out_srcs,
        uint64_t* out_sizes,
        int32_t* out_slab_ids
    );

    uint8_t* slab_ptr(int32_t slab_id) noexcept {
        return arena_ + static_cast<size_t>(slab_id) * slab_bytes_;
    }
    const uint8_t* slab_ptr(int32_t slab_id) const noexcept {
        return arena_ + static_cast<size_t>(slab_id) * slab_bytes_;
    }

    SlabStats stats() const;

private:
    struct SlabMeta {
        Key128 key{};
        uint64_t session_hash{0};
        uint32_t payload_bytes{0};
        uint32_t crc32c{0};
        int32_t pin_count{0};
        SlabState state{SlabState::FREE};
        uint8_t codec_mode{0};
        bool nvme_synced{false};
        bool in_lru{false};
        std::list<int32_t>::iterator lru_it{};
    };

    size_t num_slabs_{0};
    size_t slab_bytes_{0};
    size_t total_bytes_{0};
    uint8_t* arena_{nullptr};

    bool gpu_pinned_{false};
    std::string pin_backend_{"unpinned_page_aligned"};
    void* runtime_lib_{nullptr};
    int (*host_unregister_fn_)(void*){nullptr};

    mutable std::mutex mu_;
    std::vector<SlabMeta> metas_;
    std::vector<int32_t> free_list_;
    // Front = Most Recently Used (Hot), Back = Least Recently Used (Cold)
    std::list<int32_t> lru_list_;
    std::unordered_map<Key128, int32_t, Key128Hasher> index_;

    uint64_t hits_{0};
    uint64_t misses_{0};
    uint64_t evictions_{0};
    uint64_t rejected_allocs_{0};

    std::optional<int32_t> evict_one_locked();
};

}  // namespace prismkv
