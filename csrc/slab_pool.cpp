#include "slab_pool.h"
#include "crc32c.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <sys/mman.h>
#include <thread>

namespace prismkv {

namespace {

constexpr size_t kPageSize = 4096;

size_t align_up(size_t val, size_t align) noexcept {
    return (val + align - 1) & ~(align - 1);
}

}  // namespace

PinnedSlabPool::PinnedSlabPool(size_t num_slabs, size_t slab_bytes, bool try_gpu_pin)
    : num_slabs_(num_slabs),
      slab_bytes_(align_up(slab_bytes, 64)) {
    if (num_slabs_ == 0 || slab_bytes_ == 0) {
        throw std::invalid_argument("PinnedSlabPool: num_slabs and slab_bytes must be > 0");
    }
    total_bytes_ = align_up(num_slabs_ * slab_bytes_, kPageSize);

    void* ptr = nullptr;
    if (posix_memalign(&ptr, kPageSize, total_bytes_) != 0 || ptr == nullptr) {
        throw std::bad_alloc();
    }
    arena_ = static_cast<uint8_t*>(ptr);
    std::memset(arena_, 0, total_bytes_);

    // Advise transparent huge pages when large enough to reduce IOMMU / TLB walk overhead
#ifdef MADV_HUGEPAGE
    if (total_bytes_ >= (2ULL << 20)) {
        madvise(arena_, total_bytes_, MADV_HUGEPAGE);
    }
#endif

    metas_.resize(num_slabs_);
    free_list_.reserve(num_slabs_);
    for (int32_t i = static_cast<int32_t>(num_slabs_) - 1; i >= 0; --i) {
        free_list_.push_back(i);
    }
    index_.reserve(num_slabs_ * 2);

    if (try_gpu_pin) {
        register_gpu_pinned();
    }
}

PinnedSlabPool::~PinnedSlabPool() {
    if (arena_ != nullptr) {
        if (gpu_pinned_ && host_unregister_fn_ != nullptr) {
            host_unregister_fn_(arena_);
        }
        std::free(arena_);
        arena_ = nullptr;
    }
    if (runtime_lib_ != nullptr) {
        dlclose(runtime_lib_);
        runtime_lib_ = nullptr;
    }
}

bool PinnedSlabPool::register_gpu_pinned() {
    std::lock_guard<std::mutex> lock(mu_);
    if (gpu_pinned_) {
        return true;
    }

    using RegisterFn = int (*)(void*, size_t, unsigned int);
    using UnregisterFn = int (*)(void*);

    // 1. Check already-loaded symbols in current process first (e.g. PyTorch's loaded cudart/hip)
    auto try_resolve = [&](void* handle, const char* reg_sym, const char* unreg_sym,
                           unsigned int flags, const char* backend_tag, bool own_handle) -> bool {
        auto reg_fn = reinterpret_cast<RegisterFn>(dlsym(handle, reg_sym));
        auto unreg_fn = reinterpret_cast<UnregisterFn>(dlsym(handle, unreg_sym));
        if (reg_fn != nullptr && unreg_fn != nullptr) {
            int rc = reg_fn(arena_, total_bytes_, flags);
            if (rc == 0) {
                gpu_pinned_ = true;
                pin_backend_ = backend_tag;
                host_unregister_fn_ = unreg_fn;
                if (own_handle) {
                    runtime_lib_ = handle;
                }
                return true;
            }
        }
        return false;
    };

    // cudaHostRegisterPortable = 0x01
    if (try_resolve(RTLD_DEFAULT, "cudaHostRegister", "cudaHostUnregister", 0x01u, "cuda_rtld_default", false)) {
        return true;
    }
    if (try_resolve(RTLD_DEFAULT, "hipHostRegister", "hipHostUnregister", 0x01u, "hip_rtld_default", false)) {
        return true;
    }

    // 2. Fallback to explicit dlopen of common CUDA / ROCm-HIP runtime libraries
    const char* cuda_candidates[] = {
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so",
    };
    for (const char* soname : cuda_candidates) {
        void* h = dlopen(soname, RTLD_LAZY | RTLD_LOCAL);
        if (h != nullptr) {
            if (try_resolve(h, "cudaHostRegister", "cudaHostUnregister", 0x01u, soname, true)) {
                return true;
            }
            dlclose(h);
        }
    }

    const char* hip_candidates[] = {
        "libamdhip64.so.6",
        "libamdhip64.so",
    };
    for (const char* soname : hip_candidates) {
        void* h = dlopen(soname, RTLD_LAZY | RTLD_LOCAL);
        if (h != nullptr) {
            if (try_resolve(h, "hipHostRegister", "hipHostUnregister", 0x01u, soname, true)) {
                return true;
            }
            dlclose(h);
        }
    }

    return false;
}

bool PinnedSlabPool::contains(const Key128& key) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = index_.find(key);
    if (it == index_.end()) {
        return false;
    }
    return metas_[it->second].state == SlabState::READY;
}

bool PinnedSlabPool::has_all_layers(const Key128& base_key, uint32_t num_layers) const {
    if (num_layers == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    for (uint32_t l = 0; l < num_layers; ++l) {
        auto it = index_.find(derive_layer_key(base_key, l));
        if (it == index_.end() || metas_[it->second].state != SlabState::READY) {
            return false;
        }
    }
    return true;
}

size_t PinnedSlabPool::count_contiguous_multilayer_hits(
    const std::vector<Key128>& base_keys,
    uint32_t num_layers
) const {
    if (base_keys.empty() || num_layers == 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(mu_);
    size_t hit_blocks = 0;
    for (const auto& bk : base_keys) {
        bool ok = true;
        for (uint32_t l = 0; l < num_layers; ++l) {
            auto it = index_.find(derive_layer_key(bk, l));
            if (it == index_.end() || metas_[it->second].state != SlabState::READY) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            break;
        }
        ++hit_blocks;
    }
    return hit_blocks;
}

std::optional<int32_t> PinnedSlabPool::evict_one_locked() {
    // Walk from cold tail (back) toward hot head (front) to find first READY slab with pin_count == 0
    for (auto rit = lru_list_.rbegin(); rit != lru_list_.rend(); ++rit) {
        int32_t sid = *rit;
        SlabMeta& m = metas_[sid];
        if (m.state == SlabState::READY && m.pin_count == 0) {
            index_.erase(m.key);
            // Convert reverse_iterator to normal iterator for erase
            auto forward_it = std::next(rit).base();
            lru_list_.erase(forward_it);
            m.in_lru = false;
            m.state = SlabState::FREE;
            m.payload_bytes = 0;
            m.crc32c = 0;
            m.nvme_synced = false;
            ++evictions_;
            return sid;
        }
    }
    return std::nullopt;
}

std::optional<SlabHandle> PinnedSlabPool::allocate_for_write(
    const Key128& key,
    uint64_t session_hash
) {
    std::lock_guard<std::mutex> lock(mu_);

    // Deduplicate if already READY or currently WRITING
    auto existing = index_.find(key);
    if (existing != index_.end()) {
        return std::nullopt;
    }

    int32_t sid = -1;
    if (!free_list_.empty()) {
        sid = free_list_.back();
        free_list_.pop_back();
    } else {
        auto evicted = evict_one_locked();
        if (!evicted.has_value()) {
            ++rejected_allocs_;
            return std::nullopt;
        }
        sid = evicted.value();
    }

    SlabMeta& m = metas_[sid];
    m.key = key;
    m.session_hash = session_hash;
    m.payload_bytes = 0;
    m.crc32c = 0;
    m.pin_count = 1;  // Pinned by writer until commit_write or abort_write
    m.state = SlabState::WRITING;
    m.codec_mode = 0;
    m.nvme_synced = false;
    m.in_lru = false;

    index_[key] = sid;

    return SlabHandle{
        sid,
        static_cast<size_t>(sid) * slab_bytes_,
        0,
        0,
        0,
    };
}

void PinnedSlabPool::commit_write(
    int32_t slab_id,
    uint32_t payload_bytes,
    uint8_t codec_mode,
    bool compute_checksum,
    uint32_t precomputed_crc,
    bool nvme_synced,
    bool keep_pinned
) {
    if (slab_id < 0 || static_cast<size_t>(slab_id) >= num_slabs_) {
        throw std::out_of_range("commit_write: invalid slab_id");
    }
    if (payload_bytes > slab_bytes_) {
        throw std::invalid_argument("commit_write: payload_bytes exceeds slab_bytes");
    }

    uint32_t crc = precomputed_crc;
    if (compute_checksum && payload_bytes > 0) {
        // Compute outside mutex so checksum never blocks concurrent pool operations!
        crc = compute_crc32c(slab_ptr(slab_id), payload_bytes);
    }

    std::lock_guard<std::mutex> lock(mu_);
    SlabMeta& m = metas_[slab_id];
    if (m.state != SlabState::WRITING) {
        throw std::logic_error("commit_write called on non-WRITING slab");
    }

    m.payload_bytes = payload_bytes;
    m.crc32c = crc;
    m.codec_mode = codec_mode;
    m.nvme_synced = nvme_synced;
    m.state = SlabState::READY;

    lru_list_.push_front(slab_id);
    m.lru_it = lru_list_.begin();
    m.in_lru = true;

    if (!keep_pinned && m.pin_count > 0) {
        --m.pin_count;
    }
}

void PinnedSlabPool::abort_write(int32_t slab_id) {
    std::lock_guard<std::mutex> lock(mu_);
    if (slab_id < 0 || static_cast<size_t>(slab_id) >= num_slabs_) {
        return;
    }
    SlabMeta& m = metas_[slab_id];
    if (m.state != SlabState::WRITING) {
        return;
    }
    index_.erase(m.key);
    m.pin_count = 0;
    m.payload_bytes = 0;
    m.crc32c = 0;
    m.state = SlabState::FREE;
    free_list_.push_back(slab_id);
}

std::optional<SlabHandle> PinnedSlabPool::acquire_read(const Key128& key, bool verify_checksum) {
    SlabHandle handle{};
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = index_.find(key);
        if (it == index_.end()) {
            ++misses_;
            return std::nullopt;
        }
        int32_t sid = it->second;
        SlabMeta& m = metas_[sid];
        if (m.state != SlabState::READY) {
            ++misses_;
            return std::nullopt;
        }

        ++hits_;
        ++m.pin_count;
        if (m.in_lru && m.lru_it != lru_list_.begin()) {
            lru_list_.splice(lru_list_.begin(), lru_list_, m.lru_it);
        }
        handle = SlabHandle{
            sid,
            static_cast<size_t>(sid) * slab_bytes_,
            m.payload_bytes,
            m.crc32c,
            m.codec_mode,
        };
    }

    if (verify_checksum && handle.payload_bytes > 0 && handle.crc32c != 0) {
        uint32_t actual = compute_crc32c(slab_ptr(handle.slab_id), handle.payload_bytes);
        if (actual != handle.crc32c) {
            release_pin(handle.slab_id);
            throw std::runtime_error("PinnedSlabPool: CRC32C mismatch detected on slab read");
        }
    }
    return handle;
}

void PinnedSlabPool::release_pin(int32_t slab_id) {
    std::lock_guard<std::mutex> lock(mu_);
    if (slab_id < 0 || static_cast<size_t>(slab_id) >= num_slabs_) {
        throw std::out_of_range("release_pin: invalid slab_id");
    }
    SlabMeta& m = metas_[slab_id];
    if (m.pin_count <= 0) {
        throw std::logic_error("release_pin: pin_count underflow");
    }
    --m.pin_count;
}

size_t PinnedSlabPool::demote_session(uint64_t session_hash) {
    if (session_hash == 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(mu_);
    size_t moved = 0;
    std::vector<int32_t> target_slabs;
    for (int32_t sid : lru_list_) {
        if (metas_[sid].session_hash == session_hash && metas_[sid].state == SlabState::READY) {
            target_slabs.push_back(sid);
        }
    }
    for (int32_t sid : target_slabs) {
        SlabMeta& m = metas_[sid];
        if (m.in_lru) {
            lru_list_.splice(lru_list_.end(), lru_list_, m.lru_it);
            ++moved;
        }
    }
    return moved;
}

std::vector<PinnedSlabPool::ColdDirtyItem> PinnedSlabPool::acquire_cold_dirty_batch(size_t max_items) {
    std::vector<ColdDirtyItem> batch;
    if (max_items == 0) {
        return batch;
    }
    std::lock_guard<std::mutex> lock(mu_);
    batch.reserve(max_items);
    for (auto rit = lru_list_.rbegin(); rit != lru_list_.rend() && batch.size() < max_items; ++rit) {
        int32_t sid = *rit;
        SlabMeta& m = metas_[sid];
        if (m.state == SlabState::READY && !m.nvme_synced) {
            ++m.pin_count;
            batch.push_back(ColdDirtyItem{
                m.key,
                sid,
                static_cast<size_t>(sid) * slab_bytes_,
                m.payload_bytes,
                m.crc32c,
                m.codec_mode,
            });
        }
    }
    return batch;
}

void PinnedSlabPool::mark_nvme_synced(int32_t slab_id, bool release_acquired_pin) {
    std::lock_guard<std::mutex> lock(mu_);
    if (slab_id < 0 || static_cast<size_t>(slab_id) >= num_slabs_) {
        return;
    }
    SlabMeta& m = metas_[slab_id];
    if (m.state == SlabState::READY) {
        m.nvme_synced = true;
    }
    if (release_acquired_pin && m.pin_count > 0) {
        --m.pin_count;
    }
}

std::pair<size_t, size_t> PinnedSlabPool::gather_batch_contiguous(
    const std::vector<Key128>& keys,
    uint8_t* dst_buf,
    size_t dst_capacity,
    int32_t* out_offsets
) {
    struct Item {
        int32_t slab_id;
        uint32_t nbytes;
        size_t dst_off;
    };
    std::vector<Item> items;
    items.reserve(keys.size());
    size_t cursor = 0;

    {
        std::lock_guard<std::mutex> lock(mu_);
        for (size_t i = 0; i < keys.size(); ++i) {
            auto it = index_.find(keys[i]);
            if (it == index_.end() || metas_[it->second].state != SlabState::READY) {
                ++misses_;
                out_offsets[i] = -1;
                continue;
            }
            int32_t sid = it->second;
            SlabMeta& m = metas_[sid];
            size_t aligned_cursor = (cursor + 15) & ~static_cast<size_t>(15);
            if (aligned_cursor + m.payload_bytes > dst_capacity) {
                throw std::overflow_error("gather_batch_contiguous: dst_capacity exceeded");
            }
            ++hits_;
            ++m.pin_count;
            if (m.in_lru && m.lru_it != lru_list_.begin()) {
                lru_list_.splice(lru_list_.begin(), lru_list_, m.lru_it);
            }
            out_offsets[i] = static_cast<int32_t>(aligned_cursor);
            items.push_back(Item{sid, m.payload_bytes, aligned_cursor});
            cursor = aligned_cursor + m.payload_bytes;
        }
    }

    // Copy outside mutex so readers/NVMe threads run concurrently!
    for (const auto& it : items) {
        std::memcpy(dst_buf + it.dst_off, slab_ptr(it.slab_id), it.nbytes);
    }

    if (!items.empty()) {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto& it : items) {
            if (metas_[it.slab_id].pin_count > 0) {
                --metas_[it.slab_id].pin_count;
            }
        }
    }

    return {cursor, items.size()};
}

std::pair<size_t, size_t> PinnedSlabPool::store_batch_flat(
    const std::vector<Key128>& keys,
    const std::vector<uint64_t>& session_hashes,
    const uint8_t* src_buf,
    const int32_t* offsets,
    const int32_t* sizes,
    uint8_t codec_mode
) {
    struct WriteSlot {
        int32_t slab_id;
        size_t req_idx;
        uint32_t nbytes;
        uint32_t crc;
    };
    std::vector<WriteSlot> reserved;
    reserved.reserve(keys.size());
    size_t total_bytes = 0;

    {
        std::lock_guard<std::mutex> lock(mu_);
        for (size_t i = 0; i < keys.size(); ++i) {
            uint32_t sz = static_cast<uint32_t>(sizes[i]);
            if (sz == 0 || sz > slab_bytes_ || offsets[i] < 0) {
                continue;
            }
            if (index_.find(keys[i]) != index_.end()) {
                continue;
            }
            int32_t sid = -1;
            if (!free_list_.empty()) {
                sid = free_list_.back();
                free_list_.pop_back();
            } else {
                auto ev = evict_one_locked();
                if (!ev.has_value()) {
                    ++rejected_allocs_;
                    continue;
                }
                sid = ev.value();
            }
            SlabMeta& m = metas_[sid];
            m.key = keys[i];
            m.session_hash = (i < session_hashes.size()) ? session_hashes[i] : 0;
            m.payload_bytes = 0;
            m.crc32c = 0;
            m.pin_count = 1;
            m.state = SlabState::WRITING;
            m.codec_mode = codec_mode;
            m.nvme_synced = false;
            m.in_lru = false;
            index_[keys[i]] = sid;

            reserved.push_back(WriteSlot{sid, i, sz, 0});
            total_bytes += sz;
        }
    }

    // Perform memcpy + hardware SSE4.2 CRC32C outside mutex!
    for (auto& w : reserved) {
        const uint8_t* src = src_buf + static_cast<size_t>(offsets[w.req_idx]);
        uint8_t* dst = slab_ptr(w.slab_id);
        std::memcpy(dst, src, w.nbytes);
        w.crc = compute_crc32c(dst, w.nbytes);
    }

    if (!reserved.empty()) {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto& w : reserved) {
            SlabMeta& m = metas_[w.slab_id];
            m.payload_bytes = w.nbytes;
            m.crc32c = w.crc;
            m.state = SlabState::READY;
            lru_list_.push_front(w.slab_id);
            m.lru_it = lru_list_.begin();
            m.in_lru = true;
            if (m.pin_count > 0) {
                --m.pin_count;
            }
        }
    }

    return {total_bytes, reserved.size()};
}

std::pair<size_t, size_t> PinnedSlabPool::prepare_batch_h2d(
    const std::vector<Key128>& keys,
    uint64_t dst_gpu_base,
    size_t max_packet_stride,
    uint64_t* out_srcs,
    uint64_t* out_dsts,
    uint64_t* out_sizes,
    int32_t* out_slab_ids
) {
    size_t total_bytes = 0;
    size_t n = 0;
    std::lock_guard<std::mutex> lock(mu_);
    for (size_t i = 0; i < keys.size(); ++i) {
        auto it = index_.find(keys[i]);
        if (it == index_.end() || metas_[it->second].state != SlabState::READY) {
            ++misses_;
            continue;
        }
        int32_t sid = it->second;
        SlabMeta& m = metas_[sid];
        if (m.payload_bytes == 0) {
            ++misses_;
            continue;
        }
        ++hits_;
        ++m.pin_count;
        if (m.in_lru && m.lru_it != lru_list_.begin()) {
            lru_list_.splice(lru_list_.begin(), lru_list_, m.lru_it);
        }
        out_srcs[n] = reinterpret_cast<uint64_t>(slab_ptr(sid));
        out_dsts[n] = dst_gpu_base + static_cast<uint64_t>(i * max_packet_stride);
        out_sizes[n] = static_cast<uint64_t>(m.payload_bytes);
        out_slab_ids[n] = sid;
        total_bytes += m.payload_bytes;
        ++n;
    }
    return {total_bytes, n};
}

void PinnedSlabPool::release_pins_batch(const int32_t* slab_ids, size_t count) {
    if (count == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    for (size_t i = 0; i < count; ++i) {
        int32_t sid = slab_ids[i];
        if (sid >= 0 && static_cast<size_t>(sid) < num_slabs_ && metas_[sid].pin_count > 0) {
            --metas_[sid].pin_count;
        }
    }
}

std::pair<size_t, size_t> PinnedSlabPool::prepare_batch_d2h(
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
) {
    size_t total_bytes = 0;
    size_t n = 0;
    const size_t num_sess = session_hashes.size();
    std::lock_guard<std::mutex> lock(mu_);
    for (size_t i = 0; i < keys.size(); ++i) {
        int32_t raw_sz = sizes[i];
        if (raw_sz <= 0 || static_cast<size_t>(raw_sz) > slab_bytes_) {
            continue;
        }
        if (index_.find(keys[i]) != index_.end()) {
            continue;
        }
        int32_t sid = -1;
        if (!free_list_.empty()) {
            sid = free_list_.back();
            free_list_.pop_back();
        } else {
            auto ev = evict_one_locked();
            if (!ev.has_value()) {
                ++rejected_allocs_;
                continue;
            }
            sid = ev.value();
        }
        SlabMeta& m = metas_[sid];
        m.key = keys[i];
        m.session_hash = (num_sess > 0) ? session_hashes[i % num_sess] : 0;
        m.payload_bytes = 0;
        m.crc32c = 0;
        m.pin_count = 1;
        m.state = SlabState::WRITING;
        m.codec_mode = codec_mode;
        m.nvme_synced = false;
        m.in_lru = false;
        index_[keys[i]] = sid;

        out_dsts[n] = reinterpret_cast<uint64_t>(slab_ptr(sid));
        out_srcs[n] = src_gpu_base + static_cast<uint64_t>(i * max_packet_stride);
        out_sizes[n] = static_cast<uint64_t>(raw_sz);
        out_slab_ids[n] = sid;
        total_bytes += static_cast<size_t>(raw_sz);
        ++n;
    }
    return {total_bytes, n};
}

void PinnedSlabPool::commit_batch_d2h(
    const int32_t* slab_ids,
    const uint64_t* sizes,
    size_t count,
    uint8_t codec_mode,
    bool compute_checksum
) {
    if (count == 0) {
        return;
    }

    // Phase 1: Validate slab state and payload bounds under lock; abort invalid reservations cleanly.
    std::vector<uint8_t> valid(count, 0);
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (size_t i = 0; i < count; ++i) {
            int32_t sid = slab_ids[i];
            if (sid < 0 || static_cast<size_t>(sid) >= num_slabs_) {
                continue;
            }
            SlabMeta& m = metas_[sid];
            if (m.state != SlabState::WRITING) {
                continue;
            }
            uint64_t raw_sz = sizes[i];
            if (raw_sz == 0 || raw_sz > slab_bytes_) {
                index_.erase(m.key);
                m.pin_count = 0;
                m.payload_bytes = 0;
                m.crc32c = 0;
                m.state = SlabState::FREE;
                free_list_.push_back(sid);
                ++rejected_allocs_;
                continue;
            }
            // Slab remains in WRITING with pin_count >= 1, safe for lock-free CRC32C read.
            valid[i] = 1;
        }
    }

    // Phase 2: Compute hardware CRC-32C outside mutex only on validated in-bounds slabs.
    std::vector<uint32_t> crcs(count, 0);
    if (compute_checksum) {
        size_t total_valid_bytes = 0;
        for (size_t i = 0; i < count; ++i) {
            if (valid[i]) {
                total_valid_bytes += static_cast<size_t>(sizes[i]);
            }
        }
        if (total_valid_bytes >= (512u * 1024u) && count >= 4) {
            const size_t n_workers = std::min<size_t>(4, count);
            std::vector<std::thread> workers;
            workers.reserve(n_workers - 1);
            auto run_slice = [&](size_t tid) {
                for (size_t i = tid; i < count; i += n_workers) {
                    if (valid[i]) {
                        crcs[i] = compute_crc32c(
                            slab_ptr(slab_ids[i]),
                            static_cast<size_t>(sizes[i])
                        );
                    }
                }
            };
            for (size_t t = 1; t < n_workers; ++t) {
                workers.emplace_back(run_slice, t);
            }
            run_slice(0);
            for (auto& th : workers) {
                th.join();
            }
        } else {
            for (size_t i = 0; i < count; ++i) {
                if (valid[i]) {
                    crcs[i] = compute_crc32c(
                        slab_ptr(slab_ids[i]),
                        static_cast<size_t>(sizes[i])
                    );
                }
            }
        }
    }

    // Phase 3: Publish validated slabs to READY and release writer pin.
    std::lock_guard<std::mutex> lock(mu_);
    for (size_t i = 0; i < count; ++i) {
        if (!valid[i]) {
            continue;
        }
        int32_t sid = slab_ids[i];
        SlabMeta& m = metas_[sid];
        if (m.state != SlabState::WRITING) {
            continue;
        }
        m.payload_bytes = static_cast<uint32_t>(sizes[i]);
        m.crc32c = crcs[i];
        m.codec_mode = codec_mode;
        m.state = SlabState::READY;
        lru_list_.push_front(sid);
        m.lru_it = lru_list_.begin();
        m.in_lru = true;
        if (m.pin_count > 0) {
            --m.pin_count;
        }
    }
}

std::pair<size_t, size_t> PinnedSlabPool::prepare_multilayer_h2d(
    const std::vector<Key128>& base_keys,
    uint32_t num_layers,
    uint64_t dst_gpu_base,
    size_t max_packet_stride,
    uint64_t* out_srcs,
    uint64_t* out_dsts,
    uint64_t* out_sizes,
    int32_t* out_slab_ids
) {
    const size_t num_blocks = base_keys.size();
    if (num_blocks == 0 || num_layers == 0) {
        return {0, 0};
    }
    size_t total_bytes = 0;
    size_t n = 0;
    std::lock_guard<std::mutex> lock(mu_);
    for (uint32_t l = 0; l < num_layers; ++l) {
        for (size_t b = 0; b < num_blocks; ++b) {
            const Key128 lk = derive_layer_key(base_keys[b], l);
            auto it = index_.find(lk);
            if (it == index_.end()) {
                ++misses_;
                continue;
            }
            const int32_t sid = it->second;
            SlabMeta& m = metas_[sid];
            if (m.state != SlabState::READY || m.payload_bytes == 0) {
                ++misses_;
                continue;
            }
            ++hits_;
            ++m.pin_count;
            if (m.in_lru && m.lru_it != lru_list_.begin()) {
                lru_list_.splice(lru_list_.begin(), lru_list_, m.lru_it);
            }
            const size_t pkt_idx = static_cast<size_t>(l) * num_blocks + b;
            out_srcs[n] = reinterpret_cast<uint64_t>(slab_ptr(sid));
            out_dsts[n] = dst_gpu_base + static_cast<uint64_t>(pkt_idx * max_packet_stride);
            out_sizes[n] = static_cast<uint64_t>(m.payload_bytes);
            out_slab_ids[n] = sid;
            total_bytes += m.payload_bytes;
            ++n;
        }
    }
    return {total_bytes, n};
}

std::pair<size_t, size_t> PinnedSlabPool::prepare_multilayer_d2h(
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
) {
    const size_t num_blocks = base_keys.size();
    if (num_blocks == 0 || num_layers == 0) {
        return {0, 0};
    }
    size_t total_bytes = 0;
    size_t n = 0;
    const size_t num_sess = session_hashes.size();
    std::lock_guard<std::mutex> lock(mu_);
    for (uint32_t l = 0; l < num_layers; ++l) {
        for (size_t b = 0; b < num_blocks; ++b) {
            const size_t pkt_idx = static_cast<size_t>(l) * num_blocks + b;
            const int32_t raw_sz = sizes[pkt_idx];
            if (raw_sz <= 0 || static_cast<size_t>(raw_sz) > slab_bytes_) {
                continue;
            }
            const Key128 lk = derive_layer_key(base_keys[b], l);
            if (index_.find(lk) != index_.end()) {
                continue;
            }
            int32_t sid = -1;
            if (!free_list_.empty()) {
                sid = free_list_.back();
                free_list_.pop_back();
            } else {
                auto ev = evict_one_locked();
                if (!ev.has_value()) {
                    ++rejected_allocs_;
                    continue;
                }
                sid = ev.value();
            }
            SlabMeta& m = metas_[sid];
            m.key = lk;
            m.session_hash = (num_sess > 0) ? session_hashes[b % num_sess] : 0;
            m.payload_bytes = 0;
            m.crc32c = 0;
            m.pin_count = 1;
            m.state = SlabState::WRITING;
            m.codec_mode = codec_mode;
            m.nvme_synced = false;
            m.in_lru = false;
            index_[lk] = sid;

            out_dsts[n] = reinterpret_cast<uint64_t>(slab_ptr(sid));
            out_srcs[n] = src_gpu_base + static_cast<uint64_t>(pkt_idx * max_packet_stride);
            out_sizes[n] = static_cast<uint64_t>(raw_sz);
            out_slab_ids[n] = sid;
            total_bytes += static_cast<size_t>(raw_sz);
            ++n;
        }
    }
    return {total_bytes, n};
}

SlabStats PinnedSlabPool::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    size_t ready_cnt = 0;
    size_t pinned_cnt = 0;
    for (const auto& m : metas_) {
        if (m.state == SlabState::READY) {
            ++ready_cnt;
        }
        if (m.pin_count > 0) {
            ++pinned_cnt;
        }
    }
    return SlabStats{
        num_slabs_,
        slab_bytes_,
        free_list_.size(),
        ready_cnt,
        pinned_cnt,
        hits_,
        misses_,
        evictions_,
        rejected_allocs_,
        gpu_pinned_,
        pin_backend_,
    };
}

}  // namespace prismkv
