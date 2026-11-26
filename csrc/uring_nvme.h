#pragma once

#include "slab_pool.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace prismkv {

struct NvmeStats {
    std::string backend;
    size_t max_slots{0};
    size_t slot_bytes{0};
    size_t used_slots{0};
    uint64_t writes_completed{0};
    uint64_t reads_completed{0};
    uint64_t bytes_written{0};
    uint64_t bytes_read{0};
    uint64_t crc_errors{0};
    uint64_t evictions{0};
    uint64_t inflight_ops{0};
};

class UringNvmeTier {
public:
    UringNvmeTier(
        const std::string& file_path,
        size_t max_slots,
        size_t slot_bytes,
        uint32_t queue_depth = 128,
        bool direct_io = false
    );
    ~UringNvmeTier();

    UringNvmeTier(const UringNvmeTier&) = delete;
    UringNvmeTier& operator=(const UringNvmeTier&) = delete;

    const std::string& backend_name() const noexcept { return backend_name_; }
    bool direct_io() const noexcept { return direct_io_; }
    bool contains(const Key128& key) const;

    // Asynchronously spill up to `max_batch` cold dirty slabs from `pool` onto NVMe.
    // Returns number of slabs queued for spill.
    size_t spill_from_pool_async(PinnedSlabPool& pool, size_t max_batch = 32);

    // Asynchronously promote a batch of keys from NVMe directly into `pool` Pinned DRAM slabs!
    // Verified by hardware CRC32C in the C++ reaper thread without holding Python's GIL.
    // Returns number of keys queued for promotion (skips keys already in `pool` or absent on NVMe).
    size_t promote_to_pool_async(PinnedSlabPool& pool, const std::vector<Key128>& keys, uint64_t session_hash = 0);

    // Synchronous convenience method: wait until all currently queued/in-flight ops finish.
    void flush();

    // Wait ONLY for queued/in-flight PROMOTE_READ ops to finish (never blocked by background SPILL_WRITEs!).
    void flush_reads();

    NvmeStats stats() const;

private:
    enum class OpKind : uint8_t {
        SPILL_WRITE = 1,
        PROMOTE_READ = 2,
    };

    struct NvmeSlotMeta {
        Key128 key{};
        uint32_t payload_bytes{0};
        uint32_t crc32c{0};
        uint8_t codec_mode{0};
        int32_t ref_count{0};
        bool occupied{false};
        bool in_lru{false};
        std::list<int32_t>::iterator lru_it{};
    };

    struct PendingTask {
        OpKind kind;
        uint64_t req_id;
        PinnedSlabPool* pool;
        Key128 key;
        int32_t slab_id;
        int32_t nvme_slot;
        uint32_t aligned_bytes;
        uint32_t payload_bytes;
        uint32_t expected_crc;
        uint8_t codec_mode;
    };

    std::string file_path_;
    size_t max_slots_{0};
    size_t slot_bytes_{0};
    uint32_t queue_depth_{128};
    bool direct_io_{false};
    int fd_{-1};
    std::string backend_name_{"uninitialized"};

    // Linux io_uring ring state
    bool use_uring_{false};
    int ring_fd_{-1};
    void* sq_ring_ptr_{nullptr};
    size_t sq_ring_sz_{0};
    void* cq_ring_ptr_{nullptr};
    size_t cq_ring_sz_{0};
    void* sqes_ptr_{nullptr};
    size_t sqes_sz_{0};

    uint32_t* sq_head_{nullptr};
    uint32_t* sq_tail_{nullptr};
    uint32_t* sq_ring_mask_{nullptr};
    uint32_t* sq_array_{nullptr};

    uint32_t* cq_head_{nullptr};
    uint32_t* cq_tail_{nullptr};
    uint32_t* cq_ring_mask_{nullptr};
    void* cqes_base_{nullptr};

    mutable std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_idle_;
    std::condition_variable cv_reads_done_;
    bool stop_{false};

    std::vector<NvmeSlotMeta> slots_;
    std::vector<int32_t> free_slots_;
    std::list<int32_t> lru_slots_;
    std::unordered_map<Key128, int32_t, Key128Hasher> index_;

    std::deque<PendingTask> submit_queue_;
    std::unordered_map<uint64_t, PendingTask> inflight_map_;
    size_t pending_reads_{0};
    size_t inflight_writes_{0};
    uint64_t next_req_id_{1};

    std::atomic<uint64_t> writes_completed_{0};
    std::atomic<uint64_t> reads_completed_{0};
    std::atomic<uint64_t> bytes_written_{0};
    std::atomic<uint64_t> bytes_read_{0};
    std::atomic<uint64_t> crc_errors_{0};
    std::atomic<uint64_t> evictions_{0};

    std::thread worker_thread_;

    bool init_io_uring();
    void teardown_io_uring() noexcept;
    int32_t allocate_slot_locked();
    void worker_loop();
    void complete_task(PendingTask task, int32_t res);
};

}  // namespace prismkv
