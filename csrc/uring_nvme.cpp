#include "uring_nvme.h"
#include "crc32c.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifdef __linux__
#include <linux/io_uring.h>
#endif

namespace prismkv {

namespace {

size_t align_page(size_t val) noexcept {
    constexpr size_t kPage = 4096;
    return (val + kPage - 1) & ~(kPage - 1);
}

#ifdef __linux__
int sys_io_uring_setup(unsigned entries, struct io_uring_params* p) {
    return static_cast<int>(syscall(__NR_io_uring_setup, entries, p));
}

int sys_io_uring_enter(int ring_fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return static_cast<int>(syscall(__NR_io_uring_enter, ring_fd, to_submit, min_complete, flags, nullptr, 0));
}
#endif

}  // namespace

UringNvmeTier::UringNvmeTier(
    const std::string& file_path,
    size_t max_slots,
    size_t slot_bytes,
    uint32_t queue_depth,
    bool direct_io
)
    : file_path_(file_path),
      max_slots_(max_slots),
      slot_bytes_(align_page(slot_bytes)),
      queue_depth_(std::max<uint32_t>(8, queue_depth)),
      direct_io_(false) {
    if (max_slots_ == 0 || slot_bytes_ == 0) {
        throw std::invalid_argument("UringNvmeTier: max_slots and slot_bytes must be > 0");
    }

    int base_flags = O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC;
#ifdef O_DIRECT
    if (direct_io) {
        fd_ = ::open(file_path_.c_str(), base_flags | O_DIRECT, 0600);
        if (fd_ >= 0) {
            direct_io_ = true;
        } else if (errno != EINVAL) {
            throw std::runtime_error("UringNvmeTier: failed to open backing file with O_DIRECT " +
                                     file_path_ + ": " + std::strerror(errno));
        }
    }
#else
    (void)direct_io;
#endif
    if (fd_ < 0) {
        fd_ = ::open(file_path_.c_str(), base_flags, 0600);
    }
    if (fd_ < 0) {
        throw std::runtime_error("UringNvmeTier: failed to open backing file " + file_path_ +
                                 ": " + std::strerror(errno));
    }

    // Reserve sparse file extent up to max capacity without blocking on zero-fill
    const off_t max_file_bytes = static_cast<off_t>(max_slots_) * static_cast<off_t>(slot_bytes_);
    if (::ftruncate(fd_, max_file_bytes) < 0) {
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("UringNvmeTier: ftruncate failed on " + file_path_ + ": " +
                                 std::strerror(errno));
    }

    slots_.resize(max_slots_);
    free_slots_.reserve(max_slots_);
    for (int32_t i = static_cast<int32_t>(max_slots_) - 1; i >= 0; --i) {
        free_slots_.push_back(i);
    }
    index_.reserve(max_slots_ * 2);

    if (init_io_uring()) {
        use_uring_ = true;
        backend_name_ = "io_uring";
    } else {
        use_uring_ = false;
        backend_name_ = "posix_pread_pwrite";
    }

    worker_thread_ = std::thread(&UringNvmeTier::worker_loop, this);
}

UringNvmeTier::~UringNvmeTier() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    cv_work_.notify_all();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
    teardown_io_uring();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool UringNvmeTier::init_io_uring() {
#ifdef __linux__
    struct io_uring_params params;
    std::memset(&params, 0, sizeof(params));

    int rfd = sys_io_uring_setup(queue_depth_, &params);
    if (rfd < 0) {
        return false;
    }
    ring_fd_ = rfd;

    size_t sq_sz = params.sq_off.array + params.sq_entries * sizeof(uint32_t);
    size_t cq_sz = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
    bool single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
    if (single_mmap) {
        sq_sz = std::max(sq_sz, cq_sz);
        cq_sz = sq_sz;
    }

    void* sq_ptr = ::mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                          ring_fd_, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) {
        teardown_io_uring();
        return false;
    }
    sq_ring_ptr_ = sq_ptr;
    sq_ring_sz_ = sq_sz;

    if (single_mmap) {
        cq_ring_ptr_ = sq_ring_ptr_;
        cq_ring_sz_ = 0;  // Shared with sq_ring_ptr_
    } else {
        void* cq_ptr = ::mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                              ring_fd_, IORING_OFF_CQ_RING);
        if (cq_ptr == MAP_FAILED) {
            teardown_io_uring();
            return false;
        }
        cq_ring_ptr_ = cq_ptr;
        cq_ring_sz_ = cq_sz;
    }

    size_t sqes_bytes = params.sq_entries * sizeof(struct io_uring_sqe);
    void* sqes = ::mmap(nullptr, sqes_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                        ring_fd_, IORING_OFF_SQES);
    if (sqes == MAP_FAILED) {
        teardown_io_uring();
        return false;
    }
    sqes_ptr_ = sqes;
    sqes_sz_ = sqes_bytes;

    auto* sq_base = static_cast<uint8_t*>(sq_ring_ptr_);
    sq_head_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.head);
    sq_tail_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.tail);
    sq_ring_mask_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.ring_mask);
    sq_array_ = reinterpret_cast<uint32_t*>(sq_base + params.sq_off.array);

    auto* cq_base = static_cast<uint8_t*>(cq_ring_ptr_);
    cq_head_ = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.head);
    cq_tail_ = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.tail);
    cq_ring_mask_ = reinterpret_cast<uint32_t*>(cq_base + params.cq_off.ring_mask);
    cqes_base_ = cq_base + params.cq_off.cqes;

    return true;
#else
    return false;
#endif
}

void UringNvmeTier::teardown_io_uring() noexcept {
    if (sqes_ptr_ != nullptr && sqes_sz_ > 0) {
        ::munmap(sqes_ptr_, sqes_sz_);
    }
    sqes_ptr_ = nullptr;
    sqes_sz_ = 0;

    if (cq_ring_ptr_ != nullptr && cq_ring_sz_ > 0 && cq_ring_ptr_ != sq_ring_ptr_) {
        ::munmap(cq_ring_ptr_, cq_ring_sz_);
    }
    cq_ring_ptr_ = nullptr;
    cq_ring_sz_ = 0;

    if (sq_ring_ptr_ != nullptr && sq_ring_sz_ > 0) {
        ::munmap(sq_ring_ptr_, sq_ring_sz_);
    }
    sq_ring_ptr_ = nullptr;
    sq_ring_sz_ = 0;

    if (ring_fd_ >= 0) {
        ::close(ring_fd_);
        ring_fd_ = -1;
    }
}

bool UringNvmeTier::contains(const Key128& key) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = index_.find(key);
    if (it == index_.end()) {
        return false;
    }
    return slots_[it->second].occupied;
}

int32_t UringNvmeTier::allocate_slot_locked() {
    if (!free_slots_.empty()) {
        int32_t s = free_slots_.back();
        free_slots_.pop_back();
        return s;
    }
    // Evict coldest slot with ref_count == 0
    for (auto rit = lru_slots_.rbegin(); rit != lru_slots_.rend(); ++rit) {
        int32_t s = *rit;
        NvmeSlotMeta& meta = slots_[s];
        if (meta.occupied && meta.ref_count == 0) {
            index_.erase(meta.key);
            auto fwd_it = std::next(rit).base();
            lru_slots_.erase(fwd_it);
            meta.in_lru = false;
            meta.occupied = false;
            evictions_.fetch_add(1, std::memory_order_relaxed);
            return s;
        }
    }
    return -1;
}

size_t UringNvmeTier::spill_from_pool_async(PinnedSlabPool& pool, size_t max_batch) {
    auto candidates = pool.acquire_cold_dirty_batch(max_batch);
    if (candidates.empty()) {
        return 0;
    }

    size_t queued = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto& item : candidates) {
            const size_t xfer_sz = direct_io_ ? align_page(item.payload_bytes) : item.payload_bytes;
            if (item.payload_bytes == 0 || xfer_sz > slot_bytes_ || xfer_sz > pool.slab_bytes()) {
                pool.release_pin(item.slab_id);
                continue;
            }
            auto existing = index_.find(item.key);
            if (existing != index_.end()) {
                // Already in NVMe or currently spilling
                if (slots_[existing->second].occupied) {
                    pool.mark_nvme_synced(item.slab_id, true);
                } else {
                    pool.release_pin(item.slab_id);
                }
                continue;
            }

            int32_t slot = allocate_slot_locked();
            if (slot < 0) {
                pool.release_pin(item.slab_id);
                continue;
            }

            NvmeSlotMeta& sm = slots_[slot];
            sm.key = item.key;
            sm.payload_bytes = item.payload_bytes;
            sm.crc32c = item.crc32c;
            sm.codec_mode = item.codec_mode;
            sm.ref_count = 1;
            sm.occupied = false;  // Becomes true only after CQE write succeeds
            sm.in_lru = false;
            index_[item.key] = slot;

            uint64_t rid = next_req_id_++;
            submit_queue_.push_back(PendingTask{
                OpKind::SPILL_WRITE,
                rid,
                &pool,
                item.key,
                item.slab_id,
                slot,
                static_cast<uint32_t>(xfer_sz),
                item.payload_bytes,
                item.crc32c,
                item.codec_mode,
            });
            ++queued;
        }
    }

    if (queued > 0) {
        cv_work_.notify_one();
    }
    return queued;
}

size_t UringNvmeTier::promote_to_pool_async(
    PinnedSlabPool& pool,
    const std::vector<Key128>& keys,
    uint64_t session_hash
) {
    if (keys.empty()) {
        return 0;
    }
    size_t queued = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        std::vector<PendingTask> read_tasks;
        read_tasks.reserve(keys.size());
        for (const auto& key : keys) {
            auto it = index_.find(key);
            if (it == index_.end()) {
                continue;
            }
            int32_t slot = it->second;
            NvmeSlotMeta& sm = slots_[slot];
            const size_t xfer_sz = direct_io_ ? align_page(sm.payload_bytes) : sm.payload_bytes;
            if (!sm.occupied || sm.payload_bytes == 0 || xfer_sz > pool.slab_bytes()) {
                continue;
            }

            // Reserve a WRITING slab in DRAM pool (returns nullopt if already in DRAM!)
            auto slab_opt = pool.allocate_for_write(key, session_hash);
            if (!slab_opt.has_value()) {
                continue;
            }

            ++sm.ref_count;
            if (sm.in_lru && sm.lru_it != lru_slots_.begin()) {
                lru_slots_.splice(lru_slots_.begin(), lru_slots_, sm.lru_it);
            }

            uint64_t rid = next_req_id_++;
            read_tasks.push_back(PendingTask{
                OpKind::PROMOTE_READ,
                rid,
                &pool,
                key,
                slab_opt->slab_id,
                slot,
                static_cast<uint32_t>(xfer_sz),
                sm.payload_bytes,
                sm.crc32c,
                sm.codec_mode,
            });
            ++pending_reads_;
            ++queued;
        }
        // Preempt background SPILL_WRITE tasks while preserving sequential block read order!
        for (auto it = read_tasks.rbegin(); it != read_tasks.rend(); ++it) {
            submit_queue_.push_front(std::move(*it));
        }
    }

    if (queued > 0) {
        cv_work_.notify_one();
    }
    return queued;
}

void UringNvmeTier::flush() {
    std::unique_lock<std::mutex> lock(mu_);
    cv_idle_.wait(lock, [&]() {
        return submit_queue_.empty() && inflight_map_.empty();
    });
}

void UringNvmeTier::flush_reads() {
    std::unique_lock<std::mutex> lock(mu_);
    cv_reads_done_.wait(lock, [&]() {
        return pending_reads_ == 0;
    });
}

void UringNvmeTier::complete_task(PendingTask task, int32_t res) {
    const bool io_ok = (res >= 0 && static_cast<uint32_t>(res) == task.aligned_bytes);

    if (task.kind == OpKind::SPILL_WRITE) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            NvmeSlotMeta& sm = slots_[task.nvme_slot];
            if (sm.ref_count > 0) {
                --sm.ref_count;
            }
            if (io_ok) {
                sm.occupied = true;
                lru_slots_.push_front(task.nvme_slot);
                sm.lru_it = lru_slots_.begin();
                sm.in_lru = true;
            } else {
                index_.erase(task.key);
                sm.occupied = false;
                free_slots_.push_back(task.nvme_slot);
            }
        }
        if (io_ok) {
            task.pool->mark_nvme_synced(task.slab_id, true);
            writes_completed_.fetch_add(1, std::memory_order_relaxed);
            bytes_written_.fetch_add(task.payload_bytes, std::memory_order_relaxed);
        } else {
            task.pool->release_pin(task.slab_id);
        }
    } else {
        // PROMOTE_READ: verify CRC32C outside mutex before committing slab to READY!
        bool crc_ok = false;
        if (io_ok) {
            uint32_t actual_crc = compute_crc32c(task.pool->slab_ptr(task.slab_id), task.payload_bytes);
            crc_ok = (task.expected_crc == 0 || actual_crc == task.expected_crc);
            if (!crc_ok) {
                crc_errors_.fetch_add(1, std::memory_order_relaxed);
            }
        }

        {
            std::lock_guard<std::mutex> lock(mu_);
            NvmeSlotMeta& sm = slots_[task.nvme_slot];
            if (sm.ref_count > 0) {
                --sm.ref_count;
            }
            if (!(io_ok && crc_ok) && sm.ref_count == 0) {
                // Self-healing quarantine: evict corrupted NVMe slot so future lookups recompute!
                if (sm.in_lru) {
                    lru_slots_.erase(sm.lru_it);
                    sm.in_lru = false;
                }
                auto it = index_.find(task.key);
                if (it != index_.end() && it->second == task.nvme_slot) {
                    index_.erase(it);
                }
                sm.occupied = false;
                sm.payload_bytes = 0;
                sm.crc32c = 0;
                free_slots_.push_back(task.nvme_slot);
            }
        }

        if (io_ok && crc_ok) {
            task.pool->commit_write(
                task.slab_id,
                task.payload_bytes,
                task.codec_mode,
                /*compute_checksum=*/false,
                task.expected_crc,
                /*nvme_synced=*/true,
                /*keep_pinned=*/false
            );
            reads_completed_.fetch_add(1, std::memory_order_relaxed);
            bytes_read_.fetch_add(task.payload_bytes, std::memory_order_relaxed);
        } else {
            task.pool->abort_write(task.slab_id);
        }

        {
            std::lock_guard<std::mutex> lock(mu_);
            if (pending_reads_ > 0) {
                --pending_reads_;
            }
            if (pending_reads_ == 0) {
                cv_reads_done_.notify_all();
            }
        }
    }
}

void UringNvmeTier::worker_loop() {
    const size_t max_write_inflight = (slot_bytes_ >= (512ULL << 10))
                                          ? std::max<size_t>(2, queue_depth_ / 16)
                                          : std::max<size_t>(4, queue_depth_ / 2);

    while (true) {
        std::vector<PendingTask> batch;
        bool has_inflight = false;

        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_work_.wait(lock, [&]() {
                return stop_ || !inflight_map_.empty() ||
                       (!submit_queue_.empty() &&
                        (submit_queue_.front().kind == OpKind::PROMOTE_READ ||
                         inflight_writes_ < max_write_inflight));
            });
            if (stop_ && submit_queue_.empty() && inflight_map_.empty()) {
                break;
            }

            size_t room = 0;
            if (inflight_map_.size() < queue_depth_) {
                room = queue_depth_ - inflight_map_.size();
            }
            size_t batch_writes = 0;
            while (!submit_queue_.empty() && batch.size() < room) {
                if (submit_queue_.front().kind == OpKind::SPILL_WRITE &&
                    (inflight_writes_ + batch_writes) >= max_write_inflight) {
                    break;
                }
                if (submit_queue_.front().kind == OpKind::SPILL_WRITE) {
                    ++batch_writes;
                }
                batch.push_back(submit_queue_.front());
                submit_queue_.pop_front();
            }
            has_inflight = !inflight_map_.empty();
        }

#ifdef __linux__
        if (use_uring_) {
            uint32_t to_submit = 0;
            if (!batch.empty()) {
                auto* sqes = static_cast<struct io_uring_sqe*>(sqes_ptr_);
                uint32_t tail = *sq_tail_;
                const uint32_t mask = *sq_ring_mask_;

                {
                    std::lock_guard<std::mutex> lock(mu_);
                    for (const auto& task : batch) {
                        uint32_t idx = tail & mask;
                        struct io_uring_sqe* sqe = &sqes[idx];
                        std::memset(sqe, 0, sizeof(*sqe));
                        sqe->opcode = (task.kind == OpKind::SPILL_WRITE)
                                          ? IORING_OP_WRITE
                                          : IORING_OP_READ;
                        sqe->fd = fd_;
                        sqe->off = static_cast<uint64_t>(task.nvme_slot) * slot_bytes_;
                        sqe->addr = reinterpret_cast<uint64_t>(task.pool->slab_ptr(task.slab_id));
                        sqe->len = task.aligned_bytes;
                        sqe->user_data = task.req_id;

                        sq_array_[idx] = idx;
                        ++tail;
                        ++to_submit;
                        if (task.kind == OpKind::SPILL_WRITE) {
                            ++inflight_writes_;
                        }
                        inflight_map_.emplace(task.req_id, task);
                    }
                }
                __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);
                has_inflight = true;
            }

            if (to_submit > 0 || has_inflight) {
                int rc = sys_io_uring_enter(ring_fd_, to_submit, 1, IORING_ENTER_GETEVENTS);
                if (rc < 0 && errno != EINTR && errno != EAGAIN) {
                    // Unrecoverable ring error: fail in-flight gracefully
                }
            }

            std::vector<std::pair<PendingTask, int32_t>> completed;
            {
                auto* cqes = static_cast<struct io_uring_cqe*>(cqes_base_);
                uint32_t head = *cq_head_;
                const uint32_t tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
                const uint32_t mask = *cq_ring_mask_;

                if (head != tail) {
                    std::lock_guard<std::mutex> lock(mu_);
                    while (head != tail) {
                        const struct io_uring_cqe& cqe = cqes[head & mask];
                        auto it = inflight_map_.find(cqe.user_data);
                        if (it != inflight_map_.end()) {
                            if (it->second.kind == OpKind::SPILL_WRITE && inflight_writes_ > 0) {
                                --inflight_writes_;
                            }
                            completed.emplace_back(it->second, cqe.res);
                            inflight_map_.erase(it);
                        }
                        ++head;
                    }
                    __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
                }
            }

            for (auto& kv : completed) {
                complete_task(std::move(kv.first), kv.second);
            }

            {
                std::lock_guard<std::mutex> lock(mu_);
                if (submit_queue_.empty() && inflight_map_.empty()) {
                    cv_idle_.notify_all();
                }
            }
            continue;
        }
#endif

        // Portable POSIX pread/pwrite fallback
        for (auto& task : batch) {
            const off_t offset = static_cast<off_t>(task.nvme_slot) * static_cast<off_t>(slot_bytes_);
            uint8_t* buf = task.pool->slab_ptr(task.slab_id);
            ssize_t total = 0;
            while (total < static_cast<ssize_t>(task.aligned_bytes)) {
                ssize_t n = (task.kind == OpKind::SPILL_WRITE)
                                ? ::pwrite(fd_, buf + total, task.aligned_bytes - total, offset + total)
                                : ::pread(fd_, buf + total, task.aligned_bytes - total, offset + total);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    total = -1;
                    break;
                }
                if (n == 0) break;
                total += n;
            }
            complete_task(std::move(task), static_cast<int32_t>(total));
        }

        {
            std::lock_guard<std::mutex> lock(mu_);
            if (submit_queue_.empty() && inflight_map_.empty()) {
                cv_idle_.notify_all();
            }
        }
    }
}

NvmeStats UringNvmeTier::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    size_t used = 0;
    for (const auto& s : slots_) {
        if (s.occupied) {
            ++used;
        }
    }
    return NvmeStats{
        backend_name_,
        max_slots_,
        slot_bytes_,
        used,
        writes_completed_.load(std::memory_order_relaxed),
        reads_completed_.load(std::memory_order_relaxed),
        bytes_written_.load(std::memory_order_relaxed),
        bytes_read_.load(std::memory_order_relaxed),
        crc_errors_.load(std::memory_order_relaxed),
        evictions_.load(std::memory_order_relaxed),
        submit_queue_.size() + inflight_map_.size(),
    };
}

}  // namespace prismkv
