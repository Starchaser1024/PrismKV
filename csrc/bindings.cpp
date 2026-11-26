#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "crc32c.h"
#include "slab_pool.h"
#include "uring_nvme.h"

namespace py = pybind11;

namespace prismkv {

namespace {

Key128 parse_key_pair(std::pair<uint64_t, uint64_t> p) {
    return Key128{p.first, p.second};
}

}  // namespace

PYBIND11_MODULE(_prismkv_C, m) {
    m.doc() = "PrismKV C++17 Native Pinned Slab Allocator & Linux io_uring NVMe Engine";

    m.def(
        "crc32c",
        [](py::buffer buf, uint32_t seed) {
            py::buffer_info info = buf.request();
            return compute_crc32c(
                static_cast<const uint8_t*>(info.ptr),
                static_cast<size_t>(info.size * info.itemsize),
                seed
            );
        },
        py::arg("buf"),
        py::arg("seed") = 0,
        "Compute hardware-accelerated Castagnoli CRC-32C over any buffer."
    );

    py::class_<SlabHandle>(m, "SlabHandle")
        .def_readonly("slab_id", &SlabHandle::slab_id)
        .def_readonly("offset_bytes", &SlabHandle::offset_bytes)
        .def_readonly("payload_bytes", &SlabHandle::payload_bytes)
        .def_readonly("crc32c", &SlabHandle::crc32c)
        .def_readonly("codec_mode", &SlabHandle::codec_mode);

    py::class_<SlabStats>(m, "SlabStats")
        .def_readonly("num_slabs", &SlabStats::num_slabs)
        .def_readonly("slab_bytes", &SlabStats::slab_bytes)
        .def_readonly("free_slabs", &SlabStats::free_slabs)
        .def_readonly("ready_slabs", &SlabStats::ready_slabs)
        .def_readonly("pinned_slabs", &SlabStats::pinned_slabs)
        .def_readonly("hits", &SlabStats::hits)
        .def_readonly("misses", &SlabStats::misses)
        .def_readonly("evictions", &SlabStats::evictions)
        .def_readonly("rejected_allocs", &SlabStats::rejected_allocs)
        .def_readonly("gpu_pinned", &SlabStats::gpu_pinned)
        .def_readonly("pin_backend", &SlabStats::pin_backend);

    py::class_<PinnedSlabPool>(m, "PinnedSlabPool", py::buffer_protocol())
        .def(
            py::init<size_t, size_t, bool>(),
            py::arg("num_slabs"),
            py::arg("slab_bytes"),
            py::arg("try_gpu_pin") = true
        )
        .def_buffer([](PinnedSlabPool& pool) -> py::buffer_info {
            return py::buffer_info(
                pool.base_ptr(),
                sizeof(uint8_t),
                py::format_descriptor<uint8_t>::format(),
                1,
                {pool.total_bytes()},
                {sizeof(uint8_t)}
            );
        })
        .def("register_gpu_pinned", &PinnedSlabPool::register_gpu_pinned)
        .def("base_address", [](const PinnedSlabPool& p) {
            return reinterpret_cast<uintptr_t>(p.base_ptr());
        })
        .def("slab_address", [](const PinnedSlabPool& p, int32_t slab_id) {
            if (slab_id < 0 || static_cast<size_t>(slab_id) >= p.num_slabs()) {
                throw std::out_of_range("slab_address: invalid slab_id");
            }
            return reinterpret_cast<uintptr_t>(p.slab_ptr(slab_id));
        })
        .def_property_readonly("total_bytes", &PinnedSlabPool::total_bytes)
        .def_property_readonly("num_slabs", &PinnedSlabPool::num_slabs)
        .def_property_readonly("slab_bytes", &PinnedSlabPool::slab_bytes)
        .def_property_readonly("is_gpu_pinned", &PinnedSlabPool::is_gpu_pinned)
        .def_property_readonly("pin_backend", &PinnedSlabPool::pin_backend)
        .def("contains", [](const PinnedSlabPool& p, std::pair<uint64_t, uint64_t> key) {
            return p.contains(parse_key_pair(key));
        })
        .def(
            "allocate_for_write",
            [](PinnedSlabPool& p, std::pair<uint64_t, uint64_t> key, uint64_t session_hash) {
                return p.allocate_for_write(parse_key_pair(key), session_hash);
            },
            py::arg("key"),
            py::arg("session_hash") = 0
        )
        .def(
            "commit_write",
            &PinnedSlabPool::commit_write,
            py::arg("slab_id"),
            py::arg("payload_bytes"),
            py::arg("codec_mode") = 0,
            py::arg("compute_checksum") = true,
            py::arg("precomputed_crc") = 0,
            py::arg("nvme_synced") = false,
            py::arg("keep_pinned") = false,
            py::call_guard<py::gil_scoped_release>()
        )
        .def("abort_write", &PinnedSlabPool::abort_write, py::arg("slab_id"))
        .def(
            "acquire_read",
            [](PinnedSlabPool& p, std::pair<uint64_t, uint64_t> key, bool verify_checksum) {
                py::gil_scoped_release release;
                return p.acquire_read(parse_key_pair(key), verify_checksum);
            },
            py::arg("key"),
            py::arg("verify_checksum") = false
        )
        .def("release_pin", &PinnedSlabPool::release_pin, py::arg("slab_id"))
        .def("demote_session", &PinnedSlabPool::demote_session, py::arg("session_hash"))
        .def(
            "gather_batch_contiguous",
            [](PinnedSlabPool& p,
               const std::vector<std::pair<uint64_t, uint64_t>>& keys,
               uintptr_t dst_ptr,
               size_t dst_capacity,
               uintptr_t offsets_ptr) {
                std::vector<Key128> parsed;
                parsed.reserve(keys.size());
                for (const auto& kp : keys) {
                    parsed.push_back(parse_key_pair(kp));
                }
                py::gil_scoped_release release;
                return p.gather_batch_contiguous(
                    parsed,
                    reinterpret_cast<uint8_t*>(dst_ptr),
                    dst_capacity,
                    reinterpret_cast<int32_t*>(offsets_ptr)
                );
            },
            py::arg("keys"),
            py::arg("dst_ptr"),
            py::arg("dst_capacity"),
            py::arg("offsets_ptr")
        )
        .def(
            "store_batch_flat",
            [](PinnedSlabPool& p,
               const std::vector<std::pair<uint64_t, uint64_t>>& keys,
               const std::vector<uint64_t>& session_hashes,
               uintptr_t src_ptr,
               uintptr_t offsets_ptr,
               uintptr_t sizes_ptr,
               uint8_t codec_mode) {
                std::vector<Key128> parsed;
                parsed.reserve(keys.size());
                for (const auto& kp : keys) {
                    parsed.push_back(parse_key_pair(kp));
                }
                py::gil_scoped_release release;
                return p.store_batch_flat(
                    parsed,
                    session_hashes,
                    reinterpret_cast<const uint8_t*>(src_ptr),
                    reinterpret_cast<const int32_t*>(offsets_ptr),
                    reinterpret_cast<const int32_t*>(sizes_ptr),
                    codec_mode
                );
            },
            py::arg("keys"),
            py::arg("session_hashes"),
            py::arg("src_ptr"),
            py::arg("offsets_ptr"),
            py::arg("sizes_ptr"),
            py::arg("codec_mode") = 0
        )
        .def(
            "prepare_batch_h2d",
            [](PinnedSlabPool& p,
               const std::vector<std::pair<uint64_t, uint64_t>>& keys,
               uint64_t dst_gpu_base,
               size_t max_packet_stride,
               uintptr_t out_srcs_ptr,
               uintptr_t out_dsts_ptr,
               uintptr_t out_sizes_ptr,
               uintptr_t out_slab_ids_ptr) {
                std::vector<Key128> parsed;
                parsed.reserve(keys.size());
                for (const auto& kp : keys) {
                    parsed.push_back(parse_key_pair(kp));
                }
                py::gil_scoped_release release;
                return p.prepare_batch_h2d(
                    parsed,
                    dst_gpu_base,
                    max_packet_stride,
                    reinterpret_cast<uint64_t*>(out_srcs_ptr),
                    reinterpret_cast<uint64_t*>(out_dsts_ptr),
                    reinterpret_cast<uint64_t*>(out_sizes_ptr),
                    reinterpret_cast<int32_t*>(out_slab_ids_ptr)
                );
            },
            py::arg("keys"),
            py::arg("dst_gpu_base"),
            py::arg("max_packet_stride"),
            py::arg("out_srcs_ptr"),
            py::arg("out_dsts_ptr"),
            py::arg("out_sizes_ptr"),
            py::arg("out_slab_ids_ptr")
        )
        .def(
            "release_pins_batch",
            [](PinnedSlabPool& p, uintptr_t slab_ids_ptr, size_t count) {
                py::gil_scoped_release release;
                p.release_pins_batch(reinterpret_cast<const int32_t*>(slab_ids_ptr), count);
            },
            py::arg("slab_ids_ptr"),
            py::arg("count")
        )
        .def(
            "prepare_batch_d2h",
            [](PinnedSlabPool& p,
               const std::vector<std::pair<uint64_t, uint64_t>>& keys,
               const std::vector<uint64_t>& session_hashes,
               uintptr_t sizes_ptr,
               uint64_t src_gpu_base,
               size_t max_packet_stride,
               uint8_t codec_mode,
               uintptr_t out_dsts_ptr,
               uintptr_t out_srcs_ptr,
               uintptr_t out_sizes_ptr,
               uintptr_t out_slab_ids_ptr) {
                std::vector<Key128> parsed;
                parsed.reserve(keys.size());
                for (const auto& kp : keys) {
                    parsed.push_back(parse_key_pair(kp));
                }
                py::gil_scoped_release release;
                return p.prepare_batch_d2h(
                    parsed,
                    session_hashes,
                    reinterpret_cast<const int32_t*>(sizes_ptr),
                    src_gpu_base,
                    max_packet_stride,
                    codec_mode,
                    reinterpret_cast<uint64_t*>(out_dsts_ptr),
                    reinterpret_cast<uint64_t*>(out_srcs_ptr),
                    reinterpret_cast<uint64_t*>(out_sizes_ptr),
                    reinterpret_cast<int32_t*>(out_slab_ids_ptr)
                );
            },
            py::arg("keys"),
            py::arg("session_hashes"),
            py::arg("sizes_ptr"),
            py::arg("src_gpu_base"),
            py::arg("max_packet_stride"),
            py::arg("codec_mode"),
            py::arg("out_dsts_ptr"),
            py::arg("out_srcs_ptr"),
            py::arg("out_sizes_ptr"),
            py::arg("out_slab_ids_ptr")
        )
        .def(
            "commit_batch_d2h",
            [](PinnedSlabPool& p,
               uintptr_t slab_ids_ptr,
               uintptr_t sizes_ptr,
               size_t count,
               uint8_t codec_mode,
               bool compute_checksum) {
                py::gil_scoped_release release;
                p.commit_batch_d2h(
                    reinterpret_cast<const int32_t*>(slab_ids_ptr),
                    reinterpret_cast<const uint64_t*>(sizes_ptr),
                    count,
                    codec_mode,
                    compute_checksum
                );
            },
            py::arg("slab_ids_ptr"),
            py::arg("sizes_ptr"),
            py::arg("count"),
            py::arg("codec_mode") = 0,
            py::arg("compute_checksum") = true
        )
        .def(
            "has_all_layers",
            [](const PinnedSlabPool& p, std::pair<uint64_t, uint64_t> base_key, uint32_t num_layers) {
                Key128 bk = parse_key_pair(base_key);
                py::gil_scoped_release release;
                return p.has_all_layers(bk, num_layers);
            },
            py::arg("base_key"),
            py::arg("num_layers")
        )
        .def(
            "count_contiguous_multilayer_hits",
            [](const PinnedSlabPool& p,
               const std::vector<std::pair<uint64_t, uint64_t>>& base_keys,
               uint32_t num_layers) {
                std::vector<Key128> parsed;
                parsed.reserve(base_keys.size());
                for (const auto& kp : base_keys) {
                    parsed.push_back(parse_key_pair(kp));
                }
                py::gil_scoped_release release;
                return p.count_contiguous_multilayer_hits(parsed, num_layers);
            },
            py::arg("base_keys"),
            py::arg("num_layers")
        )
        .def(
            "prepare_multilayer_h2d",
            [](PinnedSlabPool& p,
               const std::vector<std::pair<uint64_t, uint64_t>>& base_keys,
               uint32_t num_layers,
               uint64_t dst_gpu_base,
               size_t max_packet_stride,
               uintptr_t out_srcs_ptr,
               uintptr_t out_dsts_ptr,
               uintptr_t out_sizes_ptr,
               uintptr_t out_slab_ids_ptr) {
                std::vector<Key128> parsed;
                parsed.reserve(base_keys.size());
                for (const auto& kp : base_keys) {
                    parsed.push_back(parse_key_pair(kp));
                }
                py::gil_scoped_release release;
                return p.prepare_multilayer_h2d(
                    parsed,
                    num_layers,
                    dst_gpu_base,
                    max_packet_stride,
                    reinterpret_cast<uint64_t*>(out_srcs_ptr),
                    reinterpret_cast<uint64_t*>(out_dsts_ptr),
                    reinterpret_cast<uint64_t*>(out_sizes_ptr),
                    reinterpret_cast<int32_t*>(out_slab_ids_ptr)
                );
            },
            py::arg("base_keys"),
            py::arg("num_layers"),
            py::arg("dst_gpu_base"),
            py::arg("max_packet_stride"),
            py::arg("out_srcs_ptr"),
            py::arg("out_dsts_ptr"),
            py::arg("out_sizes_ptr"),
            py::arg("out_slab_ids_ptr")
        )
        .def(
            "prepare_multilayer_d2h",
            [](PinnedSlabPool& p,
               const std::vector<std::pair<uint64_t, uint64_t>>& base_keys,
               uint32_t num_layers,
               const std::vector<uint64_t>& session_hashes,
               uintptr_t sizes_ptr,
               uint64_t src_gpu_base,
               size_t max_packet_stride,
               uint8_t codec_mode,
               uintptr_t out_dsts_ptr,
               uintptr_t out_srcs_ptr,
               uintptr_t out_sizes_ptr,
               uintptr_t out_slab_ids_ptr) {
                std::vector<Key128> parsed;
                parsed.reserve(base_keys.size());
                for (const auto& kp : base_keys) {
                    parsed.push_back(parse_key_pair(kp));
                }
                py::gil_scoped_release release;
                return p.prepare_multilayer_d2h(
                    parsed,
                    num_layers,
                    session_hashes,
                    reinterpret_cast<const int32_t*>(sizes_ptr),
                    src_gpu_base,
                    max_packet_stride,
                    codec_mode,
                    reinterpret_cast<uint64_t*>(out_dsts_ptr),
                    reinterpret_cast<uint64_t*>(out_srcs_ptr),
                    reinterpret_cast<uint64_t*>(out_sizes_ptr),
                    reinterpret_cast<int32_t*>(out_slab_ids_ptr)
                );
            },
            py::arg("base_keys"),
            py::arg("num_layers"),
            py::arg("session_hashes"),
            py::arg("sizes_ptr"),
            py::arg("src_gpu_base"),
            py::arg("max_packet_stride"),
            py::arg("codec_mode"),
            py::arg("out_dsts_ptr"),
            py::arg("out_srcs_ptr"),
            py::arg("out_sizes_ptr"),
            py::arg("out_slab_ids_ptr")
        )
        .def("stats", &PinnedSlabPool::stats);

    py::class_<NvmeStats>(m, "NvmeStats")
        .def_readonly("backend", &NvmeStats::backend)
        .def_readonly("max_slots", &NvmeStats::max_slots)
        .def_readonly("slot_bytes", &NvmeStats::slot_bytes)
        .def_readonly("used_slots", &NvmeStats::used_slots)
        .def_readonly("writes_completed", &NvmeStats::writes_completed)
        .def_readonly("reads_completed", &NvmeStats::reads_completed)
        .def_readonly("bytes_written", &NvmeStats::bytes_written)
        .def_readonly("bytes_read", &NvmeStats::bytes_read)
        .def_readonly("crc_errors", &NvmeStats::crc_errors)
        .def_readonly("evictions", &NvmeStats::evictions)
        .def_readonly("inflight_ops", &NvmeStats::inflight_ops);

    py::class_<UringNvmeTier>(m, "UringNvmeTier")
        .def(
            py::init<const std::string&, size_t, size_t, uint32_t, bool>(),
            py::arg("file_path"),
            py::arg("max_slots"),
            py::arg("slot_bytes"),
            py::arg("queue_depth") = 128,
            py::arg("direct_io") = false
        )
        .def_property_readonly("backend_name", &UringNvmeTier::backend_name)
        .def_property_readonly("direct_io", &UringNvmeTier::direct_io)
        .def("contains", [](const UringNvmeTier& t, std::pair<uint64_t, uint64_t> key) {
            return t.contains(parse_key_pair(key));
        })
        .def(
            "spill_from_pool_async",
            &UringNvmeTier::spill_from_pool_async,
            py::arg("pool"),
            py::arg("max_batch") = 32,
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "promote_to_pool_async",
            [](UringNvmeTier& t,
               PinnedSlabPool& pool,
               const std::vector<std::pair<uint64_t, uint64_t>>& keys,
               uint64_t session_hash) {
                std::vector<Key128> parsed;
                parsed.reserve(keys.size());
                for (const auto& kp : keys) {
                    parsed.push_back(parse_key_pair(kp));
                }
                py::gil_scoped_release release;
                return t.promote_to_pool_async(pool, parsed, session_hash);
            },
            py::arg("pool"),
            py::arg("keys"),
            py::arg("session_hash") = 0
        )
        .def("flush", &UringNvmeTier::flush, py::call_guard<py::gil_scoped_release>())
        .def("flush_reads", &UringNvmeTier::flush_reads, py::call_guard<py::gil_scoped_release>())
        .def("stats", &UringNvmeTier::stats);
}

}  // namespace prismkv
