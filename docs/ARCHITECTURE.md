# PrismKV Architecture & Systems Design Notes

This document details the core kernel, DMA, and storage subsystem designs behind **PrismKV (`v0.4`)**, along with empirical root-cause analyses from datacenter (`NVIDIA A100-SXM4-40GB`, `Qwen2.5-Coder-14B-Instruct`) and workstation (`NVIDIA RTX 3060`, `Qwen2.5-Coder-1.5B-Instruct`) deployments.

---

## 1. Subchunk Rate-Distortion Design & BF16 Entropy Ceiling

### 1.1 Why Lossless BF16 KV Compression Caps Near `~1.52×`
Each `bfloat16` element consists of `1` sign bit, `8` exponent bits, and `7` mantissa bits:
- Post-projection Key/Value mantissas follow a near-uniform distribution (`H(mantissa) ≈ 7.0 bits`), and sign bits carry `H(sign) ≈ 1.0 bit`.
- Redundancy is concentrated almost exclusively in the **`8-bit` exponent**, whose empirical Shannon entropy on Transformer KV tensors is `H(exp) ≈ 2.54 bits/elem` (`H_total ≈ 10.54 bits/elem`), establishing a theoretical lossless Shannon limit of `16 / 10.5416 = 1.5178×`.

### 1.2 Tri-Mode Subchunk Codec (`MODE_3BIT`, `MODE_4BIT`, `MODE_RAW`)
Fixed `4-bit` exponent packing hits a hard ceiling of `16 / 12 = 1.333×`. PrismKV partitions each paged KV block into `4 KiB` subchunks (`2,048` `BF16` elements = `1,024` pairs) and evaluates three modes in registers inside a single `@triton.jit` pass:
1. **`MODE_3BIT` (`2`)**: Packs `7` contiguous finite exponent bins `[eb3, eb3 + 7)` into `3 × 256 B` byte-aligned bit-planes (`code = 7` marks out-of-window / zero elements), storing exact `8-bit` raw exponents in a compact `1 B` prefix-sum escape array.
2. **`MODE_4BIT` (`0`)**: Packs `14` finite exponent bins `[eb4, eb4 + 14)` plus a dedicated exact-zero code (`14`) and `1 B` escape code (`15`) into `1,024 B` nibbles.
3. **`MODE_RAW` (`1`)**: Automatic `4,096 B` uncompressed fallback whenever escape counts make bit-plane encoding larger than raw `BF16`, bounding worst-case expansion strictly to an `8 B` header.

### 1.3 Immunity to Attention-Sink Outliers & Barrier-Free Scatter Decode
- **Outlier Immunity**: Subchunk exponent windows (`eb3`, `eb4`) are anchored on the integer mean of non-zero finite exponents. A `120×` attention-sink outlier on token `0` shifts a `2,048`-element subchunk mean by `< 0.004` bins while recording its own `8-bit` exponent losslessly in `1 B` of the escape table.
- **Single-Pass Barrier-Free Unpack**: Rather than staging shared-memory histograms or calling `tl.debug_barrier()`, the decode kernel reconstructs escape offsets directly in registers via hardware bit-mask prefix sums, sustaining **`325.64 GB/s`** paged scatter-decode throughput on `A100` (`51.5 μs` per `16 MiB`) with `max_uint16_xor == 0` verified across all `65,536` `BF16` bit patterns.

---

## 2. Multi-Layer Contiguous `Super-Block` DMA Coalescing

In a `48`-layer `14B` model (`block_size = 16`, `64 KiB` raw KV per layer), storing and transferring each `(block, layer)` slice independently generates `48` slabs per logical block—resulting in `> 1.37M` DMA descriptors, hash lookups, and `io_uring` operations over a `48`-turn multi-session workload (`51.88 s` wall time on `A100`).

PrismKV `v0.4` coalesces all `L` (`48`) compressed layer packets of each KV block on GPU into **one contiguous `~2.25 MiB` Super-Block** (`_compute_superblock_offsets_kernel` + `_copy_superblock_subchunks_kernel`) before submitting **1 hardware scatter-gather `cuMemcpyBatchAsync`** into C++ `PinnedSlabPool` Super-Block slabs, paired with 4-thread parallel SSE4.2 `CRC-32C` checksums on `D2H` commits:
- Reduces `cuMemcpyBatchAsync` descriptors, C++ slab-table lookups, pin/unpin atomic ops, and `io_uring` NVMe IOPS by **`48×`**.
- Combined with `27.7%` lower PCIe transfer volume and `325.6 GB/s` GPU scatter-decode, `PrismKV v0.4` completes the `A100` `14B` workload in **`44.00 s` (`1,357.1 ms` Resume TTFT P50)**, outperforming `vLLM`'s uncompressed `SimpleCPUOffloadConnector` (`44.92 s`, `1,525.5 ms` Resume TTFT P50).

---

## 3. Read-Preemptive Linux `io_uring` & Writeback HoL Mitigation

When scaling slabs from `~47 KiB` per-layer slices to `~2.25 MiB` 48-layer Super-Blocks, naive FIFO `io_uring` submission exhibits classic **Read-Behind-Write Head-of-Line (HoL) Blocking**: background `SPILL_WRITE` batches saturate the submission queue and block latency-critical `PROMOTE_READ` calls behind gigabytes of pending disk writeback.

`UringNvmeTier` (`csrc/uring_nvme.cpp`) resolves this via three mechanisms:
1. **Front-of-Queue Read Preemption**: `promote_to_pool_async()` inserts `PROMOTE_READ` tasks at the head of `submit_queue_` (`push_front`) while preserving sequential block order.
2. **SQE Background-Write Throttling**: `worker_loop()` caps concurrent in-flight `SPILL_WRITE` SQEs (`max_write_inflight`), keeping the majority of `io_uring` SQEs immediately available for burst reads.
3. **Decoupled Read Barrier (`flush_reads()`)**: Active KV restoration waits strictly on `pending_reads_ == 0` (signaled only after `CRC-32C` verification and DRAM slab `READY` commit), completely decoupled from background `SPILL_WRITE` queues.

---

## 4. `FlashAttention-2` Reduction Order vs. Lossless Codec Parity

In `14B` `bfloat16` multi-turn benchmarks on `A100` (`sm_80`), **both** uncompressed `SimpleCPUOffloadConnector` and `PrismKV v0.4` observe an identical `77.08%` (`37/48`) greedy output match against uncached full-prefill recomputation (`native_recompute`). This stems from `FlashAttention-2` using different online-softmax tile reduction trees for an uncached `12K`-token varlen prefill versus a paged prefix-cached `450`-token suffix prefill.

When holding prefix-cache boundaries identical—comparing `PrismKV v0.4` (both Tier-2 DRAM and Tier-3 `io_uring` NVMe) directly against uncompressed `SimpleCPUOffloadConnector`—greedy outputs match across **`48 / 48` turns (`100.0%`)**, confirming zero numerical drift across the entire encode, DMA, NVMe, and decode pipeline.
