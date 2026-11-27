# PrismKV Real-Hardware Benchmark Report (`v0.4`)

All metrics in this report are strictly derived from 100% live wall-clock runs with zero interpolation:
- **Datacenter Tier (`NVIDIA A100-SXM4-40GB`)**:
  - Microbenchmark JSON: [`benchmarks/results/a100_qwen14b/microbench_results.json`](../benchmarks/results/a100_qwen14b/microbench_results.json)
  - 4-Arm `14B` Live `vllm serve` JSON: [`benchmarks/results/a100_qwen14b/four_arm_benchmark_results.json`](../benchmarks/results/a100_qwen14b/four_arm_benchmark_results.json)
  - Verification Terminal Screenshot: [`docs/assets/a100_14b_benchmark.png`](assets/a100_14b_benchmark.png)
- **Workstation / Edge Tier (`NVIDIA GeForce RTX 3060 12 GiB`)**:
  - Microbenchmark & 4-Arm `1.5B` Live `vllm serve` JSON: [`benchmarks/results/rtx3060_qwen1_5b/`](../benchmarks/results/rtx3060_qwen1_5b/)

---

## 1. Datacenter Tier: `NVIDIA A100-SXM4-40GB` + `Qwen2.5-Coder-14B-Instruct`

- **Hardware & Runtime**: `NVIDIA A100-SXM4-40GB` (`39.49 GiB` HBM2e, `CUDA 13.0`, Driver `580.82.07`), `vLLM 0.34.0` V1 Engine (`FULL_AND_PIECEWISE` CUDA Graphs + Prefix Caching), C++17 `PinnedSlabPool` + Read-Preemptive Linux `io_uring` + 4-thread parallel SSE4.2 `CRC-32C`.
- **Model & Memory Pressure**: `Qwen2.5-Coder-14B-Instruct` (`bfloat16`, `48` Transformer layers, `block_size=16`, `raw_block=65,536 B` per layer = `3.00 MiB` per 48-layer KV block, `max_model_len=16384`, `--num-gpu-blocks-override=1920` = `30,720` HBM tokens).
- **Workload**: `12` interleaved multi-turn Coding/SQL Agent sessions × `4` turns = `48` turns (`~1.8s` external tool-sandbox pause between turns, server `max_num_seqs=6`, client `max_inflight_llm=3`, `temperature=0.0` greedy SSE streaming, `~84.19 GiB` cumulative uncompressed KV traffic).

### 1.1 End-to-End 4-Arm `vllm serve` Results (`Qwen2.5-Coder-14B-Instruct`)

| Configuration | Resume TTFT Mean | Resume TTFT P50 | Resume TTFT P95 | Decode ITL P50 | Throughput (`turns/min`) | Total Wall Time | Offload Token Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Native `vLLM V1` (HBM Evict-Recompute)** | `3291.3 ms` | `3120.1 ms` | `5297.8 ms` | `26.78 ms` | `36.43` | `79.06 s` | Baseline |
| **2. `vLLM` Official `SimpleCPUOffload` (`34 GiB` Raw BF16)** | `1401.8 ms` (`-57.4%`) | `1525.5 ms` (`-51.1%`) | `1983.9 ms` (`-62.6%`) | `26.66 ms` | `64.12` (`+76.0%`) | `44.92 s` | `100.0%` |
| **3. `PrismKV v0.4` (48-Layer Super-Block + Tri-Mode Codec)** | **`1400.9 ms` (`-57.4%`)** | **`1357.1 ms` (`-56.5%`)** | **`1997.8 ms` (`-62.3%`)** | **`26.74 ms`** | **`65.46` (`+79.7%`)** | **`44.00 s`** | **`100.0%` (`48/48`)** |
| **4. `PrismKV v0.4` 3-Tier (`~15.9 GiB` DRAM + `io_uring` + Prewarm)** | **`1801.4 ms` (`-45.3%`)** | **`1613.8 ms` (`-48.3%`)** | **`4315.2 ms` (`-18.5%`)** | **`26.73 ms`** | **`57.38` (`+57.5%`)** | **`50.19 s`** | **`100.0%` (`48/48`)** |

**Key Observations & Numerical Exactness Verification**:
1. **Faster Than Uncompressed Raw BF16 Offload at 14B Scale**: `PrismKV v0.4` (`43.995 s` wall time, `1,357.14 ms` Resume TTFT P50) **outperforms `vLLM`'s official uncompressed `SimpleCPUOffloadConnector` (`44.915 s` wall time, `1,525.53 ms` Resume TTFT P50)** by **`11.0%` lower median resume TTFT** and **`2.05%` faster total wall time**, while cutting PCIe bus traffic by **`23,885.32 MiB` (`23.33 GiB` saved out of `84.14 GiB` raw equivalent, `1.3836×` live lossless compression across all 48 layers)**!
2. **Why `exact_match_vs_raw_offload` is `100.0%` (`48/48`) while `exact_match_rate` vs uncached `native_recompute` is `77.1%` (`37/48`) for ALL offload arms**: Both `SimpleCPUOffloadConnector` (`raw BF16`) and `PrismKV v0.4` (`compressed lossless`) exhibit the exact same `77.08%` match rate against uncached full-sequence recomputation because `FlashAttention-2` on `sm_80` (`A100`) uses different online-softmax tile reduction trees for a full `12K`-token varlen prefill vs a `450`-token paged prefix-cached suffix prefill. Comparing `PrismKV v0.4` directly against `SimpleCPUOffloadConnector` (identical prefix-cache boundaries, uncompressed `BF16`), **all `48/48` turns (`100.0%`) match token-for-token**, confirming zero codec numerical drift.
3. **3-Tier NVMe Overflow Under `< 50%` Host DRAM Budget**: Under constrained DRAM (`5,291` Super-Blocks `≈ 15.9 GiB` vs `~30 GiB` raw working set), `PrismKV v0.4` 3-Tier seamlessly spilled `7,844` Super-Blocks and promoted `15,417` Super-Blocks over Linux `io_uring` with **`0` CRC-32C errors**, restoring `100%` (`18,830 / 18,830`) of external KV blocks and boosting throughput **`+57.5%`** over Native `vLLM V1`.

### 1.2 Kernel, PCIe DMA & Linux `io_uring` Micro-Benchmarks (`NVIDIA A100-SXM4-40GB`)

| Metric | Measured Value (`NVIDIA A100-SXM4-40GB`) |
| :--- | :--- |
| **Tri-Mode Lossless Compression Ratio (`3-bit + 4-bit + Raw`)** | **`1.4161×`** (`-29.38%` PCIe & DRAM bytes; **`93.30%`** of BF16 Shannon Exponent-Entropy Limit `1.5178×`) |
| **Comparison vs CPU `zlib -6` (`16 MiB` KV Batch)** | `PrismKV`: **`1.4161×` @ `0.1261 ms`** (`133.01 GB/s`) vs `zlib-6`: `1.2652×` @ `1,749.78 ms` (**`+11.9%` higher ratio & `13,876×` faster**) |
| **Exhaustive Bitwise Error (`max_uint16_xor`)** | **`0`** (`0` bit flips across all `65,536` 16-bit BF16 patterns & live 48-layer KV) |
| **Paged Gather + Tri-Mode Encode (`@triton.jit`)** | **`133.01 GB/s`** (`0.1261 ms` / `16 MiB` paged batch) |
| **Paged Single-Pass Unpack + Scatter (`@triton.jit`)** | **`325.64 GB/s`** (`0.0515 ms` / `16 MiB` paged batch) |
| **Single-Transfer Pinned PCIe H2D (`16 MiB`)** | Raw BF16: `1.3620 ms` (`12.32 GB/s`) → **PrismKV H2D + Unpack: `1.0215 ms` (`1.3333×` faster)** |
| **C++17 Linux `io_uring` NVMe Async Spill Write** | **`1,399.59 MiB/s`** (VFS-backed NVMe; optional 4 KiB `O_DIRECT` supported) |
| **C++17 Linux `io_uring` NVMe Async Promote + SSE4.2 CRC-32C** | **`2,726.71 MiB/s`** (`0` CRC errors) |

### 1.3 Datacenter 14B Iterative Optimization Progression (`NVIDIA A100-SXM4-40GB`)

| Iteration | Bottleneck Diagnosed & Resolved | Dram-Tier Wall | Dram Resume P50 | 3-Tier Wall | 3-Tier Resume P95 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`v0.3` Per-Layer Slabs** | Tri-Mode `3-bit/4-bit/Raw` codec (`1.416×`), but `48` separate slabs per block (`1.38M` DMA descriptors & single-thread CRC) | `51.88 s` | `1651.7 ms` | — | — |
| **`v0.4` Super-Block** | **48-layer contiguous Super-Block packing (`48×` fewer DMA ops & `io_uring` IOPS) + 4-thread parallel SSE4.2 CRC-32C** | `45.94 s` | `1401.4 ms` | `64.19 s` | `20021.7 ms` |
| **`v0.4` Final** | **Read-preemptive `io_uring` (`flush_reads` + `push_front` + SQE write throttling) + multi-bucket Triton warmup** | **`44.00 s`** | **`1357.1 ms`** | **`50.19 s`** | **`4315.2 ms`** |

---

## 2. Workstation / Edge Tier: `NVIDIA GeForce RTX 3060 12 GiB` + `Qwen2.5-Coder-1.5B-Instruct`

- **Hardware & Workload**: `Linux 7.0.0-44-generic`, `NVIDIA GeForce RTX 3060` (`11.63 GiB`), `Qwen2.5-Coder-1.5B-Instruct` (`bfloat16`, `28` layers, `--num-gpu-blocks-override=480` = `30,720` HBM tokens), `8` interleaved sessions × `4` turns (`2.0s` tool pause, `max_num_seqs=4`, `max_inflight_llm=2`).

| Configuration | Resume TTFT P50 | Resume TTFT P95 | Decode ITL P50 | Throughput (`turns/min`) | Total Wall Time | Greedy Exact Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Native `vLLM V1` (HBM Evict-Recompute)** | `2165.4 ms` | `3434.2 ms` | `14.92 ms` | `41.04` | `46.78 s` | `100.0%` |
| **2. `vLLM` Official `SimpleCPUOffload` (Raw BF16)** | `599.9 ms` (`-72.3%`) | `865.1 ms` (`-74.8%`) | `14.78 ms` | `91.25` (`+122.3%`) | `21.04 s` | `100.0%` |
| **3. `PrismKV` (DRAM Tier-2)** | `786.1 ms` (`-63.7%`) | `911.1 ms` (`-73.5%`) | `14.20 ms` | `90.26` (`+119.9%`) | `21.27 s` | `100.0%` |
| **4. `PrismKV` 3-Tier (`io_uring` + Prewarm)** | `833.6 ms` (`-61.5%`) | `1122.5 ms` (`-67.3%`) | `14.34 ms` | `82.65` (`+101.4%`) | `23.23 s` | `100.0%` |
