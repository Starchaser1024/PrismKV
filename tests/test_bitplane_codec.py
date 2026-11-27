"""GPU tests for Sync-Free Paged BF16 Bit-Plane Codec (bijection, compression, CUDA Graph)."""

from __future__ import annotations

import pytest
import torch

from prismkv.kernels import (
    MultiLayerBitPlaneWorkspace,
    PagedBitPlaneWorkspace,
    compute_max_superblock_stride,
    decode_flat_packets_async,
    decode_multilayer_paged_async,
    decode_multilayer_superblocks_async,
    decode_paged_blocks_async,
    encode_multilayer_paged_async,
    encode_multilayer_superblocks_async,
    encode_paged_blocks_async,
    encode_paged_blocks_flat_async,
    inspect_paged_kv_layout,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def test_exhaustive_65536_bf16_bit_patterns_zero_xor() -> None:
    """Prove 100% lossless bijection (`max_uint16_xor == 0`) across ALL 65,536 16-bit values,
    including +/-0, subnormals, NaNs with arbitrary payloads, +/-Inf, and raw-fallback blocks."""
    device = torch.device("cuda:0")
    # Shape: [2, num_blocks=8, block_size=16, num_kv_heads=4, head_size=64]
    # Elements per block = 2 * 16 * 4 * 64 = 8,192 uint16 elements.
    # 8 blocks * 8,192 = 65,536 elements -> covers EVERY 16-bit pattern 0x0000..0xFFFF!
    src_kv = torch.zeros((2, 12, 16, 4, 64), dtype=torch.uint16, device=device)
    all_bits = torch.arange(0, 65536, dtype=torch.int32, device=device).to(torch.uint16)

    # Permute across non-contiguous physical blocks [11, 2, 9, 0, 7, 4, 5, 1]
    phys_blocks = torch.tensor([11, 2, 9, 0, 7, 4, 5, 1], dtype=torch.int32, device=device)
    reshaped = all_bits.view(8, 2, 16, 4, 64)
    for idx, b_id in enumerate(phys_blocks.tolist()):
        src_kv[0, b_id] = reshaped[idx, 0]
        src_kv[1, b_id] = reshaped[idx, 1]

    src_bf16 = src_kv.view(torch.bfloat16)
    layout = inspect_paged_kv_layout(src_bf16)
    ws = PagedBitPlaneWorkspace(layout, max_batch_blocks=8, device=device)

    packets, _sizes = encode_paged_blocks_async(src_bf16, phys_blocks, ws)

    # Sentinel-fill destination tensor to ensure non-target blocks are untouched
    dst_u16 = torch.full_like(src_kv, fill_value=0xDEAD)
    dst_bf16 = dst_u16.view(torch.bfloat16)

    ws.decode_packets[:8].copy_(packets)
    decode_paged_blocks_async(
        ws.decode_packets[:8],
        phys_blocks,
        dst_bf16,
        layout,
        ws.max_packet_stride,
    )
    torch.cuda.synchronize()

    for idx, b_id in enumerate(phys_blocks.tolist()):
        xor_k = (dst_u16[0, b_id].to(torch.int32) ^ src_kv[0, b_id].to(torch.int32)).max().item()
        xor_v = (dst_u16[1, b_id].to(torch.int32) ^ src_kv[1, b_id].to(torch.int32)).max().item()
        assert xor_k == 0 and xor_v == 0, f"Bit mismatch on block {b_id}: xor_k={xor_k}, xor_v={xor_v}"

    # Verify untouched sentinel block (e.g. block 3) was never clobbered
    assert (dst_u16[:, 3] == 0xDEAD).all().item()


@pytest.mark.parametrize(
    "kv_shape",
    [
        (2, 64, 16, 8, 128),  # FlashAttention / FlashInfer V1 layout (64 KiB/block)
        (64, 2, 16, 8, 128),  # Block-first interleaved layout
    ],
)
def test_realistic_kv_compression_ratio_and_cudagraph_safety(kv_shape: tuple[int, ...]) -> None:
    """Verify realistic KV compression ratio (~1.30x) AND 100% CUDA Graph capture safety
    (proving zero host-device sync and zero dynamic allocation inside encode/decode)."""
    device = torch.device("cuda:0")
    torch.manual_seed(2026)

    # Realistic post-RoPE / RMSNorm KV distribution: N(0, 0.85^2) in BF16
    src_kv = (torch.randn(kv_shape, device=device, dtype=torch.float32) * 0.85).to(torch.bfloat16)
    dst_kv = torch.zeros_like(src_kv)

    layout = inspect_paged_kv_layout(src_kv)
    batch_blocks = 16
    block_ids = torch.tensor(
        [3, 19, 7, 42, 0, 61, 12, 28, 33, 5, 50, 14, 22, 8, 47, 30],
        dtype=torch.int32,
        device=device,
    )
    ws = PagedBitPlaneWorkspace(layout, max_batch_blocks=batch_blocks, device=device)

    # Warmup before CUDA Graph capture (compiles Triton kernels)
    pkts, sz_gpu = encode_paged_blocks_async(src_kv, block_ids, ws)
    ws.decode_packets[:batch_blocks].copy_(pkts)
    decode_paged_blocks_async(
        ws.decode_packets[:batch_blocks],
        block_ids,
        dst_kv,
        layout,
        ws.max_packet_stride,
    )
    torch.cuda.synchronize()

    # Check compression ratio on realistic KV distribution
    sizes_cpu = sz_gpu.cpu().tolist()
    avg_compressed = sum(sizes_cpu) / len(sizes_cpu)
    ratio = layout.raw_block_bytes / avg_compressed
    assert ratio >= 1.28, f"Expected >= 1.28x lossless ratio on KV Gaussian, got {ratio:.4f}x"

    # Capture BOTH encode and decode inside a CUDA Graph — any hidden CPU sync raises immediately!
    dst_kv.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        pkts_g, _ = encode_paged_blocks_async(src_kv, block_ids, ws)
        ws.decode_packets[:batch_blocks].copy_(pkts_g)
        decode_paged_blocks_async(
            ws.decode_packets[:batch_blocks],
            block_ids,
            dst_kv,
            layout,
            ws.max_packet_stride,
        )

    g.replay()
    torch.cuda.synchronize()

    # Verify bit-for-bit equality via uint16 view across all gathered/scattered blocks
    src_u16 = src_kv.view(torch.uint16)
    dst_u16 = dst_kv.view(torch.uint16)
    for b_id in block_ids.tolist():
        if kv_shape[0] == 2:
            max_xor = (src_u16[:, b_id].to(torch.int32) ^ dst_u16[:, b_id].to(torch.int32)).max().item()
        else:
            max_xor = (src_u16[b_id].to(torch.int32) ^ dst_u16[b_id].to(torch.int32)).max().item()
        assert max_xor == 0


def test_flat_pack_and_decode_zero_xor() -> None:
    """Verify single-DMA end-to-end flat batch encode + offset-indexed decode (`max_xor == 0`)."""
    device = torch.device("cuda:0")
    torch.manual_seed(99)
    src_kv = (torch.randn((2, 32, 64, 2, 128), device=device, dtype=torch.float32) * 0.9).to(
        torch.bfloat16
    )
    dst_kv = torch.zeros_like(src_kv)
    layout = inspect_paged_kv_layout(src_kv)
    block_ids = torch.tensor([31, 4, 17, 0, 22, 9, 13, 27, 2, 19], dtype=torch.int32, device=device)
    ws = PagedBitPlaneWorkspace(layout, max_batch_blocks=16, device=device)

    flat_enc, off_gpu, sz_gpu, tot_gpu = encode_paged_blocks_flat_async(src_kv, block_ids, ws)
    torch.cuda.synchronize()
    tot_bytes = int(tot_gpu[0].item())
    assert tot_bytes > 0
    assert tot_bytes < int(block_ids.numel()) * layout.raw_block_bytes

    ws.flat_decode_buf[:tot_bytes].copy_(flat_enc[:tot_bytes])
    ws.decode_offsets_gpu[: block_ids.numel()].copy_(off_gpu)
    decode_flat_packets_async(
        ws.flat_decode_buf,
        ws.decode_offsets_gpu[: block_ids.numel()],
        block_ids,
        dst_kv,
        layout,
    )
    torch.cuda.synchronize()

    src_u16 = src_kv.view(torch.uint16)
    dst_u16 = dst_kv.view(torch.uint16)
    for b_id in block_ids.tolist():
        max_xor = (src_u16[:, b_id].to(torch.int32) ^ dst_u16[:, b_id].to(torch.int32)).max().item()
        assert max_xor == 0
    assert sum(sz_gpu.cpu().tolist()) <= tot_bytes


def test_multilayer_3d_adaptive_ebase_and_massive_activations() -> None:
    """Verify 3D multi-layer single-launch codec + adaptive `e_base=0` across 4 orders
    of magnitude scale shifts (`0.005 .. 85.0`) + attention-sink massive activations."""
    device = torch.device("cuda:0")
    torch.manual_seed(2027)
    scales = [0.005, 0.02, 0.12, 0.5, 0.85, 1.4, 3.2, 8.0, 19.0, 42.0, 65.0, 85.0]
    num_layers = len(scales)
    src_layers = []
    dst_layers = []
    for sc in scales:
        kv = (torch.randn((2, 24, 64, 2, 128), device=device, dtype=torch.float32) * sc).to(
            torch.bfloat16
        )
        # Inject realistic attention-sink massive activation at token 0!
        kv[:, :, 0, :, :] = (kv[:, :, 0, :, :].float() * 120.0).to(torch.bfloat16)
        src_layers.append(kv)
        dst_layers.append(torch.zeros_like(kv))

    layout = inspect_paged_kv_layout(src_layers[0])
    block_ids = torch.tensor([21, 0, 14, 7, 19, 3, 11, 23], dtype=torch.int32, device=device)
    ws = MultiLayerBitPlaneWorkspace(layout, num_layers=num_layers, max_batch_blocks=8, device=device)

    src_ptrs = torch.tensor(
        [int(t.untyped_storage().data_ptr()) for t in src_layers],
        dtype=torch.uint64,
        device=device,
    )
    dst_ptrs = torch.tensor(
        [int(t.untyped_storage().data_ptr()) for t in dst_layers],
        dtype=torch.uint64,
        device=device,
    )

    pkts, sizes_gpu = encode_multilayer_paged_async(src_ptrs, block_ids, ws, e_base=0)
    decode_multilayer_paged_async(pkts, block_ids, dst_ptrs, layout, ws.max_packet_stride)
    torch.cuda.synchronize()

    avg_bytes = float(sizes_gpu.float().mean().item())
    ratio = layout.raw_block_bytes / avg_bytes
    assert ratio >= 1.29, f"Expected >= 1.29x adaptive compression across 4-decade scales, got {ratio:.4f}x"

    for s_kv, d_kv in zip(src_layers, dst_layers):
        s_u16 = s_kv.view(torch.uint16)
        d_u16 = d_kv.view(torch.uint16)
        for b_id in block_ids.tolist():
            max_xor = (s_u16[:, b_id].to(torch.int32) ^ d_u16[:, b_id].to(torch.int32)).max().item()
            assert max_xor == 0

    # Also verify contiguous Multi-Layer Super-Block packing & single-launch 3D scatter-decode!
    for d_kv in dst_layers:
        d_kv.zero_()
    max_super = compute_max_superblock_stride(layout, num_layers)
    super_buf = torch.empty((8, max_super), dtype=torch.uint8, device=device)
    super_sz = torch.empty((8,), dtype=torch.int32, device=device)
    encode_multilayer_superblocks_async(
        src_ptrs, block_ids, ws, super_buf, super_sz, max_super, e_base=0
    )
    decode_multilayer_superblocks_async(super_buf, block_ids, dst_ptrs, layout, max_super)
    torch.cuda.synchronize()
    super_ratio = (num_layers * layout.raw_block_bytes) / float(super_sz.float().mean().item())
    assert super_ratio >= 1.35, f"Expected >= 1.35x superblock compression, got {super_ratio:.4f}x"
    for s_kv, d_kv in zip(src_layers, dst_layers):
        s_u16 = s_kv.view(torch.uint16)
        d_u16 = d_kv.view(torch.uint16)
        for b_id in block_ids.tolist():
            max_xor = (s_u16[:, b_id].to(torch.int32) ^ d_u16[:, b_id].to(torch.int32)).max().item()
            assert max_xor == 0
