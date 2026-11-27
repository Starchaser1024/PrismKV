"""Sync-free Paged BF16 Bit-Plane Lossless Codec (@triton.jit).

Splits BF16 KV cache blocks into:
  1. Sign(1) + Mantissa(7) dense byte-pairs (`sm16`, 2 bytes per 2 BF16 elements)
  2. Relative 4-bit Exponent nibble-pairs (`code8`, 1 byte per 2 BF16 elements)
     - 0..13 : exponent in [E_BASE, E_BASE + 14)  (default E_BASE=118 covers [2^-9, 2^+5))
     - 14    : exponent == 0 (exact +/-0.0 and subnormals)
     - 15    : outlier exponent stored in the inline escape stream
  3. Deterministic inline escape records (`uint32`: rel_pair_idx16 | (e0 << 16) | (e1 << 24))
     computed via intra-CTA `tl.cumsum` with ZERO global atomics and ZERO host-device sync.
  4. Automatic per-subchunk `RAW_BF16` fallback if outlier count exceeds inline capacity,
     mathematically guaranteeing 100% lossless reconstruction (`max_uint16_xor == 0`) across
     all 65,536 IEEE/Brain-Float16 bit patterns and never exceeding bounded buffer size.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

# Subchunk geometry: 1024 pairs = 2048 BF16 elements = 4096 raw bytes (1 page)
SUBCHUNK_PAIRS = 1024
QUAD_GROUPS = SUBCHUNK_PAIRS // 4  # 256 groups of 4 pairs (8 BF16 elements -> 3 bytes in 3-bit mode)
SUBCHUNK_ELEMS = SUBCHUNK_PAIRS * 2
SUBCHUNK_RAW_BYTES = SUBCHUNK_PAIRS * 4  # 4096 B

# Rate-optimal tri-mode subchunk coding:
#   MODE_3BIT (2): 8 (hdr) + 2048 (sm16) + 768 (3-bit exp planes) + 1B * n_esc3
#   MODE_4BIT (0): 8 (hdr) + 2048 (sm16) + 1024 (4-bit exp nibbles) + 1B * n_esc4
#   MODE_RAW  (1): 8 (hdr) + 4096 (raw BF16) = 4104 B strict upper bound!
MAX_SUBCHUNK_ESCAPES = 1016
SUBCHUNK_SLOT_BYTES = 8 + SUBCHUNK_RAW_BYTES  # 4104 B worst-case bounded slot
BLOCK_HEADER_BYTES = 16

MODE_COMPRESSED = 0
MODE_RAW_FALLBACK = 1
MODE_COMPRESSED_3BIT = 2
PACKET_MAGIC = 0x504B  # 'PK' (PrismKV)
DEFAULT_E_BASE = 118


@dataclass(frozen=True)
class PagedKVLayout:
    """Describes the memory strides (in uint32 pairs) of a vLLM Paged KV tensor."""

    num_blocks_capacity: int
    elems_per_block: int
    pairs_per_block: int
    subchunks_per_block: int
    pairs_per_half: int
    stride_half_u32: int
    stride_block_u32: int

    @property
    def raw_block_bytes(self) -> int:
        return self.elems_per_block * 2

    @property
    def max_staged_block_bytes(self) -> int:
        # Block header (16B) + subchunk offset directory (4B * S) + S * SUBCHUNK_SLOT_BYTES
        s = self.subchunks_per_block
        dir_aligned = ((s * 4 + 15) // 16) * 16
        return BLOCK_HEADER_BYTES + dir_aligned + s * SUBCHUNK_SLOT_BYTES


def inspect_paged_kv_layout(kv_layer: torch.Tensor) -> PagedKVLayout:
    """Inspect a vLLM attention layer KV cache tensor and extract zero-copy pair strides.

    Supports:
      - Standard FlashAttention / FlashInfer V1: `[2, num_blocks, block_size, num_kv_heads, head_size]`
      - Interleaved Block-first: `[num_blocks, 2, block_size, num_kv_heads, head_size]`
      - Contiguous / MLA: `[num_blocks, block_size, hidden_dim]`
    """
    if kv_layer.dtype not in (torch.bfloat16, torch.uint16, torch.int16):
        raise ValueError(f"PrismKV bit-plane codec expects 16-bit KV tensor, got {kv_layer.dtype}")

    shape = tuple(kv_layer.shape)
    strides = tuple(kv_layer.stride())

    if len(shape) >= 3 and shape[0] == 2:
        # [2, num_blocks, ...]
        num_blocks = shape[1]
        half_elems = 1
        for d in shape[2:]:
            half_elems *= d
        # Verify inner dimensions within each (kv_half, block) are contiguous
        if strides[-1] != 1:
            raise ValueError(f"Innermost KV stride must be 1, got shape={shape}, strides={strides}")
        expected_block_stride = half_elems
        if strides[1] < expected_block_stride:
            raise ValueError(f"Non-contiguous within block: shape={shape}, strides={strides}")
        if half_elems % 2 != 0 or strides[0] % 2 != 0 or strides[1] % 2 != 0:
            raise ValueError(f"KV block elements/strides must be even for pair load: {shape}, {strides}")

        elems_per_block = 2 * half_elems
        pairs_per_block = elems_per_block // 2
        pairs_per_half = half_elems // 2
        stride_half_u32 = strides[0] // 2
        stride_block_u32 = strides[1] // 2
    else:
        # [num_blocks, ...] — supports both fully contiguous blocks and [num_blocks, 2, ...] strided K/V
        num_blocks = shape[0]
        if len(shape) >= 3 and shape[1] == 2 and strides[1] > (elems_half := int(torch.tensor(shape[2:]).prod().item())):
            if strides[-1] != 1 or elems_half % 2 != 0 or strides[0] % 2 != 0 or strides[1] % 2 != 0:
                raise ValueError(f"Unsupported strided block-first KV layout: {shape}, {strides}")
            elems_per_block = 2 * elems_half
            pairs_per_block = elems_per_block // 2
            pairs_per_half = elems_half // 2
            stride_half_u32 = strides[1] // 2
            stride_block_u32 = strides[0] // 2
        else:
            elems_per_block = 1
            for d in shape[1:]:
                elems_per_block *= d
            if strides[-1] != 1 or elems_per_block % 2 != 0 or strides[0] % 2 != 0:
                raise ValueError(f"Unsupported block-first KV layout: shape={shape}, strides={strides}")
            pairs_per_block = elems_per_block // 2
            pairs_per_half = pairs_per_block
            stride_half_u32 = 0
            stride_block_u32 = strides[0] // 2

    subchunks_per_block = (pairs_per_block + SUBCHUNK_PAIRS - 1) // SUBCHUNK_PAIRS
    return PagedKVLayout(
        num_blocks_capacity=num_blocks,
        elems_per_block=elems_per_block,
        pairs_per_block=pairs_per_block,
        subchunks_per_block=subchunks_per_block,
        pairs_per_half=pairs_per_half,
        stride_half_u32=stride_half_u32,
        stride_block_u32=stride_block_u32,
    )


@triton.jit
def _encode_subchunk_tri_mode(
    pair32,
    valid,
    active_pairs,
    lane,
    slot_base,
    subchunk_sizes_ptr,
    slot_idx,
    E_BASE: tl.constexpr,
    CHUNK_PAIRS: tl.constexpr,
):
    """Rate-optimal tri-mode (3-bit / 4-bit / Raw) subchunk encoder with 1-byte prefix-sum escape."""
    QUAD_CNT: tl.constexpr = CHUNK_PAIRS // 4

    u0 = pair32 & 0xFFFF
    u1 = (pair32 >> 16) & 0xFFFF

    sm0 = ((u0 >> 8) & 0x80) | (u0 & 0x7F)
    sm1 = ((u1 >> 8) & 0x80) | (u1 & 0x7F)
    sm16 = (sm0 | (sm1 << 8)).to(tl.uint16)

    e0 = ((u0 >> 7) & 0xFF).to(tl.int32)
    e1 = ((u1 >> 7) & 0xFF).to(tl.int32)

    if E_BASE == 0:
        nz0 = valid & (e0 > 0) & (e0 < 255)
        nz1 = valid & (e1 > 0) & (e1 < 255)
        sum_e = tl.sum(tl.where(nz0, e0, 0) + tl.where(nz1, e1, 0), axis=0)
        cnt_e = tl.sum(nz0.to(tl.int32) + nz1.to(tl.int32), axis=0)
        mean_e = tl.where(cnt_e > 0, sum_e // tl.maximum(1, cnt_e), 126)
        eb4 = tl.minimum(241, tl.maximum(1, mean_e - 8))
        eb3 = tl.minimum(248, tl.maximum(1, mean_e - 3))
    else:
        eb4 = E_BASE
        eb3 = tl.minimum(248, E_BASE + 5)

    # Candidate A: 4-bit exponent nibbles (14 finite bins + dedicated zero=14 + 1B escape=15)
    in4_0 = (e0 >= eb4) & (e0 < eb4 + 14)
    c4_0 = tl.where(in4_0, e0 - eb4, tl.where(e0 == 0, 14, 15))
    in4_1 = (e1 >= eb4) & (e1 < eb4 + 14)
    c4_1 = tl.where(in4_1, e1 - eb4, tl.where(e1 == 0, 14, 15))
    esc4_0 = ((c4_0 == 15) & valid).to(tl.int32)
    esc4_1 = ((c4_1 == 15) & valid).to(tl.int32)
    cnt4 = esc4_0 + esc4_1
    tot_esc4 = tl.sum(cnt4, axis=0)
    sz4 = 8 + active_pairs * 3 + tot_esc4

    # Candidate B: 3-bit exponent bit-planes (7 full finite bins [eb3, eb3+7) + 1B escape=7;
    # zero-heavy blocks automatically route to Candidate A's dedicated zero=14 via sz3 < sz4!)
    in3_0 = (e0 >= eb3) & (e0 < eb3 + 7)
    c3_0 = tl.where(in3_0, e0 - eb3, 7)
    in3_1 = (e1 >= eb3) & (e1 < eb3 + 7)
    c3_1 = tl.where(in3_1, e1 - eb3, 7)
    esc3_0 = ((c3_0 == 7) & valid).to(tl.int32)
    esc3_1 = ((c3_1 == 7) & valid).to(tl.int32)
    cnt3 = esc3_0 + esc3_1
    tot_esc3 = tl.sum(cnt3, axis=0)
    sz3 = 8 + CHUNK_PAIRS * 2 + QUAD_CNT * 3 + tot_esc3

    # Candidate C: Raw BF16 fallback
    sz_raw = 8 + active_pairs * 4

    use_3bit = (active_pairs == CHUNK_PAIRS) & (sz3 < sz4) & (sz3 < sz_raw)
    use_4bit = (~use_3bit) & (sz4 < sz_raw)

    if use_3bit:
        tl.store(slot_base + 0, tl.full((), 2, dtype=tl.uint8))
        tl.store(slot_base + 1, eb3.to(tl.uint8))
        tl.store((slot_base + 2).to(tl.pointer_type(tl.uint16)), active_pairs.to(tl.uint16))
        tl.store((slot_base + 4).to(tl.pointer_type(tl.uint16)), tot_esc3.to(tl.uint16))
        tl.store((slot_base + 6).to(tl.pointer_type(tl.uint16)), tl.full((), 0x504B, dtype=tl.uint16))

        sm_dst = (slot_base + 8).to(tl.pointer_type(tl.uint16))
        tl.store(sm_dst + lane, sm16)

        pair6 = (c3_0 | (c3_1 << 3)).to(tl.uint32)
        pair6_2d = tl.reshape(pair6, (QUAD_CNT, 4))
        q_shift = (tl.arange(0, 4)[None, :] * 6).to(tl.uint32)
        pack24 = tl.sum(pair6_2d << q_shift, axis=1)

        code_dst = slot_base + 8 + CHUNK_PAIRS * 2
        q_lane = tl.arange(0, QUAD_CNT)
        tl.store(code_dst + q_lane, (pack24 & 0xFF).to(tl.uint8))
        tl.store(code_dst + QUAD_CNT + q_lane, ((pack24 >> 8) & 0xFF).to(tl.uint8))
        tl.store(code_dst + 2 * QUAD_CNT + q_lane, ((pack24 >> 16) & 0xFF).to(tl.uint8))

        if tot_esc3 > 0:
            esc_dst = code_dst + QUAD_CNT * 3
            rank3 = tl.cumsum(cnt3, axis=0) - cnt3
            tl.store(esc_dst + rank3, e0.to(tl.uint8), mask=(esc3_0 == 1))
            tl.store(esc_dst + rank3 + esc3_0, e1.to(tl.uint8), mask=(esc3_1 == 1))

        tl.store(subchunk_sizes_ptr + slot_idx, sz3.to(tl.int32))
    elif use_4bit:
        tl.store(slot_base + 0, tl.full((), 0, dtype=tl.uint8))
        tl.store(slot_base + 1, eb4.to(tl.uint8))
        tl.store((slot_base + 2).to(tl.pointer_type(tl.uint16)), active_pairs.to(tl.uint16))
        tl.store((slot_base + 4).to(tl.pointer_type(tl.uint16)), tot_esc4.to(tl.uint16))
        tl.store((slot_base + 6).to(tl.pointer_type(tl.uint16)), tl.full((), 0x504B, dtype=tl.uint16))

        sm_dst = (slot_base + 8).to(tl.pointer_type(tl.uint16))
        tl.store(sm_dst + lane, sm16, mask=valid)

        code8 = (c4_0 | (c4_1 << 4)).to(tl.uint8)
        code_dst = slot_base + 8 + active_pairs * 2
        tl.store(code_dst + lane, code8, mask=valid)

        if tot_esc4 > 0:
            esc_dst = slot_base + 8 + active_pairs * 3
            rank4 = tl.cumsum(cnt4, axis=0) - cnt4
            tl.store(esc_dst + rank4, e0.to(tl.uint8), mask=(esc4_0 == 1))
            tl.store(esc_dst + rank4 + esc4_0, e1.to(tl.uint8), mask=(esc4_1 == 1))

        tl.store(subchunk_sizes_ptr + slot_idx, sz4.to(tl.int32))
    else:
        tl.store(slot_base + 0, tl.full((), 1, dtype=tl.uint8))
        tl.store(slot_base + 1, eb4.to(tl.uint8))
        tl.store((slot_base + 2).to(tl.pointer_type(tl.uint16)), active_pairs.to(tl.uint16))
        tl.store((slot_base + 4).to(tl.pointer_type(tl.uint16)), tl.full((), 0, dtype=tl.uint16))
        tl.store((slot_base + 6).to(tl.pointer_type(tl.uint16)), tl.full((), 0x504B, dtype=tl.uint16))

        raw_dst = (slot_base + 8).to(tl.pointer_type(tl.uint32))
        tl.store(raw_dst + lane, pair32, mask=valid)
        tl.store(subchunk_sizes_ptr + slot_idx, sz_raw.to(tl.int32))


@triton.jit
def _decode_subchunk_tri_mode(
    slot_base,
    kv_u32_ptr,
    dst_offset,
    lane,
    CHUNK_PAIRS: tl.constexpr,
):
    """Single-pass tri-mode subchunk decoder (zero second-pass global scatter, zero barrier)."""
    QUAD_CNT: tl.constexpr = CHUNK_PAIRS // 4

    mode = tl.load(slot_base + 0)
    e_base = tl.load(slot_base + 1).to(tl.uint32)
    active_pairs = tl.load((slot_base + 2).to(tl.pointer_type(tl.uint16))).to(tl.int32)
    total_esc = tl.load((slot_base + 4).to(tl.pointer_type(tl.uint16))).to(tl.int32)
    valid = lane < active_pairs

    if mode == 1:
        raw_src = (slot_base + 8).to(tl.pointer_type(tl.uint32))
        pair32 = tl.load(raw_src + lane, mask=valid, other=0)
        tl.store(kv_u32_ptr + dst_offset, pair32, mask=valid)
    elif mode == 2:
        sm_src = (slot_base + 8).to(tl.pointer_type(tl.uint16))
        sm16 = tl.load(sm_src + lane).to(tl.uint32)

        code_src = slot_base + 8 + CHUNK_PAIRS * 2
        q_lane = tl.arange(0, QUAD_CNT)
        b0 = tl.load(code_src + q_lane).to(tl.uint32)
        b1 = tl.load(code_src + QUAD_CNT + q_lane).to(tl.uint32)
        b2 = tl.load(code_src + 2 * QUAD_CNT + q_lane).to(tl.uint32)
        pack24 = b0 | (b1 << 8) | (b2 << 16)

        q_shift = (tl.arange(0, 4)[None, :] * 6).to(tl.uint32)
        pair6 = tl.reshape((pack24[:, None] >> q_shift) & 0x3F, (CHUNK_PAIRS,))
        c0 = pair6 & 0x07
        c1 = (pair6 >> 3) & 0x07

        e0 = tl.where(c0 < 7, c0 + e_base, 0)
        e1 = tl.where(c1 < 7, c1 + e_base, 0)

        if total_esc > 0:
            esc0 = (c0 == 7).to(tl.int32)
            esc1 = (c1 == 7).to(tl.int32)
            cnt = esc0 + esc1
            rank = tl.cumsum(cnt, axis=0) - cnt
            esc_src = code_src + QUAD_CNT * 3
            raw_e0 = tl.load(esc_src + rank, mask=(esc0 == 1), other=0).to(tl.uint32)
            raw_e1 = tl.load(esc_src + rank + esc0, mask=(esc1 == 1), other=0).to(tl.uint32)
            e0 = tl.where(c0 == 7, raw_e0, e0)
            e1 = tl.where(c1 == 7, raw_e1, e1)

        sm0 = sm16 & 0xFF
        sm1 = (sm16 >> 8) & 0xFF
        u0 = ((sm0 & 0x80) << 8) | (e0 << 7) | (sm0 & 0x7F)
        u1 = ((sm1 & 0x80) << 8) | (e1 << 7) | (sm1 & 0x7F)
        tl.store(kv_u32_ptr + dst_offset, u0 | (u1 << 16), mask=valid)
    else:
        sm_src = (slot_base + 8).to(tl.pointer_type(tl.uint16))
        sm16 = tl.load(sm_src + lane, mask=valid, other=0).to(tl.uint32)

        code_src = slot_base + 8 + active_pairs * 2
        code8 = tl.load(code_src + lane, mask=valid, other=0).to(tl.uint32)
        c0 = code8 & 0x0F
        c1 = (code8 >> 4) & 0x0F

        e0 = tl.where(c0 < 14, c0 + e_base, 0)
        e1 = tl.where(c1 < 14, c1 + e_base, 0)

        if total_esc > 0:
            esc0 = ((c0 == 15) & valid).to(tl.int32)
            esc1 = ((c1 == 15) & valid).to(tl.int32)
            cnt = esc0 + esc1
            rank = tl.cumsum(cnt, axis=0) - cnt
            esc_src = slot_base + 8 + active_pairs * 3
            raw_e0 = tl.load(esc_src + rank, mask=(esc0 == 1), other=0).to(tl.uint32)
            raw_e1 = tl.load(esc_src + rank + esc0, mask=(esc1 == 1), other=0).to(tl.uint32)
            e0 = tl.where(c0 == 15, raw_e0, e0)
            e1 = tl.where(c1 == 15, raw_e1, e1)

        sm0 = sm16 & 0xFF
        sm1 = (sm16 >> 8) & 0xFF
        u0 = ((sm0 & 0x80) << 8) | (e0 << 7) | (sm0 & 0x7F)
        u1 = ((sm1 & 0x80) << 8) | (e1 << 7) | (sm1 & 0x7F)
        tl.store(kv_u32_ptr + dst_offset, u0 | (u1 << 16), mask=valid)


@triton.jit
def _paged_encode_subchunks_kernel(
    kv_u32_ptr,            # *uint32 view of paged kv_cache
    block_ids_ptr,         # *int32 [B]
    stage_u8_ptr,          # *uint8 [B, subchunks_per_block, SUBCHUNK_SLOT_BYTES]
    subchunk_sizes_ptr,    # *int32 [B, subchunks_per_block]
    pairs_per_block,
    subchunks_per_block,
    pairs_per_half,
    stride_half_u32: tl.int64,
    stride_block_u32: tl.int64,
    E_BASE: tl.constexpr,
    CHUNK_PAIRS: tl.constexpr,
    MAX_ESC: tl.constexpr,
    SLOT_BYTES: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)

    phys_block = tl.load(block_ids_ptr + pid_b).to(tl.int64)
    lane = tl.arange(0, CHUNK_PAIRS)
    pair_idx = pid_s * CHUNK_PAIRS + lane
    valid = pair_idx < pairs_per_block
    active_pairs = tl.minimum(CHUNK_PAIRS, tl.maximum(0, pairs_per_block - pid_s * CHUNK_PAIRS))

    is_second_half = pair_idx >= pairs_per_half
    rel_pair = tl.where(is_second_half, pair_idx - pairs_per_half, pair_idx).to(tl.int64)
    src_offset = (
        tl.where(is_second_half, stride_half_u32, 0)
        + phys_block * stride_block_u32
        + rel_pair
    )
    pair32 = tl.load(kv_u32_ptr + src_offset, mask=valid, other=0)

    slot_idx = pid_b.to(tl.int64) * subchunks_per_block + pid_s
    slot_base = stage_u8_ptr + slot_idx * SLOT_BYTES

    _encode_subchunk_tri_mode(
        pair32,
        valid,
        active_pairs,
        lane,
        slot_base,
        subchunk_sizes_ptr,
        slot_idx,
        E_BASE=E_BASE,
        CHUNK_PAIRS=CHUNK_PAIRS,
    )


@triton.jit
def _compact_block_packets_kernel(
    stage_u8_ptr,          # *uint8 [B, S, SLOT_BYTES]
    subchunk_sizes_ptr,    # *int32 [B, S]
    out_packets_u8_ptr,    # *uint8 [B, max_packet_stride]
    out_packet_sizes_ptr,  # *int32 [B]
    subchunks_per_block,
    max_packet_stride: tl.int64,
    SLOT_BYTES: tl.constexpr,
    COPY_VEC: tl.constexpr,
):
    """Packs S variable-length encoded subchunks of block `b` into one tight contiguous packet
    for minimum-byte PCIe DMA transfer, with an O(1) offset directory at the packet head."""
    pid_b = tl.program_id(0)
    pkt_base = out_packets_u8_ptr + pid_b.to(tl.int64) * max_packet_stride

    dir_bytes = ((subchunks_per_block * 4 + 15) // 16) * 16
    write_cursor = 16 + dir_bytes
    dir_ptr = (pkt_base + 16).to(tl.pointer_type(tl.int32))

    vec = tl.arange(0, COPY_VEC)

    for s in range(subchunks_per_block):
        slot_idx = pid_b.to(tl.int64) * subchunks_per_block + s
        sz = tl.load(subchunk_sizes_ptr + slot_idx)
        # Align each subchunk start to 4 bytes inside packet so uint16/uint32 loads stay aligned!
        write_cursor = (write_cursor + 3) & (~3)
        tl.store(dir_ptr + s, write_cursor)

        src_base = stage_u8_ptr + slot_idx * SLOT_BYTES
        dst_base = pkt_base + write_cursor

        # Copy `sz` bytes (sz <= 4104, COPY_VEC >= 4096) in at most 2 vectorized passes
        m0 = vec < sz
        b0 = tl.load(src_base + vec, mask=m0, other=0)
        tl.store(dst_base + vec, b0, mask=m0)

        vec2 = vec + COPY_VEC
        m1 = vec2 < sz
        b1 = tl.load(src_base + vec2, mask=m1, other=0)
        tl.store(dst_base + vec2, b1, mask=m1)

        write_cursor += sz

    # Write 16-byte Block Packet Header:
    # [0..3]: magic32 (0x564B5250 = 'PRKV'), [4..7]: total_packet_bytes (int32),
    # [8..11]: subchunks_per_block (int32), [12..15]: reserved (0)
    hdr32 = pkt_base.to(tl.pointer_type(tl.uint32))
    tl.store(hdr32 + 0, tl.full((), 0x564B5250, dtype=tl.uint32))
    tl.store(hdr32 + 1, write_cursor.to(tl.uint32))
    tl.store(hdr32 + 2, subchunks_per_block.to(tl.uint32))
    tl.store(hdr32 + 3, tl.full((), 0, dtype=tl.uint32))

    tl.store(out_packet_sizes_ptr + pid_b, write_cursor)


@triton.jit
def _pack_flat_batch_kernel(
    packets_u8_ptr,        # *uint8 [B, max_packet_stride]
    sizes_ptr,             # *int32 [B]
    out_flat_u8_ptr,       # *uint8 [B * max_packet_stride]
    out_offsets_ptr,       # *int32 [B]
    out_total_bytes_ptr,   # *int32 [1]
    num_blocks,
    max_packet_stride: tl.int64,
    COPY_VEC: tl.constexpr,
):
    """Coalesces `B` variable-length packets end-to-end on GPU so D2H needs only 1 cudaMemcpyAsync."""
    pid_b = tl.program_id(0)
    # Compute 16-byte aligned prefix offset up to `pid_b`
    cursor: tl.int64 = 0
    for i in range(num_blocks):
        sz_i = tl.load(sizes_ptr + i)
        aligned_i = (sz_i + 15) & (~15)
        if i == pid_b:
            tl.store(out_offsets_ptr + pid_b, cursor.to(tl.int32))
        if i < pid_b:
            cursor += aligned_i

    if pid_b == num_blocks - 1:
        sz_last = tl.load(sizes_ptr + pid_b)
        tl.store(out_total_bytes_ptr, (cursor + sz_last).to(tl.int32))

    my_sz = tl.load(sizes_ptr + pid_b)
    src_base = packets_u8_ptr + pid_b.to(tl.int64) * max_packet_stride
    dst_base = out_flat_u8_ptr + cursor

    vec = tl.arange(0, COPY_VEC)
    off = 0
    while off < my_sz:
        idx = off + vec
        m = idx < my_sz
        val = tl.load(src_base + idx, mask=m, other=0)
        tl.store(dst_base + idx, val, mask=m)
        off += COPY_VEC


@triton.jit
def _paged_decode_packets_kernel(
    in_packets_u8_ptr,     # *uint8 [B, max_packet_stride] or flat buffer
    pkt_offsets_ptr,       # *int32 [B] (used when USE_OFFSETS=True)
    block_ids_ptr,         # *int32 [B]
    kv_u32_ptr,            # *uint32 view of paged kv_cache
    pairs_per_block,
    subchunks_per_block,
    pairs_per_half,
    stride_half_u32: tl.int64,
    stride_block_u32: tl.int64,
    max_packet_stride: tl.int64,
    CHUNK_PAIRS: tl.constexpr,
    USE_OFFSETS: tl.constexpr,
):
    """Directly unpacks tight H2D packets and scatters exact BF16 pairs into vLLM Paged KV Cache."""
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)

    phys_block = tl.load(block_ids_ptr + pid_b).to(tl.int64)
    if USE_OFFSETS:
        pkt_off = tl.load(pkt_offsets_ptr + pid_b).to(tl.int64)
        pkt_base = in_packets_u8_ptr + pkt_off
    else:
        pkt_base = in_packets_u8_ptr + pid_b.to(tl.int64) * max_packet_stride
    dir_ptr = (pkt_base + 16).to(tl.pointer_type(tl.int32))
    sub_off = tl.load(dir_ptr + pid_s)
    slot_base = pkt_base + sub_off

    lane = tl.arange(0, CHUNK_PAIRS)
    pair_idx = pid_s * CHUNK_PAIRS + lane

    is_second_half = pair_idx >= pairs_per_half
    rel_pair = tl.where(is_second_half, pair_idx - pairs_per_half, pair_idx).to(tl.int64)
    dst_offset = (
        tl.where(is_second_half, stride_half_u32, 0)
        + phys_block * stride_block_u32
        + rel_pair
    )

    _decode_subchunk_tri_mode(
        slot_base,
        kv_u32_ptr,
        dst_offset,
        lane,
        CHUNK_PAIRS=CHUNK_PAIRS,
    )


class PagedBitPlaneWorkspace:
    """Pre-allocated, CUDA-stream-safe GPU staging buffers (zero runtime malloc / zero sync)."""

    def __init__(self, layout: PagedKVLayout, max_batch_blocks: int, device: torch.device):
        self.layout = layout
        self.max_batch_blocks = max_batch_blocks
        self.device = device
        self.max_packet_stride = ((layout.max_staged_block_bytes + 63) // 64) * 64

        self.subchunk_stage = torch.empty(
            (max_batch_blocks, layout.subchunks_per_block, SUBCHUNK_SLOT_BYTES),
            dtype=torch.uint8,
            device=device,
        )
        self.subchunk_sizes = torch.empty(
            (max_batch_blocks, layout.subchunks_per_block),
            dtype=torch.int32,
            device=device,
        )
        self.encode_packets = torch.empty(
            (max_batch_blocks, self.max_packet_stride),
            dtype=torch.uint8,
            device=device,
        )
        self.encode_sizes_gpu = torch.empty(
            (max_batch_blocks,),
            dtype=torch.int32,
            device=device,
        )
        self.encode_offsets_gpu = torch.empty(
            (max_batch_blocks,),
            dtype=torch.int32,
            device=device,
        )
        self.encode_total_bytes_gpu = torch.empty(
            (1,),
            dtype=torch.int32,
            device=device,
        )
        self.flat_encode_buf = torch.empty(
            (max_batch_blocks * self.max_packet_stride,),
            dtype=torch.uint8,
            device=device,
        )
        self.decode_packets = torch.empty(
            (max_batch_blocks, self.max_packet_stride),
            dtype=torch.uint8,
            device=device,
        )
        self.decode_offsets_gpu = torch.empty(
            (max_batch_blocks,),
            dtype=torch.int32,
            device=device,
        )
        self.flat_decode_buf = torch.empty(
            (max_batch_blocks * self.max_packet_stride,),
            dtype=torch.uint8,
            device=device,
        )


def encode_paged_blocks_async(
    kv_layer: torch.Tensor,
    block_ids_gpu: torch.Tensor,
    workspace: PagedBitPlaneWorkspace,
    e_base: int = DEFAULT_E_BASE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode `B` paged blocks from `kv_layer` into tight packets without any CPU-GPU sync.

    Returns `(packets_gpu[:B], packet_sizes_gpu[:B])` enqueued on the current CUDA stream.
    """
    b = int(block_ids_gpu.numel())
    if b == 0:
        return workspace.encode_packets[:0], workspace.encode_sizes_gpu[:0]
    if b > workspace.max_batch_blocks:
        raise ValueError(f"Batch blocks {b} exceeds workspace capacity {workspace.max_batch_blocks}")

    layout = workspace.layout
    # View 16-bit storage as uint32 pairs using untyped_storage byte offset
    byte_off = kv_layer.storage_offset() * 2
    kv_u32 = torch.empty(0, dtype=torch.uint32, device=kv_layer.device)
    kv_u32.set_(
        kv_layer.untyped_storage(),
        byte_off // 4,
        (kv_layer.untyped_storage().nbytes() // 4 - byte_off // 4,),
    )

    grid_enc = (b, layout.subchunks_per_block)
    _paged_encode_subchunks_kernel[grid_enc](
        kv_u32,
        block_ids_gpu,
        workspace.subchunk_stage,
        workspace.subchunk_sizes,
        layout.pairs_per_block,
        layout.subchunks_per_block,
        layout.pairs_per_half,
        layout.stride_half_u32,
        layout.stride_block_u32,
        E_BASE=e_base,
        CHUNK_PAIRS=SUBCHUNK_PAIRS,
        MAX_ESC=MAX_SUBCHUNK_ESCAPES,
        SLOT_BYTES=SUBCHUNK_SLOT_BYTES,
        num_warps=4,
    )

    _compact_block_packets_kernel[(b,)](
        workspace.subchunk_stage,
        workspace.subchunk_sizes,
        workspace.encode_packets,
        workspace.encode_sizes_gpu,
        layout.subchunks_per_block,
        workspace.max_packet_stride,
        SLOT_BYTES=SUBCHUNK_SLOT_BYTES,
        COPY_VEC=4096,
        num_warps=4,
    )
    return workspace.encode_packets[:b], workspace.encode_sizes_gpu[:b]


def encode_paged_blocks_flat_async(
    kv_layer: torch.Tensor,
    block_ids_gpu: torch.Tensor,
    workspace: PagedBitPlaneWorkspace,
    e_base: int = DEFAULT_E_BASE,
    out_flat_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode `B` paged blocks and pack them end-to-end into `out_flat_buf` (or `workspace.flat_encode_buf`)
    so Device-to-Host DMA requires only ONE single `cudaMemcpyAsync` per layer."""
    target_flat = out_flat_buf if out_flat_buf is not None else workspace.flat_encode_buf
    b = int(block_ids_gpu.numel())
    if b == 0:
        return (
            target_flat[:0],
            workspace.encode_offsets_gpu[:0],
            workspace.encode_sizes_gpu[:0],
            workspace.encode_total_bytes_gpu,
        )
    encode_paged_blocks_async(kv_layer, block_ids_gpu, workspace, e_base=e_base)
    _pack_flat_batch_kernel[(b,)](
        workspace.encode_packets,
        workspace.encode_sizes_gpu,
        target_flat,
        workspace.encode_offsets_gpu,
        workspace.encode_total_bytes_gpu,
        b,
        workspace.max_packet_stride,
        COPY_VEC=4096,
        num_warps=4,
    )
    return (
        target_flat,
        workspace.encode_offsets_gpu[:b],
        workspace.encode_sizes_gpu[:b],
        workspace.encode_total_bytes_gpu,
    )


def decode_paged_blocks_async(
    packets_gpu: torch.Tensor,
    block_ids_gpu: torch.Tensor,
    kv_layer: torch.Tensor,
    layout: PagedKVLayout,
    max_packet_stride: int,
) -> None:
    """Unpack `B` strided compressed packets on GPU directly into `kv_layer` paged blocks."""
    b = int(block_ids_gpu.numel())
    if b == 0:
        return

    byte_off = kv_layer.storage_offset() * 2
    kv_u32 = torch.empty(0, dtype=torch.uint32, device=kv_layer.device)
    kv_u32.set_(
        kv_layer.untyped_storage(),
        byte_off // 4,
        (kv_layer.untyped_storage().nbytes() // 4 - byte_off // 4,),
    )

    grid_dec = (b, layout.subchunks_per_block)
    _paged_decode_packets_kernel[grid_dec](
        packets_gpu,
        block_ids_gpu,  # unused when USE_OFFSETS=False
        block_ids_gpu,
        kv_u32,
        layout.pairs_per_block,
        layout.subchunks_per_block,
        layout.pairs_per_half,
        layout.stride_half_u32,
        layout.stride_block_u32,
        max_packet_stride,
        CHUNK_PAIRS=SUBCHUNK_PAIRS,
        USE_OFFSETS=False,
        num_warps=4,
    )


def decode_flat_packets_async(
    flat_packets_gpu: torch.Tensor,
    pkt_offsets_gpu: torch.Tensor,
    block_ids_gpu: torch.Tensor,
    kv_layer: torch.Tensor,
    layout: PagedKVLayout,
) -> None:
    """Unpack `B` end-to-end flat packets (transferred in 1 H2D DMA) into `kv_layer`."""
    b = int(block_ids_gpu.numel())
    if b == 0:
        return

    byte_off = kv_layer.storage_offset() * 2
    kv_u32 = torch.empty(0, dtype=torch.uint32, device=kv_layer.device)
    kv_u32.set_(
        kv_layer.untyped_storage(),
        byte_off // 4,
        (kv_layer.untyped_storage().nbytes() // 4 - byte_off // 4,),
    )

    grid_dec = (b, layout.subchunks_per_block)
    _paged_decode_packets_kernel[grid_dec](
        flat_packets_gpu,
        pkt_offsets_gpu,
        block_ids_gpu,
        kv_u32,
        layout.pairs_per_block,
        layout.subchunks_per_block,
        layout.pairs_per_half,
        layout.stride_half_u32,
        layout.stride_block_u32,
        0,
        CHUNK_PAIRS=SUBCHUNK_PAIRS,
        USE_OFFSETS=True,
        num_warps=4,
    )


@triton.jit
def _multilayer_encode_subchunks_kernel(
    kv_layer_ptrs_u64,     # *uint64 [L], each pointing to layer's uint32 KV base
    block_ids_ptr,         # *int32 [B]
    stage_u8_ptr,          # *uint8 [L * B * subchunks_per_block, SLOT_BYTES]
    subchunk_sizes_ptr,    # *int32 [L * B * subchunks_per_block]
    num_blocks,
    pairs_per_block,
    subchunks_per_block,
    pairs_per_half,
    stride_half_u32: tl.int64,
    stride_block_u32: tl.int64,
    E_BASE: tl.constexpr,
    CHUNK_PAIRS: tl.constexpr,
    MAX_ESC: tl.constexpr,
    SLOT_BYTES: tl.constexpr,
):
    """3D Fused Gather + Bit-Plane Encode across ALL `L` Transformer layers in ONE launch."""
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_l = tl.program_id(2)

    kv_addr = tl.load(kv_layer_ptrs_u64 + pid_l)
    kv_u32_ptr = kv_addr.to(tl.pointer_type(tl.uint32))

    phys_block = tl.load(block_ids_ptr + pid_b).to(tl.int64)
    lane = tl.arange(0, CHUNK_PAIRS)
    pair_idx = pid_s * CHUNK_PAIRS + lane
    valid = pair_idx < pairs_per_block
    active_pairs = tl.minimum(CHUNK_PAIRS, tl.maximum(0, pairs_per_block - pid_s * CHUNK_PAIRS))

    is_second_half = pair_idx >= pairs_per_half
    rel_pair = tl.where(is_second_half, pair_idx - pairs_per_half, pair_idx).to(tl.int64)
    src_offset = (
        tl.where(is_second_half, stride_half_u32, 0)
        + phys_block * stride_block_u32
        + rel_pair
    )
    pair32 = tl.load(kv_u32_ptr + src_offset, mask=valid, other=0)

    pkt_idx = pid_l.to(tl.int64) * num_blocks + pid_b.to(tl.int64)
    slot_idx = pkt_idx * subchunks_per_block + pid_s
    slot_base = stage_u8_ptr + slot_idx * SLOT_BYTES

    _encode_subchunk_tri_mode(
        pair32,
        valid,
        active_pairs,
        lane,
        slot_base,
        subchunk_sizes_ptr,
        slot_idx,
        E_BASE=E_BASE,
        CHUNK_PAIRS=CHUNK_PAIRS,
    )


@triton.jit
def _multilayer_decode_packets_kernel(
    in_packets_u8_ptr,     # *uint8 [L * B, max_packet_stride]
    block_ids_ptr,         # *int32 [B]
    kv_layer_ptrs_u64,     # *uint64 [L]
    num_blocks,
    pairs_per_block,
    subchunks_per_block,
    pairs_per_half,
    stride_half_u32: tl.int64,
    stride_block_u32: tl.int64,
    max_packet_stride: tl.int64,
    CHUNK_PAIRS: tl.constexpr,
):
    """3D Fused Unpack + Scatter across ALL `L` Transformer layers in ONE single launch."""
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_l = tl.program_id(2)

    kv_addr = tl.load(kv_layer_ptrs_u64 + pid_l)
    kv_u32_ptr = kv_addr.to(tl.pointer_type(tl.uint32))

    phys_block = tl.load(block_ids_ptr + pid_b).to(tl.int64)
    pkt_idx = pid_l.to(tl.int64) * num_blocks + pid_b.to(tl.int64)
    pkt_base = in_packets_u8_ptr + pkt_idx * max_packet_stride

    dir_ptr = (pkt_base + 16).to(tl.pointer_type(tl.int32))
    sub_off = tl.load(dir_ptr + pid_s)
    slot_base = pkt_base + sub_off

    lane = tl.arange(0, CHUNK_PAIRS)
    pair_idx = pid_s * CHUNK_PAIRS + lane

    is_second_half = pair_idx >= pairs_per_half
    rel_pair = tl.where(is_second_half, pair_idx - pairs_per_half, pair_idx).to(tl.int64)
    dst_offset = (
        tl.where(is_second_half, stride_half_u32, 0)
        + phys_block * stride_block_u32
        + rel_pair
    )

    _decode_subchunk_tri_mode(
        slot_base,
        kv_u32_ptr,
        dst_offset,
        lane,
        CHUNK_PAIRS=CHUNK_PAIRS,
    )


class MultiLayerBitPlaneWorkspace:
    """Pre-allocated 3D multi-layer workspace for single-launch encode/decode + cuMemcpyBatchAsync."""

    def __init__(
        self,
        layout: PagedKVLayout,
        num_layers: int,
        max_batch_blocks: int,
        device: torch.device,
    ):
        self.layout = layout
        self.num_layers = num_layers
        self.max_batch_blocks = max_batch_blocks
        self.device = device
        self.max_packet_stride = ((layout.max_staged_block_bytes + 63) // 64) * 64
        total_pkts = num_layers * max_batch_blocks

        self.subchunk_stage = torch.empty(
            (total_pkts * layout.subchunks_per_block, SUBCHUNK_SLOT_BYTES),
            dtype=torch.uint8,
            device=device,
        )
        self.subchunk_sizes = torch.empty(
            (total_pkts * layout.subchunks_per_block,),
            dtype=torch.int32,
            device=device,
        )
        self.packets_buf = torch.empty(
            (total_pkts, self.max_packet_stride),
            dtype=torch.uint8,
            device=device,
        )
        self.packet_sizes_gpu = torch.empty(
            (total_pkts,),
            dtype=torch.int32,
            device=device,
        )


def encode_multilayer_paged_async(
    kv_layer_ptrs_u64: torch.Tensor,
    block_ids_gpu: torch.Tensor,
    workspace: MultiLayerBitPlaneWorkspace,
    out_packets_buf: torch.Tensor | None = None,
    out_sizes_gpu: torch.Tensor | None = None,
    e_base: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode `B` paged blocks across ALL `L` layers in just 2 Triton launches."""
    b = int(block_ids_gpu.numel())
    num_layers = int(kv_layer_ptrs_u64.numel())
    target_pkts = out_packets_buf if out_packets_buf is not None else workspace.packets_buf
    target_sizes = out_sizes_gpu if out_sizes_gpu is not None else workspace.packet_sizes_gpu
    if b == 0 or num_layers == 0:
        return target_pkts[:0], target_sizes[:0]
    if b > workspace.max_batch_blocks:
        raise ValueError(
            f"Batch blocks {b} exceeds workspace capacity {workspace.max_batch_blocks}"
        )

    layout = workspace.layout
    total_pkts = num_layers * b
    grid_enc = (b, layout.subchunks_per_block, num_layers)
    _multilayer_encode_subchunks_kernel[grid_enc](
        kv_layer_ptrs_u64,
        block_ids_gpu,
        workspace.subchunk_stage,
        workspace.subchunk_sizes,
        b,
        layout.pairs_per_block,
        layout.subchunks_per_block,
        layout.pairs_per_half,
        layout.stride_half_u32,
        layout.stride_block_u32,
        E_BASE=e_base,
        CHUNK_PAIRS=SUBCHUNK_PAIRS,
        MAX_ESC=MAX_SUBCHUNK_ESCAPES,
        SLOT_BYTES=SUBCHUNK_SLOT_BYTES,
        num_warps=4,
    )
    _compact_block_packets_kernel[(total_pkts,)](
        workspace.subchunk_stage,
        workspace.subchunk_sizes,
        target_pkts,
        target_sizes,
        layout.subchunks_per_block,
        workspace.max_packet_stride,
        SLOT_BYTES=SUBCHUNK_SLOT_BYTES,
        COPY_VEC=4096,
        num_warps=4,
    )
    return target_pkts[:total_pkts], target_sizes[:total_pkts]


def decode_multilayer_paged_async(
    packets_gpu: torch.Tensor,
    block_ids_gpu: torch.Tensor,
    kv_layer_ptrs_u64: torch.Tensor,
    layout: PagedKVLayout,
    max_packet_stride: int,
) -> None:
    """Unpack `L * B` compressed packets into ALL `L` paged KV layers in ONE single launch."""
    b = int(block_ids_gpu.numel())
    num_layers = int(kv_layer_ptrs_u64.numel())
    if b == 0 or num_layers == 0:
        return

    grid_dec = (b, layout.subchunks_per_block, num_layers)
    _multilayer_decode_packets_kernel[grid_dec](
        packets_gpu,
        block_ids_gpu,
        kv_layer_ptrs_u64,
        b,
        layout.pairs_per_block,
        layout.subchunks_per_block,
        layout.pairs_per_half,
        layout.stride_half_u32,
        layout.stride_block_u32,
        max_packet_stride,
        CHUNK_PAIRS=SUBCHUNK_PAIRS,
        num_warps=4,
    )


def compute_max_superblock_stride(layout: PagedKVLayout, num_layers: int) -> int:
    """Page-aligned (4 KiB) upper bound for a contiguous all-layer Super-Block packet."""
    total_subs = num_layers * layout.subchunks_per_block
    dir_bytes = ((total_subs * 4 + 15) // 16) * 16
    raw_max = 16 + dir_bytes + total_subs * SUBCHUNK_SLOT_BYTES
    return ((raw_max + 4095) // 4096) * 4096


@triton.jit
def _compute_superblock_offsets_kernel(
    subchunk_sizes_ptr,     # *int32 [L * B * S], indexed as (l * B + b) * S + s
    out_super_u8_ptr,       # *uint8 [B, max_super_stride]
    out_super_sizes_ptr,    # *int32 [B]
    num_blocks,
    num_layers,
    subchunks_per_block,
    max_super_stride: tl.int64,
):
    """Computes exact 4B-aligned intra-superblock directory offsets across all L layers."""
    pid_b = tl.program_id(0)
    super_base = out_super_u8_ptr + pid_b.to(tl.int64) * max_super_stride
    total_subs = num_layers * subchunks_per_block
    dir_bytes = ((total_subs * 4 + 15) // 16) * 16
    write_cursor = 16 + dir_bytes
    dir_ptr = (super_base + 16).to(tl.pointer_type(tl.int32))

    for l_idx in range(num_layers):
        pkt_idx = l_idx.to(tl.int64) * num_blocks + pid_b.to(tl.int64)
        for s_idx in range(subchunks_per_block):
            slot_idx = pkt_idx * subchunks_per_block + s_idx
            sz = tl.load(subchunk_sizes_ptr + slot_idx)
            write_cursor = (write_cursor + 3) & (~3)
            tl.store(dir_ptr + l_idx * subchunks_per_block + s_idx, write_cursor)
            write_cursor += sz

    hdr32 = super_base.to(tl.pointer_type(tl.uint32))
    tl.store(hdr32 + 0, tl.full((), 0x53504B56, dtype=tl.uint32))  # 'SPKV'
    tl.store(hdr32 + 1, write_cursor.to(tl.uint32))
    tl.store(hdr32 + 2, num_layers.to(tl.uint32))
    tl.store(hdr32 + 3, subchunks_per_block.to(tl.uint32))
    tl.store(out_super_sizes_ptr + pid_b, write_cursor)


@triton.jit
def _copy_superblock_subchunks_kernel(
    stage_u8_ptr,           # *uint8 [L * B * S, SLOT_BYTES]
    subchunk_sizes_ptr,     # *int32 [L * B * S]
    out_super_u8_ptr,       # *uint8 [B, max_super_stride]
    num_blocks,
    subchunks_per_block,
    max_super_stride: tl.int64,
    SLOT_BYTES: tl.constexpr,
    COPY_VEC: tl.constexpr,
):
    """2D parallel HBM copy packing all (B, L) compressed subchunks into contiguous Super-Blocks."""
    pid_b = tl.program_id(0)
    pid_l = tl.program_id(1)
    super_base = out_super_u8_ptr + pid_b.to(tl.int64) * max_super_stride
    dir_ptr = (super_base + 16).to(tl.pointer_type(tl.int32))
    pkt_idx = pid_l.to(tl.int64) * num_blocks + pid_b.to(tl.int64)
    vec = tl.arange(0, COPY_VEC)

    for s_idx in range(subchunks_per_block):
        slot_idx = pkt_idx * subchunks_per_block + s_idx
        sz = tl.load(subchunk_sizes_ptr + slot_idx)
        dst_off = tl.load(dir_ptr + pid_l * subchunks_per_block + s_idx)
        src_base = stage_u8_ptr + slot_idx * SLOT_BYTES
        dst_base = super_base + dst_off

        m0 = vec < sz
        b0 = tl.load(src_base + vec, mask=m0, other=0)
        tl.store(dst_base + vec, b0, mask=m0)

        vec2 = vec + COPY_VEC
        m1 = vec2 < sz
        b1 = tl.load(src_base + vec2, mask=m1, other=0)
        tl.store(dst_base + vec2, b1, mask=m1)


@triton.jit
def _multilayer_decode_superblocks_kernel(
    in_super_u8_ptr,        # *uint8 [B, max_super_stride]
    block_ids_ptr,          # *int32 [B]
    kv_layer_ptrs_u64,      # *uint64 [L]
    pairs_per_block,
    subchunks_per_block,
    pairs_per_half,
    stride_half_u32: tl.int64,
    stride_block_u32: tl.int64,
    max_super_stride: tl.int64,
    CHUNK_PAIRS: tl.constexpr,
):
    """3D Fused Unpack + Scatter directly from contiguous Super-Blocks into all L paged KV layers."""
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_l = tl.program_id(2)

    kv_addr = tl.load(kv_layer_ptrs_u64 + pid_l)
    kv_u32_ptr = kv_addr.to(tl.pointer_type(tl.uint32))

    phys_block = tl.load(block_ids_ptr + pid_b).to(tl.int64)
    super_base = in_super_u8_ptr + pid_b.to(tl.int64) * max_super_stride
    dir_ptr = (super_base + 16).to(tl.pointer_type(tl.int32))
    sub_off = tl.load(dir_ptr + pid_l * subchunks_per_block + pid_s)
    slot_base = super_base + sub_off

    lane = tl.arange(0, CHUNK_PAIRS)
    pair_idx = pid_s * CHUNK_PAIRS + lane

    is_second_half = pair_idx >= pairs_per_half
    rel_pair = tl.where(is_second_half, pair_idx - pairs_per_half, pair_idx).to(tl.int64)
    dst_offset = (
        tl.where(is_second_half, stride_half_u32, 0)
        + phys_block * stride_block_u32
        + rel_pair
    )

    _decode_subchunk_tri_mode(
        slot_base,
        kv_u32_ptr,
        dst_offset,
        lane,
        CHUNK_PAIRS=CHUNK_PAIRS,
    )


def encode_multilayer_superblocks_async(
    kv_layer_ptrs_u64: torch.Tensor,
    block_ids_gpu: torch.Tensor,
    workspace: MultiLayerBitPlaneWorkspace,
    out_super_buf: torch.Tensor,
    out_super_sizes_gpu: torch.Tensor,
    max_super_stride: int,
    e_base: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode `B` paged blocks across all `L` layers into `B` contiguous Super-Blocks."""
    b = int(block_ids_gpu.numel())
    num_layers = int(kv_layer_ptrs_u64.numel())
    if b == 0 or num_layers == 0:
        return out_super_buf[:0], out_super_sizes_gpu[:0]
    if b > workspace.max_batch_blocks:
        raise ValueError(
            f"Batch blocks {b} exceeds workspace capacity {workspace.max_batch_blocks}"
        )

    layout = workspace.layout
    _multilayer_encode_subchunks_kernel[(b, layout.subchunks_per_block, num_layers)](
        kv_layer_ptrs_u64,
        block_ids_gpu,
        workspace.subchunk_stage,
        workspace.subchunk_sizes,
        b,
        layout.pairs_per_block,
        layout.subchunks_per_block,
        layout.pairs_per_half,
        layout.stride_half_u32,
        layout.stride_block_u32,
        E_BASE=e_base,
        CHUNK_PAIRS=SUBCHUNK_PAIRS,
        MAX_ESC=MAX_SUBCHUNK_ESCAPES,
        SLOT_BYTES=SUBCHUNK_SLOT_BYTES,
        num_warps=4,
    )
    _compute_superblock_offsets_kernel[(b,)](
        workspace.subchunk_sizes,
        out_super_buf,
        out_super_sizes_gpu,
        b,
        num_layers,
        layout.subchunks_per_block,
        max_super_stride,
        num_warps=1,
    )
    _copy_superblock_subchunks_kernel[(b, num_layers)](
        workspace.subchunk_stage,
        workspace.subchunk_sizes,
        out_super_buf,
        b,
        layout.subchunks_per_block,
        max_super_stride,
        SLOT_BYTES=SUBCHUNK_SLOT_BYTES,
        COPY_VEC=4096,
        num_warps=4,
    )
    return out_super_buf[:b], out_super_sizes_gpu[:b]


def decode_multilayer_superblocks_async(
    super_packets_gpu: torch.Tensor,
    block_ids_gpu: torch.Tensor,
    kv_layer_ptrs_u64: torch.Tensor,
    layout: PagedKVLayout,
    max_super_stride: int,
) -> None:
    """Unpack `B` contiguous Super-Blocks directly into all `L` paged KV layers in 1 launch."""
    b = int(block_ids_gpu.numel())
    num_layers = int(kv_layer_ptrs_u64.numel())
    if b == 0 or num_layers == 0:
        return

    _multilayer_decode_superblocks_kernel[(b, layout.subchunks_per_block, num_layers)](
        super_packets_gpu,
        block_ids_gpu,
        kv_layer_ptrs_u64,
        layout.pairs_per_block,
        layout.subchunks_per_block,
        layout.pairs_per_half,
        layout.stride_half_u32,
        layout.stride_block_u32,
        max_super_stride,
        CHUNK_PAIRS=SUBCHUNK_PAIRS,
        num_warps=4,
    )
