"""Zero-Copy Hardware Scatter-Gather DMA Wrapper (`cuMemcpyBatchAsync` / `hipMemcpyBatchAsync`).

Enables transferring `L * B` variable-length compressed KV slabs directly between C++17
`PinnedSlabPool` slabs and GPU buffers in ONE single CUDA/HIP driver call with 0 bytes of
CPU host-to-host `memcpy`. Automatically detects driver support and falls back cleanly.
"""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np
import torch

CU_MEMCPY_SRC_ACCESS_ORDER_STREAM = 1
CU_MEMCPY_SRC_ACCESS_ORDER_ANY = 3


class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint), ("id", ctypes.c_int)]


class _CUmemcpyAttributes(ctypes.Structure):
    _fields_ = [
        ("srcAccessOrder", ctypes.c_uint),
        ("srcLocHint", _CUmemLocation),
        ("dstLocHint", _CUmemLocation),
        ("flags", ctypes.c_uint),
    ]


_BATCH_MEMCPY_FUNC_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_uint,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_void_p,
)

_RESOLVED: tuple[Any, int] | None = None
_TRIED_RESOLVE: bool = False


def resolve_batch_memcpy() -> tuple[Any, int] | None:
    """Return `(fn, num_attrs)` for `cuMemcpyBatchAsync` / `hipMemcpyBatchAsync`, or `None`."""
    global _RESOLVED, _TRIED_RESOLVE
    if _TRIED_RESOLVE:
        return _RESOLVED
    _TRIED_RESOLVE = True

    if not torch.cuda.is_available():
        return None
    try:
        torch.cuda.init()
        if getattr(torch.version, "hip", None):
            for soname in ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"):
                try:
                    lib = ctypes.CDLL(soname, mode=ctypes.RTLD_GLOBAL)
                    fn = lib.hipMemcpyBatchAsync
                    fn.restype = ctypes.c_uint
                    fn.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_size_t,
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_size_t,
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                    ]
                    _RESOLVED = (fn, 0)
                    return _RESOLVED
                except (OSError, AttributeError):
                    continue
            return None

        from cuda.bindings import driver as drv

        err, ptr, _ = drv.cuGetProcAddress(b"cuMemcpyBatchAsync", 12080, 0)
        if err == drv.CUresult.CUDA_SUCCESS and ptr:
            _RESOLVED = (_BATCH_MEMCPY_FUNC_TYPE(ptr), 1)
            return _RESOLVED
    except Exception:  # noqa: BLE001
        return None
    return None


def has_batch_memcpy() -> bool:
    return resolve_batch_memcpy() is not None


class BatchDmaSubmitter:
    """Thread-safe submitter for `cuMemcpyBatchAsync` over numpy `uint64` descriptor arrays."""

    def __init__(self, src_access_order: int = CU_MEMCPY_SRC_ACCESS_ORDER_ANY):
        res = resolve_batch_memcpy()
        if res is None:
            raise RuntimeError("cuMemcpyBatchAsync / hipMemcpyBatchAsync is unavailable")
        self._fn, self._num_attrs = res
        self._attrs = _CUmemcpyAttributes(srcAccessOrder=src_access_order)
        self._attrs_idx = ctypes.c_size_t(0)
        self._fail_idx = ctypes.c_size_t(0)
        self._is_rocm = bool(getattr(torch.version, "hip", None))

    def submit(
        self,
        dst_ptrs: np.ndarray,
        src_ptrs: np.ndarray,
        sizes: np.ndarray,
        count: int,
        stream: torch.cuda.Stream,
    ) -> None:
        if count <= 0:
            return
        max_step = 8192 if self._is_rocm else count
        stream_handle = stream.cuda_stream
        for off in range(0, count, max_step):
            chunk = min(max_step, count - off)
            err = self._fn(
                dst_ptrs[off : off + chunk].ctypes.data,
                src_ptrs[off : off + chunk].ctypes.data,
                sizes[off : off + chunk].ctypes.data,
                chunk,
                ctypes.addressof(self._attrs),
                ctypes.byref(self._attrs_idx),
                self._num_attrs,
                ctypes.byref(self._fail_idx),
                stream_handle,
            )
            if err != 0:
                raise RuntimeError(
                    f"PrismKV cuMemcpyBatchAsync failed: err={err} failIdx={self._fail_idx.value}"
                )
