"""Command-line interface for PrismKV gateway, config generator, and diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

import uvicorn


def _cmd_kv_config(args: argparse.Namespace) -> int:
    cfg = {
        "kv_connector": "PrismKVConnector",
        "kv_connector_module_path": "prismkv.vllm_connector",
        "kv_role": "kv_both",
        "kv_load_failure_policy": "recompute",
        "kv_connector_extra_config": {
            "codec": args.codec,
            "dram_slabs": args.dram_slabs,
            "slab_bytes": args.slab_bytes,
            "enable_nvme": not args.disable_nvme,
            "nvme_path": args.nvme_path,
            "nvme_slots": args.nvme_slots,
            "sideband_sock": args.sideband_sock,
        },
    }
    print(json.dumps(cfg))
    return 0


def _cmd_proxy(args: argparse.Namespace) -> int:
    from prismkv.proxy import create_proxy_app

    app = create_proxy_app(
        upstream_base_url=args.upstream,
        ipc_socket_path=args.sideband_sock,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    import torch

    from prismkv import _prismkv_C
    from prismkv.batch_dma import has_batch_memcpy

    if torch.cuda.is_available():
        torch.cuda.init()

    info: dict[str, object] = {
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "crc32c_selftest_ok": (_prismkv_C.crc32c(b"123456789") == 0xE3069283),
        "zero_copy_batch_dma": has_batch_memcpy(),
    }
    pool = _prismkv_C.PinnedSlabPool(4, 4096, True)
    info["gpu_pinned"] = pool.is_gpu_pinned
    info["pin_backend"] = pool.pin_backend

    tmp_nvme = os.path.join(tempfile.gettempdir(), f"prismkv_doctor_{os.getpid()}.bin")
    nvme = _prismkv_C.UringNvmeTier(tmp_nvme, 8, 4096, 16)
    info["nvme_backend"] = nvme.backend_name
    del nvme
    try:
        os.remove(tmp_nvme)
    except OSError:
        pass

    print(json.dumps(info, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    default_tmp = tempfile.gettempdir()
    parser = argparse.ArgumentParser(prog="prismkv", description="PrismKV CLI")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_cfg = sub.add_parser("kv-config", help="Print --kv-transfer-config JSON for vllm serve")
    p_cfg.add_argument("--codec", choices=["bitplane", "raw"], default="bitplane")
    p_cfg.add_argument("--dram-slabs", type=int, default=2048)
    p_cfg.add_argument("--slab-bytes", type=int, default=69632)
    p_cfg.add_argument("--disable-nvme", action="store_true")
    p_cfg.add_argument(
        "--nvme-path",
        default=os.path.join(default_tmp, "prismkv_tier3.bin"),
    )
    p_cfg.add_argument("--nvme-slots", type=int, default=8192)
    p_cfg.add_argument(
        "--sideband-sock",
        default=os.path.join(default_tmp, "prismkv_sideband.sock"),
    )
    p_cfg.set_defaults(func=_cmd_kv_config)

    p_proxy = sub.add_parser("proxy", help="Run Session-Aware Prewarm Gateway")
    p_proxy.add_argument("--upstream", default="http://127.0.0.1:8000")
    p_proxy.add_argument("--host", default="127.0.0.1")
    p_proxy.add_argument("--port", type=int, default=8080)
    p_proxy.add_argument(
        "--sideband-sock",
        default=os.path.join(default_tmp, "prismkv_sideband.sock"),
    )
    p_proxy.add_argument("--log-level", default="info")
    p_proxy.set_defaults(func=_cmd_proxy)

    p_doc = sub.add_parser("doctor", help="Verify C++ PinnedSlabPool, CUDA pin, and Linux io_uring")
    p_doc.set_defaults(func=_cmd_doctor)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
