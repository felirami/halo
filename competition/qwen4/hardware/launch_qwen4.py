#!/usr/bin/env python3
"""Cross-platform llama-server launcher for compressed Qwen4-35B-A3B hardware profiles.

Supports macOS (Apple Silicon Metal), NVIDIA CUDA (12GB+, 8GB, 6GB), Windows Vulkan (8GB),
and CPU-only profiles using experimental `-ot` MoE expert offloading flags that keep all 40 F32
routers, all attention layers, shared experts, and KV cache on GPU while keeping the 2.88 GB
PLE table in host mmap memory.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys

PROFILES: dict[str, dict] = {
    "nvidia-12gb": {
        "description": "12 GB+ NVIDIA CUDA GPU (PLE on CPU)",
        "extra_args": ["--gpu-layers", "all", "--flash-attn", "on"],
    },
    "nvidia-8gb": {
        "description": "8 GB NVIDIA CUDA GPU (top 16 MoE layers on CPU)",
        "extra_args": [
            "--gpu-layers",
            "all",
            "--flash-attn",
            "on",
            "-ot",
            r"blk\.(2[4-9]|3[0-9])\.ffn_(gate|up|down)_exps\.weight=CPU",
        ],
    },
    "nvidia-6gb": {
        "description": "6 GB NVIDIA CUDA GPU (top 24 MoE layers on CPU)",
        "extra_args": [
            "--gpu-layers",
            "all",
            "--flash-attn",
            "on",
            "-ot",
            r"blk\.(1[6-9]|2[0-9]|3[0-9])\.ffn_(gate|up|down)_exps\.weight=CPU",
        ],
    },
    "macos-metal-24gb": {
        "description": "Apple Silicon Mac with 24 GB+ unified memory (full Metal offload + mmap PLE)",
        "extra_args": ["--gpu-layers", "all", "--flash-attn", "on"],
    },
    "macos-metal-16gb": {
        "description": "Apple Silicon Mac with 16 GB unified memory (mmap PLE + Q8_0 KV cache to reduce unified memory pressure)",
        "extra_args": [
            "--gpu-layers",
            "all",
            "--flash-attn",
            "on",
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q8_0",
        ],
    },
    "windows-vulkan-8gb": {
        "description": "8 GB AMD/Intel/NVIDIA GPU on Windows via Vulkan backend (top 16 MoE expert layers on CPU)",
        "extra_args": [
            "--gpu-layers",
            "all",
            "--flash-attn",
            "on",
            "-ot",
            r"blk\.(2[4-9]|3[0-9])\.ffn_(gate|up|down)_exps\.weight=CPU",
        ],
    },
    "cpu-only": {
        "description": "Pure CPU inference on 16 GB+ RAM laptops",
        "extra_args": ["--gpu-layers", "0"],
    },
}


def build_command(args: argparse.Namespace) -> list[str]:
    profile = PROFILES[args.profile]
    cmd = [
        args.server_bin,
        "--model",
        args.model,
        "--alias",
        "qwen4",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--ctx-size",
        str(args.ctx_size),
        "--ubatch-size",
        "512",
        "--parallel",
        "1",
        "--jinja",
        "--reasoning",
        "off",
    ]
    if args.threads:
        cmd += ["--threads", str(args.threads)]
    if args.tool_lora:
        cmd += ["--lora", args.tool_lora]
    if args.word_lora:
        cmd += ["--lora-scaled", f"{args.word_lora}:{args.word_scale:g}"]
    if args.profile != "cpu-only":
        cmd += ["-ot", "per_layer_token_embd=CPU"]
    cmd += profile["extra_args"]
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="nvidia-12gb")
    parser.add_argument("--model", required=True, help="Path to quantized Qwen4-35B-A3B GGUF file")
    parser.add_argument("--tool-lora", default="", help="Optional path to tool-use F16 GGUF LoRA adapter")
    parser.add_argument("--word-lora", default="", help="Optional path to concise wording F16 GGUF LoRA adapter")
    parser.add_argument("--word-scale", type=float, default=1.5, help="Scale for wording adapter (default: 1.5)")
    parser.add_argument("--server-bin", default="llama-server", help="Path to llama-server binary")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=0, help="CPU thread count (0 = llama.cpp default)")
    parser.add_argument("--dry-run", action="store_true", help="Print command without executing")
    args = parser.parse_args(argv)

    cmd = build_command(args)
    sys.stdout.write(f"# Profile: {args.profile} — {PROFILES[args.profile]['description']}\n")
    sys.stdout.write(shlex.join(cmd) + "\n")
    if args.dry_run:
        return 0
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
