"""Allocate native GGUF expert precision using BF16 weight reconstruction error."""

import argparse
import json
import re
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFEndian, GGUFReader, ReaderTensor, dequantize
from gguf.quants import BF16, Q1_0, Q2_0, Q4_0
from repack_ple import weights_digest, write_repacked

EXPERT = re.compile(r"blk\.\d+\.ffn_(gate|up|down)_exps\.weight")
ENCODERS = {
    GGMLQuantizationType.Q1_0: Q1_0,
    GGMLQuantizationType.Q2_0: Q2_0,
    GGMLQuantizationType.Q4_0: Q4_0,
}
SAMPLE_ROWS = 1024
CHUNK_ROWS = 8192


@dataclass(frozen=True)
class Promotion:
    name: str
    encoding: GGMLQuantizationType
    extra_bytes: int
    error_reduction: float


def fit_promotions(promotions: list[Promotion], remaining: int) -> list[Promotion]:
    if remaining < 0:
        raise ValueError("The smallest expert configuration exceeds the file size target")
    selected = []
    ranked = sorted(promotions, key=lambda item: (-item.error_reduction / item.extra_bytes, item.name))
    for item in ranked:
        if item.error_reduction > 0 and item.extra_bytes <= remaining:
            selected.append(item)
            remaining -= item.extra_bytes
    return selected


def rows(tensor: ReaderTensor) -> np.ndarray:
    return tensor.data.reshape(-1, tensor.data.shape[-1])


def size(tensor: ReaderTensor, encoding: GGMLQuantizationType) -> int:
    block, nbytes = GGML_QUANT_SIZES[encoding]
    if int(tensor.shape[0]) % block:
        raise ValueError(f"{tensor.name} has a row width incompatible with {encoding.name}")
    return tensor.n_elements // block * nbytes


def pack_rows(values: np.ndarray, encoding: GGMLQuantizationType) -> np.ndarray:
    if encoding != GGMLQuantizationType.Q2_0:
        return ENCODERS[encoding].quantize_rows(values)

    # Q2_0 accepts (-1, 0, 1, 2) times a shared scale. Fit its symmetric
    # ternary subset by alternating the assignment and least-squares scale.
    block, block_bytes = GGML_QUANT_SIZES[encoding]
    weights = values.reshape(-1, block)
    magnitude = np.abs(weights)
    scale = np.mean(magnitude, axis=1, keepdims=True) * np.float32(1.5)
    for _ in range(3):
        active = magnitude > scale * np.float32(0.5)
        total = magnitude.sum(axis=1, keepdims=True, where=active)
        count = np.count_nonzero(active, axis=1, keepdims=True).astype(np.float32)
        scale = total / np.maximum(count, np.float32(1))

    half_scale = scale.astype(np.float16)
    active = magnitude > half_scale.astype(np.float32) * np.float32(0.5)
    symbols = np.where(active, np.where(weights < 0, 0, 2), 1).astype(np.uint8)
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
    bits = np.bitwise_or.reduce(symbols.reshape(-1, block // 4, 4) << shifts, axis=-1)
    encoded = np.concatenate([half_scale.view(np.uint8), bits], axis=1)
    return encoded.reshape(*values.shape[:-1], values.shape[-1] // block * block_bytes)


def quantized_sample(sample: np.ndarray, encoding: GGMLQuantizationType) -> np.ndarray:
    return ENCODERS[encoding].dequantize_rows(pack_rows(sample, encoding))


def plan(
    original: GGUFReader,
    sources: dict[str, ReaderTensor],
    base_bytes: int,
    target: int,
) -> tuple[dict[str, GGMLQuantizationType], list[Promotion]]:
    downsize = target < base_bytes
    low = GGMLQuantizationType.Q1_0
    high = GGMLQuantizationType.Q2_0 if downsize else GGMLQuantizationType.Q4_0
    replacements = {}
    promotions = []
    floor_bytes = base_bytes

    for tensor in original.tensors:
        name = tensor.name
        if EXPERT.fullmatch(name) is None:
            continue
        source = sources[name]
        if source.tensor_type != GGMLQuantizationType.BF16 or not np.array_equal(source.shape, tensor.shape):
            raise ValueError(f"Expected matching BF16 weights for {name}")
        least_bytes = size(source, low) if downsize else tensor.n_bytes
        extra_bytes = size(source, high) - least_bytes
        if downsize:
            replacements[name] = low
            floor_bytes += least_bytes - tensor.n_bytes
        if extra_bytes <= 0:
            continue

        source_rows = rows(source)
        indexes = np.linspace(0, len(source_rows) - 1, min(len(source_rows), SAMPLE_ROWS), dtype=np.int64)
        sample = BF16.dequantize_rows(source_rows[indexes])
        before = quantized_sample(sample, low) if downsize else dequantize(rows(tensor)[indexes], tensor.tensor_type)
        after = quantized_sample(sample, high)
        energy = float(np.mean(np.square(sample)))
        if energy:
            error_reduction = float(np.mean(np.square(sample - before) - np.square(sample - after))) / energy
            promotions.append(Promotion(name, high, extra_bytes, error_reduction))

    # Reserve space for the changed title and any resulting header padding.
    selected = fit_promotions(promotions, target - floor_bytes - 4096)
    replacements.update({item.name: item.encoding for item in selected})
    return replacements, selected


def repack_experts(base: Path, bf16_shards: list[Path], output: Path, target: int) -> dict:
    original = GGUFReader(base)
    readers = [GGUFReader(path) for path in bf16_shards]
    if any(reader.endianess != GGUFEndian.LITTLE for reader in [original, *readers]):
        raise ValueError("The expert repacker requires little-endian GGUF files")
    sources = {tensor.name: tensor for reader in readers for tensor in reader.tensors if EXPERT.fullmatch(tensor.name)}
    base_bytes = base.stat().st_size
    encodings, promotions = plan(original, sources, base_bytes, target)
    if not encodings:
        raise ValueError("The expert budget did not select any tensors")

    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        replacements = {}
        for name, encoding in encodings.items():
            source = sources[name]
            source_rows = rows(source)
            block, block_bytes = GGML_QUANT_SIZES[encoding]
            shape = (*source.data.shape[:-1], int(source.shape[0]) // block * block_bytes)
            quant = np.memmap(Path(scratch) / name, dtype=np.uint8, mode="w+", shape=shape)
            quant_rows = quant.reshape(-1, shape[-1])
            for start in range(0, len(source_rows), CHUNK_ROWS):
                part = slice(start, start + CHUNK_ROWS)
                quant_rows[part] = pack_rows(BF16.dequantize_rows(source_rows[part]), encoding)
            quant.flush()
            replacements[name] = quant, encoding
        candidate = write_repacked(original, replacements, output, f"Qwen4-35B-A3B expert budget {target} bytes")

    unchanged = weights_digest(original, set(encodings))
    if weights_digest(candidate, set(encodings)) != unchanged:
        raise ValueError("A protected tensor changed during repacking")
    actual = output.stat().st_size
    if actual > target:
        raise ValueError(f"Model exceeded the size budget of {target} bytes")
    return {
        "base_bytes": base_bytes,
        "target_bytes": target,
        "candidate_bytes": actual,
        "modified_expert_tensors": len(encodings),
        "quant_types": dict(Counter(encoding.name for encoding in encodings.values())),
        "promotions": [item.name for item in promotions],
        "protected_weights_sha256": unchanged,
        "sample_rows_per_tensor": SAMPLE_ROWS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("target_bytes", type=int)
    parser.add_argument("bf16_shards", type=Path, nargs="+")
    args = parser.parse_args()
    report = repack_experts(args.base, args.bf16_shards, args.output, args.target_bytes)
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
