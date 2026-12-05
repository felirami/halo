"""Replace one GGUF n-gram embedding with its native Q1_0 encoding."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFEndian, GGUFReader, GGUFWriter, dequantize, quantize

PLE_TENSOR = "per_layer_token_embd.weight"
Q1 = GGMLQuantizationType.Q1_0
BF16 = GGMLQuantizationType.BF16
ROWS_PER_CHUNK = 131_072


def weights_digest(reader: GGUFReader, excluded: set[str]) -> str:
    digest = hashlib.sha256()
    for tensor in reader.tensors:
        if tensor.name not in excluded:
            digest.update(memoryview(tensor.data).cast("B"))
    return digest.hexdigest()


def write_repacked(
    original: GGUFReader,
    replacements: dict[str, tuple[np.ndarray, GGMLQuantizationType]],
    output: Path,
    title: str,
) -> GGUFReader:
    if output.exists():
        raise FileExistsError(output)
    tensors = {tensor.name: tensor for tensor in original.tensors}
    if replacements.keys() - tensors.keys():
        raise ValueError("The output would replace an unknown tensor")
    writer = GGUFWriter(output, original.fields["general.architecture"].contents(), endianess=original.endianess)
    try:
        writer.add_custom_alignment(int(original.alignment))
        for name, field in original.fields.items():
            if name.startswith("GGUF.") or name in {"general.architecture", "general.alignment", "general.name"}:
                continue
            subtype = field.types[1] if len(field.types) > 1 else None
            writer.add_key_value(name, field.contents(), field.types[0], sub_type=subtype)
        writer.add_name(title)
        for tensor in original.tensors:
            data, dtype = replacements.get(tensor.name, (tensor.data, tensor.tensor_type))
            writer.add_tensor_info(tensor.name, data.shape, data.dtype, data.nbytes, dtype)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for tensor in original.tensors:
            data, _ = replacements.get(tensor.name, (tensor.data, tensor.tensor_type))
            writer.write_tensor_data(data, tensor_endianess=original.endianess)
    finally:
        writer.close()

    candidate = GGUFReader(output)
    output_tensors = {tensor.name: tensor for tensor in candidate.tensors}
    if tensors.keys() != output_tensors.keys():
        raise ValueError("The output tensor inventory differs from the original")
    for name, tensor in tensors.items():
        check = output_tensors[name]
        expected = replacements[name][1] if name in replacements else tensor.tensor_type
        if check.tensor_type != expected or not np.array_equal(check.shape, tensor.shape):
            raise ValueError(f"Unexpected output tensor format for {name}")
    return candidate


def repack(model: Path, bf16_engram: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    original = GGUFReader(model)
    source = GGUFReader(bf16_engram)
    tensors = {tensor.name: tensor for tensor in original.tensors}
    old_table = tensors[PLE_TENSOR]
    source_table = {tensor.name: tensor for tensor in source.tensors}[PLE_TENSOR]
    if source_table.tensor_type != BF16 or not np.array_equal(old_table.shape, source_table.shape):
        raise ValueError("Expected the BF16 n-gram table with the same dimensions as the original model")
    width, rows = map(int, source_table.shape)
    block_size, block_bytes = GGML_QUANT_SIZES[Q1]
    if width % block_size:
        raise ValueError(f"The table width {width} is incompatible with Q1_0")
    if original.endianess != GGUFEndian.LITTLE or source.endianess != GGUFEndian.LITTLE:
        raise ValueError("The n-gram repacker requires little-endian GGUF files")

    packed_file = output.with_suffix(".q1-buffer")
    try:
        packed = np.memmap(packed_file, dtype=np.uint8, mode="w+", shape=(rows, width // block_size * block_bytes))
        for offset in range(0, rows, ROWS_PER_CHUNK):
            selection = slice(offset, offset + ROWS_PER_CHUNK)
            packed[selection] = quantize(dequantize(source_table.data[selection], BF16), Q1)
        packed.flush()

        candidate = write_repacked(
            original, {PLE_TENSOR: (packed, Q1)}, output, "Qwen4-35B-A3B AtomicChat IQ2 with Q1_0 n-gram table"
        )
    finally:
        packed_file.unlink(missing_ok=True)

    output_tensors = {tensor.name: tensor for tensor in candidate.tensors}
    original_digest = weights_digest(original, {PLE_TENSOR})
    if weights_digest(candidate, {PLE_TENSOR}) != original_digest:
        raise ValueError("A non-table tensor changed during repacking")

    return {
        "base_bytes": model.stat().st_size,
        "candidate_bytes": output.stat().st_size,
        "table_bytes_before": old_table.n_bytes,
        "table_bytes_after": output_tensors[PLE_TENSOR].n_bytes,
        "table_source_type": BF16.name,
        "table_type_before": old_table.tensor_type.name,
        "table_type_after": Q1.name,
        "non_table_weights_sha256": original_digest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("bf16_engram", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(repack(args.base, args.bf16_engram, args.output)) + "\n")


if __name__ == "__main__":
    main()
