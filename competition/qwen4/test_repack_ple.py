import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
    from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType, GGUFWriter, quantize
    from repack_experts import pack_rows, repack_experts
    from repack_ple import PLE_TENSOR, repack
except ImportError as exc:
    raise unittest.SkipTest("Install the pinned GGUF package used by the builder") from exc


def write_fixture(path: Path, table: np.ndarray, dtype: GGMLQuantizationType, with_core: bool) -> None:
    writer = GGUFWriter(path, "qwen4exp")
    writer.add_custom_alignment(64)
    writer.add_name("Small n-gram repacking fixture")
    writer.add_key_value("test.array", ["one", "two"], GGUFValueType.ARRAY, GGUFValueType.STRING)
    if with_core:
        writer.add_tensor("blk.0.ffn_up_exps.weight", np.arange(16, dtype=np.float16).reshape(4, 4))
    writer.add_tensor(PLE_TENSOR, quantize(table, dtype), raw_dtype=dtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


class RepackPleTest(unittest.TestCase):
    def test_repack_replaces_only_the_table(self):
        qtype = GGMLQuantizationType
        table = np.arange(-256, 256, dtype=np.float32).reshape(4, 128) / 256
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            base, bf16, candidate = root / "base.gguf", root / "bf16.gguf", root / "candidate.gguf"
            write_fixture(base, table, qtype.Q2_0, with_core=True)
            write_fixture(bf16, table, qtype.BF16, with_core=False)
            real_alignment = GGUFWriter.add_custom_alignment
            with patch.object(GGUFWriter, "add_custom_alignment", autospec=True, side_effect=real_alignment) as align:
                report = repack(base, bf16, candidate)
            padding = align.call_args.args[1]
            self.assertEqual(GGUFWriter.ggml_pad(4_335_211_105, padding), 4_335_211_136)

            reader = GGUFReader(candidate)
            self.assertEqual(reader.alignment, 64)
            self.assertEqual(reader.fields["test.array"].contents(), ["one", "two"])
            self.assertEqual(report["table_bytes_before"], 144)
            self.assertEqual(report["table_bytes_after"], 72)
            np.testing.assert_array_equal(reader.tensors[0].data, GGUFReader(base).tensors[0].data)
            np.testing.assert_array_equal(reader.tensors[1].data, quantize(table, qtype.Q1_0))

    def test_ternary_pack_uses_native_q2_0_shape(self):
        qtype = GGMLQuantizationType
        table = np.tile(np.array([-1, 0, 1, 0], dtype=np.float32), (4, 32))
        np.testing.assert_array_equal(pack_rows(table, qtype.Q2_0), quantize(table, qtype.Q2_0))

    def test_expert_promotion_and_compression_respect_size_caps(self):
        qtype = GGMLQuantizationType
        weights = np.tile(np.linspace(-1, 1, 128, dtype=np.float32), (256, 1))
        name = "blk.0.ffn_down_exps.weight"
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            source = root / "weights.gguf"
            for path, encoding in [(source, qtype.BF16), (root / "q1.gguf", qtype.Q1_0)]:
                writer = GGUFWriter(path, "qwen4exp")
                writer.add_tensor(name, quantize(weights, encoding), raw_dtype=encoding)
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()
            smaller = repack_experts(source, [source], root / "small.gguf", 20_000)
            larger = repack_experts(root / "q1.gguf", [source], root / "larger.gguf", 26_000)
            self.assertLessEqual(smaller["candidate_bytes"], 20_000)
            self.assertEqual(smaller["quant_types"], {"Q2_0": 1})
            self.assertLessEqual(larger["candidate_bytes"], 26_000)
            self.assertEqual(larger["quant_types"], {"Q4_0": 1})
