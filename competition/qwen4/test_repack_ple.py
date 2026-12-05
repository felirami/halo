import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType, GGUFWriter, quantize
    from repack_ple import PLE_TENSOR, repack
except ImportError as exc:
    raise unittest.SkipTest("Install the pinned GGUF package used by the builder") from exc

if not hasattr(GGMLQuantizationType, "Q2_0"):
    raise unittest.SkipTest("This test uses the builder's Q2_0-capable GGUF package")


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
            report = repack(base, bf16, candidate)

            reader = GGUFReader(candidate)
            self.assertEqual(reader.alignment, 64)
            self.assertEqual(reader.fields["test.array"].contents(), ["one", "two"])
            self.assertEqual(report["table_bytes_before"], 144)
            self.assertEqual(report["table_bytes_after"], 72)
            np.testing.assert_array_equal(reader.tensors[0].data, GGUFReader(base).tensors[0].data)
            np.testing.assert_array_equal(reader.tensors[1].data, quantize(table, qtype.Q1_0))
