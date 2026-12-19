"""tools/qwen4/test_qwen4_split_gguf_min.py - the dependency-free splitter writes what the real one writes.

    python tools/test_qwen4_split_gguf_min.py [-v]

`qwen4_split_gguf_min.py` parses and writes the GGUF itself, so that a machine holding only the release can
still split the model.  Two independent implementations of the same file format is a way to be wrong twice,
so this runs both on the same synthetic file and compares what each wrote, read back with Strata's reader:
every tensor's name, shape, GGML type and BYTES, and every metadata key's value.  The fused tensors are
the interesting ones - their parts have to be byte-exact slices of the source rows, quantized and not.
"""
from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()

TOOL = "qwen4_split_gguf.py"
MIN_TOOL = "qwen4_split_gguf_min.py"

# state 2 x group 2 -> 4 qk values, value 8 -> qkv 16, gate 8; hc 2, low rank 4.  ne0 32 is one Q8_0 block.
META = {
    "qwen4exp.block_count": 3, "qwen4exp.nextn_predict_layers": 1, "qwen4exp.embedding_length": 16,
    "qwen4exp.ssm.state_size": 2, "qwen4exp.ssm.group_count": 2, "qwen4exp.ssm.inner_size": 8,
    "qwen4exp.hyper_connection.count": 2, "qwen4exp.hyper_connection.low_rank": 4,
}
QKV, GATE = 2 * 2 * 2 + 8, 8


def write_fixture(path: Path) -> None:
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    for key, val in META.items():
        w.add_key_value(key, val, gguf.GGUFValueType.UINT32)
    # per BLOCK, as the published file lists them; the truncation to the trunk has to survive
    w.add_key_value("qwen4exp.attention.compress_ratios", [0, 4, 4], gguf.GGUFValueType.ARRAY,
                    gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.attention.recurrent_layers", [1, 0, 1], gguf.GGUFValueType.ARRAY,
                    gguf.GGUFValueType.UINT32)
    w.add_key_value("split.count", 2, gguf.GGUFValueType.UINT32)
    w.add_key_value("split.no", 0, gguf.GGUFValueType.UINT32)
    # one fused tensor per quantized type the model ships, so the row geometry is exercised: F32 and Q8_0
    w.add_tensor("blk.0.attn_qkv_gate.weight",
                 np.arange(16 * (QKV + GATE), dtype=np.float32).reshape(QKV + GATE, 16), raw_dtype=0)
    w.add_tensor("blk.0.hc_attn_down_inject.weight",
                 np.arange(32 * 6, dtype=np.float32).reshape(6, 32), raw_dtype=8)
    w.add_tensor("blk.1.hc_ffn_down_inject.weight",
                 np.arange(32 * 6, dtype=np.float32).reshape(6, 32), raw_dtype=8)
    w.add_tensor("blk.0.plain.weight", np.arange(48, dtype=np.float32).reshape(3, 16), raw_dtype=0)
    w.add_tensor("blk.2.mtp.weight", np.arange(32, dtype=np.float32).reshape(2, 16), raw_dtype=0)
    w.add_tensor("per_layer_token_embd.weight", np.arange(8, dtype=np.float32).reshape(2, 4), raw_dtype=0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def read_back(path: Path):
    r = gguf.GGUFReader(str(path))
    tensors = {t.name: (tuple(int(d) for d in t.shape), int(t.tensor_type), bytes(t.data)) for t in r.tensors}
    meta = {k: v.contents() for k, v in r.fields.items() if not k.startswith("GGUF.")}
    return tensors, meta


class SameBytes(unittest.TestCase):
    def _compare(self, flags: list[str]) -> None:
        # ignore_cleanup_errors: Windows cannot delete a file while a memory map of it is open
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src, ref, mine = Path(td) / "model.gguf", Path(td) / "ref.gguf", Path(td) / "min.gguf"
            write_fixture(src)
            for tool, out in ((TOOL, ref), (MIN_TOOL, mine)):
                p = subprocess.run([sys.executable, str(HERE / tool), "--gguf", str(src), "--out", str(out)]
                                   + flags, capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, f"{tool}: {p.stderr}")
            rt, rm = read_back(ref), read_back(mine)
            self.assertEqual(set(rt[0]), set(rm[0]), "the tensor sets differ")
            for name in rt[0]:
                if name in rm[0]:
                    self.assertEqual(rt[0][name], rm[0][name], f"{name} differs")
            self.assertEqual(set(rt[1]), set(rm[1]), "the metadata keys differ")
            for key in rt[1]:
                if key in rm[1]:
                    self.assertEqual(rt[1][key], rm[1][key], f"{key} differs")

    def test_keep_mtp(self):
        self._compare(["--keep-mtp"])

    def test_trunk_only(self):
        self._compare([])


if __name__ == "__main__":
    if "-v" in sys.argv:
        sys.argv.remove("-v")
    with contextlib.redirect_stdout(io.StringIO()):
        unittest.main()
