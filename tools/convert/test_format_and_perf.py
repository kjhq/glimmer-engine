"""Unit tests for gguf_writer.py, model_file.py's append and undo, and the BF16 decoder's every pattern."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import model_sections as S  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import HEADER_BYTES, ModelFile, ModelWriter, append_section, undo_append  # noqa: E402


class GgufWriterUtf8Test(unittest.TestCase):
    def test_utf8_keys_and_tensor_names_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "utf8.gguf"
            w = GGUFWriter()
            w.add("general.architecture", "museglimmer")
            w.add("custom.clé_日本語", "valeur_αβγ")
            arr = np.arange(8, dtype=np.float32)
            w.add_f32("blk.0.tenseur_λ.weight", arr)
            w.write(p)

            g = GGUFFile(p)
            self.assertEqual(g.metadata["custom.clé_日本語"], "valeur_αβγ")
            self.assertEqual([t.name for t in g.tensors], ["blk.0.tenseur_λ.weight"])
            with p.open("rb") as f:
                f.seek(g.data_start + g.tensors[0].offset)
                got = np.frombuffer(f.read(arr.nbytes), dtype="<f4")
            np.testing.assert_array_equal(got, arr)


class ModelFileAppendUndoTest(unittest.TestCase):
    def _make_pack(self, path: Path, payload: bytes, meta: bytes) -> None:
        w = ModelWriter(str(path))
        w.add_bytes("dense", payload)
        w.add_bytes("meta", meta)
        w.close()

    def test_append_mid_copy_failure_truncates_and_stays_appendable(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            pack = t / "model.basalt"
            self._make_pack(pack, b"A" * 1024, b'{"v":1}')
            before = pack.read_bytes()
            src = t / "extra.bin"
            src.write_bytes(b"X" * 4096)

            real_open = open

            class FailingReader:
                def __init__(self, f):
                    self._f = f
                    self._calls = 0

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    self._f.close()

                def read(self, n=-1):
                    self._calls += 1
                    if self._calls == 1:
                        return self._f.read(512)
                    raise OSError("simulated disk read error")

            def patched_open(p, mode="r", *a, **kw):
                f = real_open(p, mode, *a, **kw)
                if str(p) == str(src) and "rb" in mode:
                    return FailingReader(f)
                return f

            with mock.patch("builtins.open", side_effect=patched_open):
                with self.assertRaises(OSError):
                    append_section(str(pack), "extra", str(src), b'{"v":2}', str(t / "undo1"))

            # File must be truncated back to its original size and remain valid and appendable.
            self.assertEqual(pack.read_bytes(), before)
            append_section(str(pack), "extra", str(src), b'{"v":2}', str(t / "undo2"))
            m = ModelFile(str(pack))
            self.assertTrue(m.verify("extra"))
            self.assertEqual(m.read("extra"), src.read_bytes())

    def test_undo_append_refuses_wrong_pack_and_corrupt_undo_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            pack_a = t / "a.basalt"
            pack_b = t / "b.basalt"
            self._make_pack(pack_a, b"A" * 1024, b'{"id":"a"}')
            self._make_pack(pack_b, b"B" * 1024, b'{"id":"b"}')
            before_a = pack_a.read_bytes()
            before_b = pack_b.read_bytes()
            src = t / "extra.bin"
            src.write_bytes(b"E" * 512)

            undo = t / "undo"
            append_section(str(pack_a), "extra", str(src), b'{"id":"a2"}', str(undo))

            # Wrong target file must be rejected without modifying pack_b.
            with self.assertRaisesRegex(ValueError, "does not match"):
                undo_append(str(pack_b), str(undo))
            self.assertEqual(pack_b.read_bytes(), before_b)

            # Corrupt meta.bin must be rejected without modifying pack_a.
            after_a = pack_a.read_bytes()
            saved_meta = (undo / "meta.bin").read_bytes()
            (undo / "meta.bin").write_bytes(b"X" * len(saved_meta))
            with self.assertRaisesRegex(ValueError, "meta.bin"):
                undo_append(str(pack_a), str(undo))
            self.assertEqual(pack_a.read_bytes(), after_a)
            (undo / "meta.bin").write_bytes(saved_meta)

            # Truncated header.bin must be rejected without modifying pack_a.
            saved_head = (undo / "header.bin").read_bytes()
            (undo / "header.bin").write_bytes(saved_head[:100])
            with self.assertRaises(ValueError):
                undo_append(str(pack_a), str(undo))
            self.assertEqual(pack_a.read_bytes(), after_a)
            (undo / "header.bin").write_bytes(saved_head)

            # Valid rollback restores pack_a bit for bit.
            self.assertEqual(len(saved_head), HEADER_BYTES)
            undo_append(str(pack_a), str(undo))
            self.assertEqual(pack_a.read_bytes(), before_a)


class Bf16Test(unittest.TestCase):
    def test_bf16_to_f32_bit_exact_all_patterns(self):
        all16 = np.arange(65536, dtype=np.uint16)
        tiled = np.tile(all16, 4)
        cases = [
            all16,
            tiled,
            tiled.reshape(256, 1024),
            tiled.reshape(262144, 1),
            tiled.reshape(8, 64, 512),
            tiled.reshape(256, 1024).T,
            np.tile(all16, 8).reshape(512, 1024)[::2, ::2],
            tiled.astype(">u2"),
            np.empty(0, dtype=np.uint16),
            np.empty((4, 0), dtype=np.uint16),
            np.array(0x3F80, dtype=np.uint16),
            np.uint16(0xBF80),
        ]
        for arr in cases:
            want = (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
            got = S._bf16_to_f32(arr)
            self.assertEqual(got.shape, want.shape)
            self.assertEqual(got.dtype, np.float32)
            np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))


if __name__ == "__main__":
    unittest.main()
