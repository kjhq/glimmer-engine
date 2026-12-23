"""--model FILE.basalt: the config derived from the file, the tokenizer read in memory, the cards, vision."""
import errno
import io
import json
import sys
import threading
import time
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import modelfile
from serve.models import dialect_for
from serve.models.museglimmer import MuseGlimmer
from serve.server import engine_args, gpus_in_play
from model_file import ModelFile, ModelWriter  # noqa: E402

META = {"name": "tiny-basalt",
        "gguf_kv": {"general.sampling.temp": 0.699999988079071, "general.sampling.top_p": 0.8999999761581421,
                    "general.sampling.top_k": 20, "general.sampling.xtc_threshold": 0.1}}
SAMPLING = {"temperature": 0.7, "top_p": 0.9, "top_k": 20}
TOKENIZER = {"vocab.json": b'{"a": 0}', "merges.txt": b"a a", "token_type.json": b"[1]",
             "chat_template.jinja": b"{{ messages }}"}


class Tmp(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.dir = Path(self.td.name)
        patch = mock.patch.object(modelfile, "cache_root", lambda: self.dir / "cache")
        patch.start()
        self.addCleanup(patch.stop)
        self.engine_bin = self.dir / "bin" / "basalt"
        self.engine_bin.parent.mkdir()
        self.engine_bin.write_text("")

    def build(self, vision=False, meta=META):
        path = self.dir / "tiny.basalt"
        if vision:
            meta = {**meta, "gguf_kv": {**meta.get("gguf_kv", {}), "general.architecture": "museglimmer",
                                        MuseGlimmer.vision_layers_key: 27}}
        w = ModelWriter(str(path))
        w.add_bytes("meta", json.dumps(meta).encode())
        for n, b in TOKENIZER.items():
            w.add_bytes("tokenizer/" + n, b)
        w.close()
        return str(path)


class Derivation(Tmp):
    def test_a_pack_of_another_model_is_refused(self):
        path = self.build(meta={"gguf_kv": {"general.architecture": "othermodel"}})
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        with self.assertRaisesRegex(ValueError, "'othermodel': it serves Muse Glimmer only"):
            dialect_for(cfg["arch"])

    def test_config(self):
        path = self.build()
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(cfg["engine_bin"], str(self.engine_bin))
        self.assertEqual(cfg["args"], ["--model", path])
        self.assertEqual(cfg["model_name"], "tiny-basalt")
        self.assertEqual(cfg["sampling"], SAMPLING)
        self.assertTrue(cfg["log"].startswith(str(self.dir / "cache")))
        self.assertNotIn("vision", cfg)
        self.assertEqual(engine_args(cfg), cfg["args"])

    def test_cache_key_is_the_meta_hash(self):
        path = self.build()
        key = ModelFile(path).sections["meta"][2].hex()[:16]
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(Path(cfg["log"]), self.dir / "cache" / key / "engine.log")

    def test_inaccessible_cache_error_names_the_log_and_how_to_fix_it(self):
        path = self.build()
        cache = modelfile.cache_dir(ModelFile(path))
        spec = modelfile.ModelSpec(path)
        for exc in (PermissionError(errno.EACCES, "Permission denied"), PermissionError(errno.EPERM, "Operation not permitted"),
                    OSError(errno.EROFS, "Read-only file system")):
            with self.subTest(errno=exc.errno), mock.patch.object(Path, "mkdir", side_effect=exc):
                with self.assertRaises(type(exc)) as error:
                    modelfile.model_config(spec, str(self.engine_bin))
                self.assertEqual(error.exception.errno, exc.errno)
                self.assertEqual(error.exception.filename, str(cache))
                self.assertIs(error.exception.__cause__, exc)
                for text in (exc.strerror, "engine.log", "write access", "/data"):
                    self.assertIn(text, str(error.exception))

        full = OSError(errno.ENOSPC, "No space left on device")
        with mock.patch.object(Path, "mkdir", side_effect=full), self.assertRaises(OSError) as error:
            modelfile.model_config(spec, str(self.engine_bin))
        self.assertIs(error.exception, full)

    def test_conversation_dir_follows_the_budget(self):
        path = self.build()
        key = ModelFile(path).sections["meta"][2].hex()[:16]
        conv = str(self.dir / "cache" / key / "conversations")

        def args(*words):
            return modelfile.model_config(modelfile.ModelSpec(path, engine_words=tuple(words)), str(self.engine_bin))["args"]
        self.assertEqual(args(), ["--model", path])
        self.assertEqual(args("--conversation-cache-disk-mib", "0"), ["--model", path, "--conversation-cache-disk-mib", "0"])
        self.assertEqual(args("--conversation-cache-dir", "/x"), ["--model", path, "--conversation-cache-dir", "/x"])
        self.assertEqual(args("--conversation-cache-disk-mib", "32768"),
                         ["--model", path, "--conversation-cache-disk-mib", "32768", "--conversation-cache-dir", conv])
        self.assertEqual(args("--conversation-cache-disk-mib", "5", "--conversation-cache-dir", "/x"),
                         ["--model", path, "--conversation-cache-disk-mib", "5", "--conversation-cache-dir", "/x"])

    def test_tokenizer_is_read_from_the_sections_and_nothing_is_written(self):
        path = self.build()
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(cfg["tokenizer"], TOKENIZER)
        self.assertEqual(list(Path(cfg["log"]).parent.iterdir()), [])

    def test_missing_tokenizer_and_bad_file(self):
        w = ModelWriter(str(self.dir / "bare.basalt"))
        w.add_bytes("meta", b"{}")
        w.close()
        with self.assertRaises(ValueError):
            modelfile.model_config(modelfile.ModelSpec(str(self.dir / "bare.basalt")), str(self.engine_bin))
        (self.dir / "junk").write_bytes(b"x" * 5000)
        with self.assertRaises(ValueError):
            modelfile.model_config(modelfile.ModelSpec(str(self.dir / "junk")), str(self.engine_bin))


class EngineWords(Tmp):
    def test_no_gpu_flag_is_added(self):
        # the engine picks each card's role from --gpu, which the server passes after resolving it
        path = self.build()
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(cfg["args"], ["--model", path])
        self.assertEqual(gpus_in_play(cfg, cfg["args"]), [0])

    def test_a_spec_alias_names_the_model(self):
        cfg = modelfile.model_config(modelfile.ModelSpec(self.build(), alias="mine"), str(self.engine_bin))
        self.assertEqual(cfg["model_name"], "mine")

    def test_engine_words_follow_the_model_as_given(self):
        path = self.build()
        args = modelfile.model_config(modelfile.ModelSpec(path, engine_words=tuple(["--spec", "0", "--mtp-max-t", "4", "--peer-exclusive"])), str(self.engine_bin))["args"]
        self.assertEqual(args, ["--model", path, "--spec", "0", "--mtp-max-t", "4", "--peer-exclusive"])
        args = modelfile.model_config(modelfile.ModelSpec(path, engine_words=tuple(["--control-vector-layer-range", "4", "44"])), str(self.engine_bin))["args"]
        self.assertEqual(args, ["--model", path, "--control-vector-layer-range", "4", "44"])

    def test_plain_pack_gives_only_the_model(self):
        path = self.build()
        self.assertEqual(modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))["args"], ["--model", path])

    def test_engine_args_in_an_old_pack_are_ignored(self):
        path = self.build(meta={**META, "engine_args": ["--spec", "7", "--kv", "int8"]})
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(cfg["args"], ["--model", path])
        self.assertEqual(cfg["sampling"], SAMPLING)


class Vision(Tmp):
    def test_off_by_default(self):
        cfg = modelfile.model_config(modelfile.ModelSpec(self.build(vision=True)), str(self.engine_bin))
        self.assertNotIn("vision", cfg)
        self.assertNotIn("--vision", cfg["args"])

    def test_dynamic_has_the_engine_encode(self):
        path = self.build(vision=True)
        cfg = modelfile.model_config(modelfile.ModelSpec(path, vision="dynamic"), str(self.engine_bin))
        self.assertEqual(cfg["vision"]["mode"], "dynamic")
        self.assertEqual(cfg["vision"]["engine_bin"], cfg["engine_bin"])   # EngineVision gates its dir on the engine
        self.assertEqual(cfg["args"], ["--model", path, "--vision"])
        self.assertEqual(list((self.dir / "cache").glob("*/*")), [])

    def test_a_pack_without_an_encoder_rejects_vision(self):
        for meta in (META, {"gguf_kv": {"general.architecture": "museglimmer"}}):
            with self.assertRaisesRegex(ValueError, "no image encoder"):
                modelfile.model_config(modelfile.ModelSpec(self.build(meta=meta), vision="dynamic"), str(self.engine_bin))


class Cli(Tmp):
    def run_main(self, *argv):
        """main() through the registration, with a stand-in listener: the SystemExit of a start that stopped at once,
        else an object whose `code` is the exit code once every model has been checked."""
        import types
        from serve import server
        made = []

        class Spy(server.Registry):
            def __init__(self, *a):
                super().__init__(*a)
                made.append(self)
        real_sleep = time.sleep

        def sleep(seconds):
            if threading.current_thread() is not threading.main_thread():
                return real_sleep(seconds)               # the helper threads' own waits
            reg = made[0]
            first = reg.slots[0].svc
            if reg.done and reg.fatal is None and (first is None or first.boot_error is None):
                raise KeyboardInterrupt
            real_sleep(0.01)
        # port 0: the start's port probe never meets a server already running on the box
        with mock.patch.object(sys, "argv", ["server", "--port", "0", *argv]), mock.patch.object(server, "serve", return_value=mock.MagicMock()), \
                mock.patch.object(server, "signal"), \
                mock.patch.object(server, "Registry", Spy), mock.patch.object(server.time, "sleep", sleep):
            try:
                return types.SimpleNamespace(code=server.main())
            except SystemExit as e:
                return e

    def test_model_needs_an_engine_binary_and_a_valid_gpu(self):
        path = self.build()
        err = io.StringIO()
        with mock.patch("sys.stderr", err):
            e = self.run_main("--model", path)
        self.assertEqual(getattr(e, "code", None), 2)
        self.assertIn("engine binary", err.getvalue())
        err = io.StringIO()
        with mock.patch("sys.stderr", err):
            e = self.run_main("--model", path, "--engine-bin", str(self.engine_bin), "--gpu", "x")
        self.assertEqual(getattr(e, "code", None), 2)

    def test_vision_flags_reach_model_config(self):
        path = self.build(vision=True)
        base = ["--model", path, "--engine-bin", str(self.engine_bin), "--gpu", "0"]
        for flags, want in (([], False), (["--vision", "dynamic"], "dynamic"), (["--vision", "off"], False)):
            with mock.patch.object(modelfile, "model_config", side_effect=ValueError("stop")) as mc, \
                    mock.patch("sys.stderr", io.StringIO()):
                self.run_main(*base, *flags)
            self.assertEqual(mc.call_args.args[0].vision, want, flags)



if __name__ == "__main__":
    unittest.main()
