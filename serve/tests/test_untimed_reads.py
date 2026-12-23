"""A read of the engine's READY line that never returns would hold the request turn for good. It has a timeout; a
process that stays silent is ended and the read raises."""
from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import process
from serve.engine.errors import EngineStartError
from serve.engine.process import ProcessEngine


class UntimedReads(unittest.TestCase):
    def test_engine_that_never_says_ready_is_ended(self):
        fake = "import time\nprint('INFO engine=0.0.0', flush=True)\ntime.sleep(600)\n"
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "fake_engine.py"
            script.write_text(fake, encoding="utf-8")
            real = process.subprocess.Popen
            procs = []

            def popen(cmd, **kw):
                procs.append(real([sys.executable, str(script), *cmd[1:]], **kw))
                return procs[-1]
            with mock.patch.object(process.subprocess, "Popen", popen), \
                    mock.patch.object(process, "ENGINE_READY_S", 1.0):
                t0 = time.monotonic()
                with self.assertRaises(EngineStartError) as cm:
                    ProcessEngine("basalt", [])
            self.assertLess(time.monotonic() - t0, 30)
            self.assertIn("did not report READY within 1 s", str(cm.exception))
            procs[0].wait(10)                                   # killed, not left running
            self.assertIsNotNone(procs[0].poll())


if __name__ == "__main__":
    unittest.main()
