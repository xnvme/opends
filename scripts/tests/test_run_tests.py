# SPDX-License-Identifier: BSD-3-Clause
"""The steps run_tests.py hands to cijoe for a selection of tests."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# cijoe -m -s -o <output dir> -c <config> -c <config> -c <config> <task> <step>...
STUB = """#!/bin/sh
shift 11
echo "steps $*" >> "$STUB_LOG"
"""


class Selection(unittest.TestCase):
    def steps(self, *args):
        """The status of run_tests.py and the steps cijoe got, None when cijoe
        did not run."""
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "cijoe"
            stub.write_text(STUB)
            stub.chmod(0o755)
            log = Path(tmp) / "log"
            env = {**os.environ, "STUB_LOG": str(log),
                   "PATH": f"{tmp}:{os.environ['PATH']}"}
            p = subprocess.run(
                [sys.executable, str(REPO / "scripts/run_tests.py"), *args],
                env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return p.returncode, log.read_text().split()[1:] if log.exists() else None

    def test_no_selection_runs_every_step(self):
        self.assertEqual(self.steps(), (0, []))

    def test_a_selection_that_matches_no_test_runs_nothing(self):
        self.assertEqual(self.steps("--backend", "ref", "--test", "multi_device"),
                         (1, None))


if __name__ == "__main__":
    unittest.main()
