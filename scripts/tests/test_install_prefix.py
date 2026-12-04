# SPDX-License-Identifier: BSD-3-Clause
"""install_prefix.sh on a login that has no CUDA toolkit on its PATH. A
directory stands in for /usr/local/cuda."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


class Nvcc(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        text = (REPO / "tasks/steps/install_prefix.sh").read_text()
        (self.tmp / "install_prefix.sh").write_text(
            text.replace("/usr/local/cuda", str(self.tmp / "cuda")))

    def toolkit(self, at):
        (self.tmp / at).mkdir(parents=True)
        (self.tmp / at / "nvcc").write_text("#!/bin/sh\n")
        (self.tmp / at / "nvcc").chmod(0o755)

    def nvcc(self, path):
        """Where a step finds nvcc after it sourced the file, with this PATH."""
        r = subprocess.run(
            [shutil.which("bash"), "-c", '. "$0" /opt/prefix && command -v nvcc',
             self.tmp / "install_prefix.sh"],
            env={"PATH": path}, capture_output=True, text=True,
            # a bash that finds a socket there reads the login's files, PATH and all
            stdin=subprocess.DEVNULL)
        return r.stdout.strip()

    # a PATH without the machine's own directories: it may have a toolkit there

    def test_the_toolkit_of_the_machine_when_the_login_has_none(self):
        self.toolkit("cuda/bin")
        self.assertEqual(self.nvcc(f"{self.tmp}/empty"), str(self.tmp / "cuda/bin/nvcc"))

    def test_the_login_s_own_toolkit_stays_first(self):
        self.toolkit("cuda/bin")
        self.toolkit("own")
        self.assertEqual(self.nvcc(f"{self.tmp}/own"), str(self.tmp / "own/nvcc"))

    def test_a_machine_without_a_toolkit(self):
        self.assertEqual(self.nvcc(f"{self.tmp}/empty"), "")


if __name__ == "__main__":
    unittest.main()
