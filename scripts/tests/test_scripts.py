# SPDX-License-Identifier: BSD-3-Clause
"""Every Python file of the repository compiles. The hardware jobs run scripts
that no hosted job loads, so a syntax error in one would show only there."""

import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DIRS = ("scripts", "cijoe-scripts", "tasks", "benchmarks", "python", "examples")


class Scripts(unittest.TestCase):
    def test_every_python_file_compiles(self):
        files = sorted(p for d in DIRS for p in (REPO / d).rglob("*.py"))
        self.assertGreater(len(files), 20)
        for path in files:
            with self.subTest(path=path.relative_to(REPO)):
                compile(path.read_text(), str(path), "exec")


if __name__ == "__main__":
    unittest.main()
