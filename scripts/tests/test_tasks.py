# SPDX-License-Identifier: BSD-3-Clause
"""The commands of the cijoe tasks. cijoe puts the variables of a run's
environment in front of each command, as scripts/cijoe_job.py sets them, so a
command that begins with a word like "if" is a syntax error there, and only
there."""

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KEYWORDS = ("if", "for", "while", "until", "case", "select", "function",
            "time", "!", "{", "(", "[[")


def commands(text):
    """The commands of the run blocks of a task. A command is the lines cijoe
    joins."""
    out, cur, block = [], [], None
    for line in text.splitlines():
        indent = len(line) - len(line.lstrip())
        if re.fullmatch(r"\s+run: \|", line):
            block = indent
            continue
        if block is None or (line.strip() and indent <= block):
            block = None
            continue
        if not line.strip():
            continue
        cur.append(line.strip())
        if not line.rstrip().endswith("\\"):
            out.append("\n".join(cur))
            cur = []
    return out


class Tasks(unittest.TestCase):
    def test_no_command_begins_with_a_shell_keyword(self):
        found = []
        for task in sorted(REPO.glob("tasks/*.yaml")) + sorted(
                REPO.glob("benchmarks/*/*.yaml")):
            cmds = commands(task.read_text())
            self.assertTrue(cmds or "run: |" not in task.read_text(), task)
            found += [f"{task.relative_to(REPO)}: {c.splitlines()[0]}"
                      for c in cmds if c.split()[0] in KEYWORDS]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
