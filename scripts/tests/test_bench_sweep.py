# SPDX-License-Identifier: BSD-3-Clause
"""The read admission knob of the bench: which sweeps turn it off, and that
a leg hands it to filperf and records it."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KNOB = "OPENDS_AISIO_READ_ADMISSION"

# cijoe -m -s -o <output dir> ...: log the leg's directory and its knob
STUB = f"""#!/bin/sh
echo "$4 ${{{KNOB}-unset}}" >> "$STUB_LOG"
"""


class Sweep(unittest.TestCase):
    def legs(self, *args):
        """leg directory -> the knob its cijoe ran with."""
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "cijoe"
            stub.write_text(STUB)
            stub.chmod(0o755)
            log = Path(tmp) / "log"
            env = {k: v for k, v in os.environ.items() if k != KNOB}
            env.update(STUB_LOG=str(log), PATH=f"{tmp}:{env['PATH']}")
            subprocess.run(
                [sys.executable, str(REPO / "scripts/bench/run.py"),
                 "--suite", "opends", *args],
                env=env, check=True, stdout=subprocess.DEVNULL)
            found = {}
            for line in log.read_text().splitlines():
                out, knob = line.split()
                leg = Path(out).name
                if not leg.startswith("_"):
                    found[leg] = knob
            return found

    def test_the_sweep_list_leaves_it_on(self):
        legs = self.legs()
        self.assertTrue(legs)
        self.assertEqual(set(legs.values()), {"1"})
        self.assertFalse([leg for leg in legs if "noadmit" in leg])

    def test_the_full_sweep_runs_every_config_both_ways(self):
        legs = self.legs("--full-sweep")
        off = {leg for leg, knob in legs.items() if knob == "0"}
        on = {leg for leg, knob in legs.items() if knob == "1"}
        self.assertIn("t1_q256", on)
        self.assertEqual(off, {f"{leg}_noadmit" for leg in on})

    def test_the_list_for_an_enterprise_drive_has_it_off_everywhere(self):
        legs = self.legs("--sweep-file",
                         str(REPO / "scripts/bench/enterprise-drive-sweep.toml"))
        self.assertEqual(len(legs), 24)
        self.assertEqual(set(legs.values()), {"0"})

    def test_the_flag_sweeps_it(self):
        self.assertEqual(self.legs("--read-admission", "0,1"),
                         {"t1_q256_noadmit": "0", "t1_q256": "1"})


class State:
    def output(self):
        return "  MiB/s: 100.0\n"


class Cijoe:
    def __init__(self, out):
        self.output_path = out
        self.cmd = None

    def getconf(self, key, default=None):
        return {"test.repo_path": "/repo",
                "test.mount_point": "/mnt"}.get(key, default)

    def run(self, cmd):
        self.cmd = cmd
        return 0, State()


class Leg(unittest.TestCase):
    def run_leg(self, knob):
        spec = importlib.util.spec_from_file_location(
            "bench_run", REPO / "cijoe-scripts/bench_run.py")
        bench_run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench_run)
        os.environ.pop(KNOB, None)
        if knob is not None:
            os.environ[KNOB] = knob
        self.addCleanup(os.environ.pop, KNOB, None)
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = Path(tmp) / "artifacts"
            artifacts.mkdir()
            (artifacts / "meta.json").write_text(
                json.dumps({"timestamp": "t", "hostname": "h"}))
            cijoe = Cijoe(tmp)
            args = Namespace(backend="opends", data_dir="tiktokish", batches=1,
                             batch_size=1, mode="stream", mnt=None)
            self.assertEqual(bench_run.main(args, cijoe), 0)
            record = json.loads((artifacts / "history.jsonl").read_text())
            self.recorded = record["config"]
            return cijoe.cmd, record["config"]["read_admission"]

    def test_off_reaches_filperf_and_the_record(self):
        cmd, recorded = self.run_leg("0")
        self.assertIn(f"{KNOB}='0' ", cmd)
        self.assertEqual(recorded, 0)

    def test_on_reaches_filperf_and_the_record(self):
        cmd, recorded = self.run_leg("1")
        self.assertIn(f"{KNOB}='1' ", cmd)
        self.assertEqual(recorded, 1)

    def test_a_batch_size_for_the_dataset_reaches_filperf_and_the_record(self):
        os.environ["OPENDS_BENCH_BATCH_SIZE"] = "imagenetish=9,tiktokish=256"
        self.addCleanup(os.environ.pop, "OPENDS_BENCH_BATCH_SIZE", None)
        cmd, _ = self.run_leg("1")
        self.assertIn("--batches 1 --batch-size 256", cmd)
        self.assertEqual(self.recorded["batch_size"], 256)

    def test_unset_is_left_to_the_driver(self):
        cmd, recorded = self.run_leg(None)
        self.assertNotIn(KNOB, cmd)
        self.assertIsNone(recorded)


if __name__ == "__main__":
    unittest.main()
