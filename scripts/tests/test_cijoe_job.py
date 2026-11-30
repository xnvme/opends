# SPDX-License-Identifier: BSD-3-Clause
"""cijoe_job.py against stub commands: the steps it takes from the workflow,
that the stack comes down when a step fails or the run is interrupted, that
it notices what a job leaves on the machine, and that it puts the machine
back only when the stack is down and the drive is on its driver."""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import cijoe_job

# Logs its name; fails, hangs, litters, leaves a stack up, leaves the drive on
# another driver or takes the machine off the network when the environment
# names it. A litter is a file, a new log of the stack, a loaded module and the
# datasets unmounted. A rename gives two drives each other's kernel names. cijoe
# is named by its output directory, which tells the check from the teardown.
STUB = """#!/bin/sh
key=$(basename "$0")
[ "$key" = cijoe ] && key=$4
echo "$key" >> "$STUB_LOG"
[ "$key" = cijoe-output-check ] && cat configs/transport.toml > "$STUB_LOG.transport"
[ "$key" = cijoe-output-check ] && cat configs/test.toml > "$STUB_LOG.test"
[ "$key" = run_tests.py ] && printf '%s\\n' "$@" > "$STUB_LOG.args"
[ "$STUB_HANG" = "$key" ] && sleep 60
if [ "$STUB_LITTER" = "$key" ]; then
	touch "$OPENDS_SYSROOT/etc/leftover"
	echo new > "$OPENDS_SYSROOT/run/homi/homi.log"
	echo "vfio_pci 1 0 - Live 0x0" >> "$OPENDS_SYSROOT/proc/modules"
	echo "/mnt/other /dev/sdb1" > "$OPENDS_SYSROOT/mounts"
fi
if [ "$STUB_RENAME" = "$key" ]; then
	b=$OPENDS_SYSROOT/sys/block
	mv "$b/nvme0n1" "$b/tmp" && mv "$b/nvme1n1" "$b/nvme0n1" && mv "$b/tmp" "$b/nvme1n1"
fi
[ "$STUB_STACK" = "$key" ] && echo "4711 xnvme-homi" > "$OPENDS_SYSROOT/stack"
[ "$STUB_MOVE" = "$key" ] && ln -sfn ../drivers/uio_pci_generic "$OPENDS_SYSROOT/$DRIVE/driver"
[ "$STUB_OFFLINE" = "$key" ] && touch "$OPENDS_SYSROOT/offline"
[ "$STUB_FAIL" = "$key" ] && exit 3
exit 0
"""
STUBS = ("tree/scripts/rsync.py", "tree/scripts/setup_deps.py",
         "tree/scripts/build.py", "tree/scripts/run_tests.py",
         "tree/scripts/bench/run.py", "tree/scripts/bench/report.py",
         "tree/scripts/bench/results.py", "bin/cijoe")
# What the state check asks the machine and does to it as root
ROOT_STUBS = {
    "findmnt": '#!/bin/sh\ncat "$OPENDS_SYSROOT/mounts"\n',
    "pgrep": '#!/bin/sh\ncat "$OPENDS_SYSROOT/stack" 2> /dev/null\n',
    "rmmod": '#!/bin/sh\necho "rmmod $*" >> "$STUB_LOG.root"\n',
    "mount": '#!/bin/sh\necho "mount $*" >> "$STUB_LOG.root"\n',
}
# ssh [-o <option>]... <host> <command>...: the machine is this one
SSH = """#!/bin/sh
[ ! -e "$OPENDS_SYSROOT/offline" ] || exit 255
while [ "$1" = -o ]; do shift 2; done
shift
exec sh -c "$*"
"""
DRIVE = "sys/bus/pci/devices/0000:00:00.0"
SECOND = "sys/bus/pci/devices/0000:00:01.0"
TRANSPORT = """[cijoe.workflow]
fail_fast = true

[cijoe.transport.ssh]
hostname = "localhost"
username = "root"
key_filename = "/nonexistent"
"""
TEST = """[test]
nvme_bdf = "0000:00:00.0"
mount_point = "/mnt/datasets"
"""
ALL = ["rsync.py", "cijoe-output-check", "setup_deps.py", "build.py", "run.py",
       "report.py", "results.py", "cijoe-output-teardown"]


class Workflow(unittest.TestCase):
    def test_the_steps_of_a_job_are_the_workflow_s(self):
        cijoe = ("cijoe -m -s -o cijoe-output-%s -c configs/transport.toml "
                 "-c configs/deps.toml -c configs/test.toml ")
        self.assertEqual(cijoe_job.steps(cijoe_job.jobs()["bench"]), [
            (None, 'cp "${OPENDS_CI_CONFIG_DIR:-$HOME/.config/opends-ci}"'
                   "/{test,transport}.toml configs/", None),
            (None, "scripts/rsync.py", None),
            ("check", cijoe % "check" + "tasks/test.yaml check_stack_down", None),
            (None, "scripts/setup_deps.py", None),
            (None, "scripts/build.py", None),
            (None, "scripts/bench/run.py --suite opends --workers-per-drive 1", None),
            (None, "scripts/bench/report.py", None),
            (None, "scripts/bench/results.py", None),
            (None, cijoe % "teardown" + "tasks/bench_opends.yaml homi_stack_down "
                   "cpu_governor_restore", "check"),
        ])

    def test_a_job_without_a_report_has_no_report_steps(self):
        cmds = [cmd for _, cmd, _ in cijoe_job.steps(cijoe_job.jobs()["test-full"])]
        self.assertIn("scripts/run_tests.py", cmds)
        self.assertNotIn("scripts/bench/results.py", cmds)

    def test_every_path_of_a_job_is_in_the_run_directory(self):
        doc = tomllib.loads(cijoe_job.test_toml(
            {"nvme_bdf": "0000:01:00.0", "mount_point": "/mnt"}, "/run-dir"))
        paths = [v for table in doc.values() for k, v in table.items()
                 if k not in ("nvme_bdf", "mount_point")]
        self.assertEqual(len(paths), 6)
        self.assertEqual([p for p in paths if not p.startswith("/run-dir/")], [])

    def test_the_models_a_job_names(self):
        named = [m["name"] for m, _ in cijoe_job.models(
            cijoe_job.jobs()["bench-model-load-llama-cpp"])]
        self.assertEqual(named, ["Qwen3-14B-Q6_K.gguf"])
        self.assertEqual(list(cijoe_job.models(cijoe_job.jobs()["bench"])), [])


class Run(unittest.TestCase):
    def setUp(self):
        self.base = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.base)
        self.tree = self.base / "tree"
        for f in ("scripts/cijoe_job.py", "scripts/host_check.py",
                  "scripts/host_state.py", "scripts/_helpers.py",
                  ".github/workflows/ci.yml",
                  ".github/workflows/run-on-nvme-cuda.yml"):
            (self.tree / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / f, self.tree / f)
        for f in STUBS:
            (self.base / f).parent.mkdir(parents=True, exist_ok=True)
            (self.base / f).write_text(STUB)
            (self.base / f).chmod(0o755)
        for name, text in {"ssh": SSH, **ROOT_STUBS}.items():
            (self.base / "bin" / name).write_text(text)
            (self.base / "bin" / name).chmod(0o755)
        (self.tree / "configs").mkdir()
        (self.base / "pairs/box").mkdir(parents=True)
        (self.base / "pairs/box/test.toml").write_text(TEST)
        (self.base / "pairs/box/transport.toml").write_text(TRANSPORT)
        self.log = self.base / "log"
        self.log.touch()
        self.sysroot = self.base / "sysroot"
        for d in ("proc", "etc", "tmp", "run/homi", DRIVE):
            (self.sysroot / d).mkdir(parents=True)
        (self.sysroot / DRIVE / "driver").symlink_to("../drivers/nvme")
        (self.sysroot / "proc/modules").write_text("nvme 1 0 - Live 0x0\n")
        (self.sysroot / "run/homi/homi.log").write_text("old\n")
        (self.sysroot / "mounts").write_text(
            "/mnt/datasets /dev/nvme0n1\n/mnt/other /dev/sdb1\n/mnt/gone /dev/sdc1\n")
        self.run_dir = self.sysroot / "tmp/opends-run"

    def start(self, *args, **stub):
        env = {**os.environ, "STUB_LOG": str(self.log), "HOME": str(self.base),
               "OPENDS_SYSROOT": str(self.sysroot), "DRIVE": DRIVE,
               "OPENDS_CI_CONFIG_DIR": str(self.base / "pairs"),
               "PATH": f"{self.base / 'bin'}:{os.environ['PATH']}", **stub}
        p = subprocess.Popen(
            [sys.executable, str(self.tree / "scripts/cijoe_job.py"),
             "--no-host-check", "box", *args],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.addCleanup(p.stdout.close)
        return p

    def ran(self):
        return self.log.read_text().split()

    def as_root(self):
        f = Path(f"{self.log}.root")
        return f.read_text().splitlines() if f.exists() else []

    def not_as_found(self):
        return (next((self.base / "opends-runs/box").iterdir())
                / "not-as-found.txt").read_text().splitlines()

    def test_every_step_in_order_and_nothing_left(self):
        p = self.start("bench")
        out = p.communicate()[0]
        self.assertEqual(p.returncode, 0)
        self.assertEqual(self.ran(), ALL)
        self.assertIn("OK: the target is as it was before the job", out)
        self.assertEqual(len(list((self.base / "opends-runs/box").iterdir())), 1)
        self.assertEqual(list((self.tree / "configs").iterdir()), [])
        used = tomllib.loads(Path(f"{self.log}.transport").read_text())
        self.assertEqual(used["cijoe"]["run"]["env"], {
            "CCACHE_DISABLE": "1", "TMPDIR": f"{self.sysroot}/tmp/opends-run/tmp"})
        self.assertFalse(self.run_dir.exists())
        self.assertEqual(self.as_root(), [])

    def test_a_failed_step_ends_the_job_and_the_stack_comes_down(self):
        self.assertEqual(self.start("bench", STUB_FAIL="build.py").wait(), 1)
        self.assertEqual(self.ran(), ALL[:4] + ALL[-1:])

    def test_no_teardown_when_the_stack_check_fails(self):
        self.assertEqual(
            self.start("bench", STUB_FAIL="cijoe-output-check").wait(), 1)
        self.assertEqual(self.ran(), ALL[:2])

    def test_nothing_is_undone_for_a_job_that_did_not_get_to_the_stack(self):
        # what is there is another stack's, or what somebody did meanwhile
        self.assertEqual(self.start("bench", STUB_FAIL="cijoe-output-check",
                                    STUB_LITTER="cijoe-output-check").wait(), 1)
        self.assertEqual((self.sysroot / "run/homi/homi.log").read_text(), "new\n")
        self.assertEqual(self.as_root(), [])
        self.assertFalse(self.run_dir.exists())

    def test_a_failed_teardown_step_fails_the_job_and_the_machine_is_put_back(self):
        # the stack is down and the drive is in place: another step of it failed
        self.assertEqual(self.start("bench", STUB_LITTER="run.py",
                                    STUB_FAIL="cijoe-output-teardown").wait(), 1)
        self.assertEqual((self.sysroot / "run/homi/homi.log").read_text(), "old\n")
        self.assertFalse(self.run_dir.exists())

    def left_alone(self):
        """Nothing was undone, and what the stack's own steps need is there."""
        self.assertTrue((self.run_dir / "state").is_dir())
        self.assertEqual((self.sysroot / "run/homi/homi.log").read_text(), "new\n")
        self.assertEqual(self.as_root(), [])
        self.assertIn(f"kept: {self.run_dir}", self.not_as_found())
        self.assertEqual(list((self.tree / "configs").iterdir()), [])

    def test_a_stack_that_is_up_after_its_teardown_is_left_alone(self):
        self.assertEqual(self.start("bench", STUB_LITTER="run.py",
                                    STUB_STACK="run.py").wait(), 1)
        self.left_alone()

    def test_a_drive_that_is_not_back_on_its_driver_is_left_alone(self):
        self.assertEqual(self.start("bench", STUB_LITTER="run.py",
                                    STUB_MOVE="run.py").wait(), 1)
        self.left_alone()

    def more_drives(self, driver="vfio-pci"):
        (self.base / "pairs/box/test.toml").write_text(
            TEST + 'more_nvme_bdfs = "0000:00:01.0"\nmore_mount_points = "/mnt/more"\n')
        (self.sysroot / SECOND).mkdir(parents=True)
        (self.sysroot / SECOND / "driver").symlink_to(f"../drivers/{driver}")

    def named(self, drive, name):
        """The kernel has the namespace of a drive under a name."""
        (self.sysroot / drive / "nvme").mkdir()
        (self.sysroot / "sys/block" / name).mkdir(parents=True)
        (self.sysroot / "sys/block" / name / "device").symlink_to(
            self.sysroot / drive / "nvme")

    def test_more_drives_of_the_pair_reach_the_job(self):
        self.more_drives()
        self.assertEqual(self.start("bench").wait(), 0)
        used = tomllib.loads(Path(f"{self.log}.test").read_text())["test"]
        self.assertEqual((used["more_nvme_bdfs"], used["more_mount_points"]),
                         ("0000:00:01.0", "/mnt/more"))

    def test_the_datasets_of_every_drive_are_mounted_again(self):
        self.more_drives()
        with open(self.sysroot / "mounts", "a") as f:
            f.write("/mnt/more /dev/nvme1n1\n")
        self.assertEqual(self.start("bench", STUB_LITTER="run.py").wait(), 3)
        self.assertEqual(self.as_root(), ["rmmod vfio_pci",
                                          "mount /dev/nvme0n1 /mnt/datasets",
                                          "mount /dev/nvme1n1 /mnt/more"])

    def test_drives_that_come_back_with_each_other_s_names(self):
        self.more_drives("nvme")
        self.named(DRIVE, "nvme1n1")
        self.named(SECOND, "nvme0n1")
        (self.sysroot / "mounts").write_text(
            "/mnt/datasets /dev/nvme1n1\n/mnt/more /dev/nvme0n1\n/mnt/other /dev/sdb1\n")
        self.assertEqual(self.start("bench", STUB_LITTER="run.py",
                                    STUB_RENAME="run.py").wait(), 3)
        self.assertEqual(self.as_root(), ["rmmod vfio_pci",
                                          "mount /dev/nvme0n1 /mnt/datasets",
                                          "mount /dev/nvme1n1 /mnt/more"])

    def test_another_drive_that_is_not_back_on_its_driver_is_left_alone(self):
        self.more_drives()
        self.assertEqual(self.start("bench", STUB_LITTER="run.py",
                                    STUB_MOVE="run.py", DRIVE=SECOND).wait(), 1)
        self.left_alone()

    def test_a_machine_that_does_not_answer_at_the_end_is_named(self):
        self.assertEqual(self.start("bench", STUB_LITTER="run.py",
                                    STUB_OFFLINE="cijoe-output-teardown").wait(), 1)
        self.left_alone()

    def test_a_process_from_before_the_job_is_not_the_job_s_stack(self):
        (self.sysroot / "stack").write_text("17 xal-server\n")
        self.assertEqual(self.start("bench").wait(), 0)
        self.assertFalse(self.run_dir.exists())

    def test_a_transport_that_lets_cijoe_run_on_after_a_failed_step(self):
        (self.base / "pairs/box/transport.toml").write_text(
            TRANSPORT.replace("fail_fast = true", "fail_fast = false"))
        self.assertEqual(self.start("bench").wait(), 1)
        self.assertEqual(self.ran(), [])

    def test_a_run_directory_that_is_there_stops_the_job(self):
        (self.run_dir / "state").mkdir(parents=True)
        (self.run_dir / "state/theirs").touch()
        self.assertEqual(self.start("bench").wait(), 1)
        self.assertEqual(self.ran(), [])
        self.assertTrue((self.run_dir / "state/theirs").exists())

    def test_an_interrupted_job_brings_the_stack_down(self):
        p = self.start("bench", STUB_HANG="run.py")
        for _ in range(100):
            if "run.py" in self.ran():
                break
            time.sleep(0.1)
        p.send_signal(signal.SIGTERM)
        self.assertEqual(p.wait(timeout=20), 1)
        self.assertEqual(self.ran(), ALL[:5] + ALL[-1:])

    def test_a_job_that_leaves_something_on_the_machine_fails(self):
        p = self.start("bench", STUB_LITTER="run.py")
        out = p.communicate()[0]
        self.assertEqual(p.returncode, 3)
        self.assertIn(f"new: {self.sysroot}/etc/leftover", out)
        self.assertIn(f"new: {self.sysroot}/etc/leftover", self.not_as_found())
        self.assertEqual((self.sysroot / "run/homi/homi.log").read_text(), "old\n")
        # the module it loaded goes, and of the mounts only the datasets come back
        self.assertEqual(self.as_root(), ["rmmod vfio_pci",
                                          "mount /dev/nvme0n1 /mnt/datasets"])
        self.assertFalse(self.run_dir.exists())

    def test_another_command_in_place_of_the_job_s(self):
        self.assertEqual(self.start("bench", "scripts/run_tests.py").wait(), 0)
        self.assertEqual(self.ran(), ALL[:4] + ["run_tests.py"] + ALL[5:])

    def test_a_command_keeps_its_words(self):
        self.assertEqual(
            self.start("bench", "scripts/run_tests.py", "--only", "a b").wait(), 0)
        self.assertEqual(Path(f"{self.log}.args").read_text(), "--only\na b\n")

    def test_one_argument_is_a_command_line(self):
        self.assertEqual(
            self.start("bench", "scripts/run_tests.py --only 'a b'").wait(), 0)
        self.assertEqual(Path(f"{self.log}.args").read_text(), "--only\na b\n")

    def test_output_of_an_earlier_run_is_in_the_way(self):
        (self.tree / "cijoe-output-bench").mkdir()
        self.assertEqual(self.start("bench").wait(), 1)
        self.assertEqual(self.ran(), [])


if __name__ == "__main__":
    unittest.main()
