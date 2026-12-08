# SPDX-License-Identifier: BSD-3-Clause
"""host_check.judge() on the facts of machines that are and are not set up,
and gather() against a stand-in for ssh that runs the command here."""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import host_check

TEST = {"test": {"nvme_bdf": "0000:01:00.0", "mount_point": "/mnt/datasets"},
        "deps": {"install_prefix": "/opt/opends"}}
READY = {
    **{f"tool_{t}": "1" for t in host_check.TOOLS},
    **{f"module_{m}": "1" for m in host_check.MODULES},
    "liburing": "1", "gpus": "1", "drive_class": "0x010802",
    "drive_driver": "nvme", "iommu": "identity", "drive_ns": "/dev/nvme0n1",
    "drive_fs": "xfs", "drive_mounts": "", "hugepages": "1024",
    "hugepage_kb": "2048", "mounted": "0", "stack": "",
}


TWO = {"test": {**TEST["test"], "more_nvme_bdfs": "0000:02:00.0",
                "more_mount_points": "/mnt/more"}, "deps": TEST["deps"]}


def failures(facts, run_cmd="", test=TEST, more=()):
    return [text for level, text in host_check.judge([facts, *more], test, run_cmd)
            if level == "fail"]


class Judge(unittest.TestCase):
    def test_a_machine_that_is_set_up(self):
        self.assertEqual(failures(READY), [])

    def test_a_machine_after_a_boot_with_nothing_prepared(self):
        found = failures({**READY, "drive_driver": "", "hugepages": "0"})
        self.assertEqual(len(found), 2)
        self.assertIn("it is on nothing", found[0])
        self.assertIn("there are 0", found[1])

    def test_a_drive_behind_the_iommu_needs_the_second_module(self):
        behind = {**READY, "iommu": "DMA-FQ", "module_iommu_map_pa": "0"}
        self.assertEqual(len(failures(behind)), 1)
        self.assertIn("iommu_map_pa", failures(behind)[0])
        self.assertEqual(failures({**READY, "module_iommu_map_pa": "0"}), [])
        self.assertEqual(failures({**READY, "module_vfio-pci": "0"}), [])

    def test_a_drive_that_userspace_has_already(self):
        found = host_check.judge(
            [{**READY, "drive_driver": "vfio-pci", "iommu": "DMA-FQ", "drive_ns": "",
              "drive_fs": ""}], TEST)
        self.assertEqual([text for level, text in found if level == "fail"], [])
        self.assertIn(("warn", "the file system of 0000:01:00.0 is not checked: "
                               "the drive is on vfio-pci"), found)
        self.assertIn(("warn", "0000:01:00.0 stays on vfio-pci: a step that needs "
                               "the kernel driver stops there"), found)

    def test_the_boot_disk_is_refused(self):
        found = failures({**READY, "drive_mounts": "/ /boot"})
        self.assertEqual(len(found), 1)
        self.assertIn("it is on /, /boot", found[0])

    def test_every_drive_of_the_config_is_checked(self):
        second = {**READY, "drive_ns": "/dev/nvme1n1"}
        self.assertEqual(failures(READY, test=TWO, more=[second]), [])
        found = failures(READY, test=TWO, more=[{**second, "drive_mounts": "/ /boot"}])
        self.assertEqual(len(found), 1)
        self.assertIn("/dev/nvme1n1 is mounted nowhere but /mnt/more (it is on /, /boot)",
                      found[0])
        found = failures(READY, test=TWO, more=[{**second, "drive_class": "0x020000"}])
        self.assertEqual(found, ["0000:02:00.0 is an NVMe function"])

    def test_a_drive_without_a_mount_point_is_refused(self):
        test = {"test": {**TWO["test"], "more_nvme_bdfs": "0000:02:00.0,0000:03:00.0"},
                "deps": TEST["deps"]}
        self.assertEqual(host_check.drives(test)[2], ("0000:03:00.0", ""))
        found = failures(READY, test=test, more=[READY, READY])
        self.assertEqual(found, ["a mount point for each drive of more_nvme_bdfs"])

    def test_a_stack_that_is_up(self):
        self.assertEqual(len(failures({**READY, "stack": "4711"})), 1)

    def test_missing_datasets_and_nvidia_fs_are_warnings(self):
        facts = {**READY, "mounted": "1", "datasets": "lmcacheish",
                 "module_nvidia-fs": "0"}
        self.assertEqual(failures(facts, "run.py --suite cufile"), [])
        warned = [text for level, text in
                  host_check.judge([facts], TEST, "run.py --suite cufile")
                  if level == "warn"]
        self.assertEqual(len(warned), 2)
        self.assertIn("missing: filesize8gib, tiktokish, imagenetish", warned[1])


# ssh [-o <option> | -i <key>]... <host> <command>...
SSH = """#!/bin/sh
while [ "$1" = -o ] || [ "$1" = -i ]; do shift 2; done
shift
exec sh -c "$*"
"""


class Gather(unittest.TestCase):
    def test_a_value_of_the_config_is_not_a_command_on_the_machine(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        (tmp / "ssh").write_text(SSH)
        (tmp / "ssh").chmod(0o755)
        test = {"test": {"nvme_bdf": "0000:01:00.0",
                         "mount_point": f"/mnt/a b; touch {tmp}/made",
                         "more_nvme_bdfs": "0000:02:00.0",
                         "more_mount_points": f"/mnt/c; touch {tmp}/made"}}
        transport = {"cijoe": {"transport": {"ssh": {
            "hostname": "box", "username": "root", "key_filename": "/nonexistent"}}}}
        with mock.patch.dict(os.environ, {"PATH": f"{tmp}:{os.environ['PATH']}"}):
            facts, _ = host_check.gather(test, transport)
        self.assertEqual([f["mounted"] for f in facts], ["0", "0"])
        self.assertFalse((tmp / "made").exists())


if __name__ == "__main__":
    unittest.main()
