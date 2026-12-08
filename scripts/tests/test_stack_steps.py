# SPDX-License-Identifier: BSD-3-Clause
"""The stack steps on a drive that is with userspace before a job, as on a
machine that keeps its drives on vfio-pci. A directory stands in for the PCI
tree of sysfs, for /run/homi and for /dev/vfio, and stubs for the steps that
touch a real stack and for the commands that ask the machine about one."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BDF = "0000:4b:00.0"
OTHER = "0000:4c:00.0"
STEPS = ("check_stack_down.sh", "unbind_nvme.sh", "homi_stack_up.sh",
         "homi_stack_down.sh", "bind_nvme.sh", "rebind_nvme.sh")
STUB = '#!/bin/sh\necho "$(basename "$0") $*" >> "$(dirname "$0")/called"\n'
# no HOMI process and no ublk mount, whatever the machine of the test has
QUIET = {"pgrep": "#!/bin/sh\nexit 1\n", "findmnt": "#!/bin/sh\n"}


class Steps(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.dev = self.tmp / "pci/devices" / BDF
        self.record = self.tmp / "run" / f"nvme_driver.{BDF}"
        (self.tmp / "run").mkdir()
        (self.tmp / "bin").mkdir()
        for name, text in QUIET.items():
            (self.tmp / "bin" / name).write_text(text)
            (self.tmp / "bin" / name).chmod(0o755)
        (self.tmp / "pci/drivers").mkdir(parents=True)
        self.dev.mkdir(parents=True)
        (self.dev / "resource0").touch()
        for name in STEPS:
            text = (REPO / "tasks/steps" / name).read_text()
            for real, fake in (("/sys/bus/pci", "pci"), ("/run/homi", "run"),
                               ("/dev/vfio", "dev/vfio")):
                text = text.replace(real, str(self.tmp / fake))
            (self.tmp / name).write_text(text)
        # the rebind itself needs a kernel: the steps that call it get a stub
        (self.tmp / "rebind_nvme.sh").rename(self.tmp / "the_rebind_nvme.sh")
        for name in ("clear_homi_stack.sh", "rebind_nvme.sh"):
            (self.tmp / name).write_text(STUB)
        for f in self.tmp.glob("*.sh"):
            f.chmod(0o755)

    def on(self, driver):
        (self.tmp / "pci/drivers" / driver).mkdir(exist_ok=True)
        (self.dev / "driver").unlink(missing_ok=True)
        (self.dev / "driver").symlink_to(self.tmp / "pci/drivers" / driver)

    def step(self, name, *args):
        env = {**os.environ, "PATH": f"{self.tmp / 'bin'}:{os.environ['PATH']}"}
        return subprocess.run([self.tmp / name, *args], capture_output=True,
                              text=True, env=env).returncode

    def called(self):
        """The stubs that ran, each with its arguments."""
        f = self.tmp / "called"
        return [line.strip() for line in f.read_text().splitlines()] if f.exists() else []

    def hold(self, node=None):
        held = open(node or self.dev / "resource0")
        holder = subprocess.Popen(["sleep", "30"], stdin=held)
        held.close()
        self.addCleanup(holder.wait)
        self.addCleanup(holder.kill)

    def test_the_check_takes_a_drive_on_nvme_or_free_with_userspace(self):
        for driver in ("nvme", "vfio-pci", "uio_pci_generic"):
            self.on(driver)
            self.assertEqual(self.step("check_stack_down.sh", BDF), 0, driver)

    def test_the_check_takes_a_free_drive_in_a_group_without_vfio_nodes(self):
        (self.tmp / "groups/7").mkdir(parents=True)
        (self.dev / "iommu_group").symlink_to(self.tmp / "groups/7")
        self.on("uio_pci_generic")
        self.assertEqual(self.step("check_stack_down.sh", BDF), 0)

    def test_the_check_refuses_a_drive_without_a_driver(self):
        self.assertEqual(self.step("check_stack_down.sh", BDF), 1)

    def test_the_check_refuses_a_drive_that_a_process_holds(self):
        self.on("vfio-pci")
        self.hold()
        self.assertEqual(self.step("check_stack_down.sh", BDF), 1)

    def test_the_check_refuses_a_drive_held_through_its_group_without_an_iommu(self):
        (self.tmp / "groups/7").mkdir(parents=True)
        (self.dev / "iommu_group").symlink_to(self.tmp / "groups/7")
        (self.tmp / "dev/vfio").mkdir(parents=True)
        (self.tmp / "dev/vfio/noiommu-7").touch()
        self.on("vfio-pci")
        self.hold(self.tmp / "dev/vfio/noiommu-7")
        self.assertEqual(self.step("check_stack_down.sh", BDF), 1)

    def other(self, driver=None):
        """A second drive, on driver when one is given."""
        dev = self.tmp / "pci/devices" / OTHER
        dev.mkdir(exist_ok=True)
        (dev / "resource0").touch()
        (dev / "driver").unlink(missing_ok=True)
        if driver:
            (self.tmp / "pci/drivers" / driver).mkdir(exist_ok=True)
            (dev / "driver").symlink_to(self.tmp / "pci/drivers" / driver)

    def test_the_check_goes_through_every_drive_of_a_list(self):
        self.on("vfio-pci")
        self.other("vfio-pci")
        self.assertEqual(self.step("check_stack_down.sh", f"{BDF},{OTHER}"), 0)
        # a list that ends in a comma is the list before the comma
        self.assertEqual(self.step("check_stack_down.sh", f"{BDF},"), 0)
        self.other()
        self.assertEqual(self.step("check_stack_down.sh", f"{BDF},{OTHER}"), 1)

    def test_the_stack_up_wants_a_mount_for_each_drive(self):
        self.on("vfio-pci")
        self.other("vfio-pci")
        self.assertNotEqual(
            self.step("homi_stack_up.sh", f"{BDF},{OTHER}", self.tmp / "mnt"), 0)
        self.assertFalse(self.record.exists())
        self.assertEqual(self.called(), [])

    def test_each_drive_of_a_list_goes_back_to_where_it_came_from(self):
        theirs = self.tmp / "run" / f"nvme_driver.{OTHER}"
        self.record.write_text("vfio-pci\n")
        theirs.write_text("nvme\n")
        self.assertEqual(self.step("homi_stack_down.sh", f"{BDF},{OTHER}"), 0)
        self.assertEqual(self.called()[1:], [f"rebind_nvme.sh {OTHER}"])
        self.assertFalse(self.record.exists() or theirs.exists())

    def test_a_drive_with_userspace_is_reset_and_stays(self):
        self.on("vfio-pci")
        self.assertEqual(self.step("unbind_nvme.sh", BDF, self.tmp / "mnt"), 0)
        self.assertEqual((self.dev / "reset").read_text(), "1\n")
        self.assertFalse((self.dev / "remove").exists())

    def test_a_drive_that_a_process_holds_is_not_reset(self):
        self.on("vfio-pci")
        self.hold()
        self.assertEqual(self.step("unbind_nvme.sh", BDF, self.tmp / "mnt"), 1)
        self.assertFalse((self.dev / "reset").exists())

    def test_the_stack_up_records_where_the_drive_was(self):
        # the stack-up stops at the unbind here, which is after the record
        (self.tmp / "unbind_nvme.sh").write_text("#!/bin/sh\nexit 1\n")
        self.on("vfio-pci")
        self.assertNotEqual(self.step("homi_stack_up.sh", BDF, self.tmp / "mnt"), 0)
        self.assertEqual(self.record.read_text(), "vfio-pci\n")
        # after a run that never came down, the drive is not where it began
        self.on("nvme")
        self.step("homi_stack_up.sh", BDF, self.tmp / "mnt")
        self.assertEqual(self.record.read_text(), "vfio-pci\n")

    def test_the_drive_goes_back_to_nvme_only_when_it_came_from_there(self):
        other = self.tmp / "run/nvme_driver.0000:01:00.0"
        other.write_text("nvme\n")
        for record, expected in ((None, []), ("vfio-pci", []),
                                 ("nvme", [f"rebind_nvme.sh {BDF}"])):
            (self.tmp / "called").unlink(missing_ok=True)
            if record:
                self.record.write_text(record + "\n")
            self.assertEqual(self.step("homi_stack_down.sh", BDF), 0)
            self.assertEqual(self.called()[1:], expected, record)
            self.assertFalse(self.record.exists())
        # the record of another drive is not this stack-down's
        self.assertEqual(other.read_text(), "nvme\n")

    def test_a_rebind_that_failed_is_tried_again_by_the_next_stack_down(self):
        (self.tmp / "rebind_nvme.sh").write_text(STUB + "exit 1\n")
        self.record.write_text("nvme\n")
        self.assertEqual(self.step("homi_stack_down.sh", BDF), 0)
        self.assertEqual(self.record.read_text(), "nvme\n")
        (self.tmp / "rebind_nvme.sh").write_text(STUB)
        self.assertEqual(self.step("homi_stack_down.sh", BDF), 0)
        self.assertFalse(self.record.exists())

    def test_a_rebind_by_hand_ends_the_record(self):
        self.on("nvme")
        self.record.write_text("nvme\n")
        self.assertEqual(self.step("the_rebind_nvme.sh", BDF), 0)
        self.assertFalse(self.record.exists())

    def test_the_kernel_bind_leaves_a_drive_that_the_machine_keeps_with_userspace(self):
        self.on("vfio-pci")
        self.assertEqual(self.step("bind_nvme.sh", BDF), 1)
        self.assertEqual(self.called(), [])
        self.assertFalse((self.dev / "reset").exists())
        # a stack here took it from nvme, so it may go back
        self.record.write_text("nvme\n")
        self.step("bind_nvme.sh", BDF)
        self.assertEqual(self.called(), ["clear_homi_stack.sh"])
        self.assertTrue((self.dev / "reset").exists())

    def test_a_list_of_no_drives_is_refused(self):
        for step in ("check_stack_down.sh", "homi_stack_down.sh"):
            self.assertEqual(self.step(step, ""), 1, step)
        self.assertEqual(self.called(), [])


class MountEnv(unittest.TestCase):
    def test_the_mount_of_each_drive_is_in_the_drive_s_variable(self):
        out = subprocess.run(
            [REPO / "tasks/steps/homi_mnt_env.sh", "/mnt/a,/mnt/b,", "env"],
            env={"PATH": os.environ["PATH"]}, capture_output=True, text=True,
            check=True).stdout.splitlines()
        self.assertEqual(sorted(x for x in out if x.startswith("OPENDS_HOMI_MNT")),
                         ["OPENDS_HOMI_MNT=/mnt/a", "OPENDS_HOMI_MNT_1=/mnt/b"])


if __name__ == "__main__":
    unittest.main()
