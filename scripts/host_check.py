#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Check that a target is set up for the hardware jobs.

Logs in to the target the two ways a job does, as scripts/rsync.py and as
cijoe, asks it for the facts behind the requirements in the README, and says
which are not met. scripts/cijoe_job.py starts a job with it. Alone it checks
the target of configs/, or of the directory it is given, and exits non-zero
when a finding stops a job:

  scripts/host_check.py [<config dir>]
"""

import shlex
import shutil
import subprocess
import sys
import tomllib
from itertools import zip_longest
from pathlib import Path

from _helpers import ROOT, fail, ok

NVME_CLASS = "0x010802"
USER_DRIVERS = ("vfio-pci", "uio_pci_generic")
HUGEPAGES = 1024  # of 2 MiB, the README's number for the default settings
TOOLS = ("nvcc", "meson", "ninja", "cc", "git", "pkg-config", "rsync")
MODULES = ("ublk_drv", "dmabuf_import", "iommu_map_pa", "vfio-pci",
           "uio_pci_generic", "nvidia-fs")
BENCH_DATASETS = ("filesize8gib", "tiktokish", "imagenetish", "lmcacheish")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]

# Runs on the target as the login of the transport config: one "key=value" a line.
FACTS = r"""
BDF=$1
MOUNT=$2
dev=/sys/bus/pci/devices/$BDF
for t in %(tools)s; do
	command -v "$t" > /dev/null && echo "tool_$t=1" || echo "tool_$t=0"
done
# install_prefix.sh puts this one on the PATH of a build
[ ! -x /usr/local/cuda/bin/nvcc ] || echo tool_nvcc=1
pkg-config --exists liburing 2> /dev/null && echo liburing=1 || echo liburing=0
echo "gpus=$(nvidia-smi -L 2> /dev/null | grep -c '^GPU')"
echo "drive_class=$(cat "$dev/class" 2> /dev/null)"
echo "drive_driver=$(basename "$(readlink "$dev/driver" 2> /dev/null)" 2> /dev/null)"
echo "iommu=$(cat "$dev/iommu_group/type" 2> /dev/null)"
ns=
for blk in /sys/block/nvme*; do
	[ -e "$blk/device" ] || continue
	case "$(readlink -f "$blk/device")" in */$BDF/*) ns=/dev/${blk##*/} ;; esac
done
echo "drive_ns=$ns"
if [ -n "$ns" ]; then
	echo "drive_fs=$(lsblk -dno FSTYPE "$ns" 2> /dev/null)"
	echo "drive_mounts=$(lsblk -rno MOUNTPOINT "$ns" 2> /dev/null | grep . | tr '\n' ' ')"
fi
for m in %(modules)s; do
	if [ -d "/sys/module/$(echo "$m" | tr - _)" ] || modinfo "$m" > /dev/null 2>&1; then
		echo "module_$m=1"
	else
		echo "module_$m=0"
	fi
done
echo "hugepages=$(awk '/^HugePages_Total/ { print $2 }' /proc/meminfo)"
echo "hugepage_kb=$(awk '/^Hugepagesize/ { print $2 }' /proc/meminfo)"
if mountpoint -q "$MOUNT" 2> /dev/null; then
	echo "mounted=1"
	echo "datasets=$(ls "$MOUNT" | tr '\n' ' ')"
else
	echo "mounted=0"
fi
echo "stack=$(pgrep -d, -x 'homid|xnvme-homi|xnvme-qublk')"
""" % {"tools": " ".join(TOOLS), "modules": " ".join(MODULES)}


def drives(test):
    """The drives of a test config as (bdf, mount), nvme_bdf before more_nvme_bdfs."""
    t = test["test"]
    more = zip_longest(filter(None, t.get("more_nvme_bdfs", "").split(",")),
                       filter(None, t.get("more_mount_points", "").split(",")),
                       fillvalue="")
    return [(t["nvme_bdf"], t["mount_point"]), *more]


def judge(facts, test, run_cmd=""):
    """The findings as (level, text), level one of "fail", "warn", "ok". facts
    has the facts of the machine as asked for each drive, in the order of drives()."""
    out = []

    def need(met, text, found="", level="fail"):
        """One requirement; what was found in its place shows when it is not met."""
        out.append(("ok", text) if met else
                   (level, text + (f" ({found})" if found else "")))
        return met

    def drive(facts, bdf, mount):
        """What a job needs of one drive before the job takes the drive from
        its driver."""
        if not need(facts.get("drive_class") == NVME_CLASS, f"{bdf} is an NVMe function"):
            return
        driver = facts.get("drive_driver") or "nothing"
        kernel = driver == "nvme"
        if need(kernel or driver in USER_DRIVERS,
                f"{bdf} is on a driver a job starts from", f"it is on {driver}") \
                and not kernel:
            out.append(("warn", f"the file system of {bdf} is not checked: "
                                f"the drive is on {driver}"))
            out.append(("warn", f"{bdf} stays on {driver}: a step that needs "
                                "the kernel driver stops there"))
        elif kernel:
            ns = facts.get("drive_ns")
            need(bool(ns), f"a namespace of {bdf}")
            need(facts.get("drive_fs") == "xfs", f"an XFS on {ns} for the datasets",
                 f"found {facts.get('drive_fs') or 'none'}")
            other = [m for m in facts.get("drive_mounts", "").split() if m != mount]
            need(not other, f"{ns} is mounted nowhere but {mount}",
                 f"it is on {', '.join(other)}")
        attach = driver if driver in USER_DRIVERS else (
            "vfio-pci" if facts.get("iommu") in ("DMA", "DMA-FQ") else "uio_pci_generic")
        need(facts.get(f"module_{attach}") == "1",
             f"the module {attach}, which {bdf} attaches through here")
        if attach == "vfio-pci":
            need(facts.get("module_iommu_map_pa") == "1",
                 "the uPCIe module iommu_map_pa, for a drive behind the IOMMU")

    pairs = drives(test)
    mount = pairs[0][1]
    machine = facts[0]
    for t in TOOLS:
        need(machine.get(f"tool_{t}") == "1", f"{t} on the PATH of the login"
             + (", or in /usr/local/cuda/bin" if t == "nvcc" else ""))
    need(machine.get("liburing") == "1", "liburing, found by pkg-config")
    need(int(machine.get("gpus") or 0) > 0, "a GPU that nvidia-smi lists")

    if len(pairs) > 1:
        need(all(b and m for b, m in pairs), "a mount point for each drive of more_nvme_bdfs")
    for (bdf, at), found in zip(pairs, facts):
        drive(found, bdf, at)
    need(machine.get("module_dmabuf_import") == "1", "the uPCIe module dmabuf_import")
    need(machine.get("module_ublk_drv") == "1", "the module ublk_drv")
    pages = int(machine.get("hugepages") or 0)
    need(machine.get("hugepage_kb") == "2048" and pages >= HUGEPAGES,
         f"{HUGEPAGES} hugepages of 2 MiB", f"there are {pages}")
    need(not machine.get("stack"), "no HOMI stack running", f"pid {machine.get('stack')}")

    if "--suite cufile" in run_cmd:
        need(machine.get("module_nvidia-fs") == "1",
             "the module nvidia-fs, without which cuFile runs in compat mode",
             level="warn")
    if machine.get("mounted") == "1":
        missing = [d for d in BENCH_DATASETS if d not in machine.get("datasets", "").split()]
        need(not missing, f"the bench datasets under {mount}",
             f"missing: {', '.join(missing)}", level="warn")
    else:
        out.append(("warn", f"the datasets are not checked: {mount} is not mounted"))
    prefix = test.get("deps", {}).get("install_prefix", "/usr/local")
    need(prefix != "/usr/local", "an install prefix of its own",
         "a job installs into /usr/local", level="warn")
    return out


def gather(test, transport):
    """The facts of the target for each drive, or the findings that say why there
    are none."""
    ssh = transport["cijoe"]["transport"]["ssh"]
    target = f"{ssh['username']}@{ssh['hostname']}"
    key = str(Path(ssh["key_filename"]).expanduser())
    findings = [("ok" if shutil.which(t) else "fail", f"{t} on this machine")
                for t in ("cijoe", "rsync")]
    logins = {
        "as scripts/rsync.py does": [*SSH, target],
        f"with {key}, as cijoe does": [*SSH, "-i", key, "-o", "IdentitiesOnly=yes", target],
    }
    for how, cmd in logins.items():
        rc = subprocess.run([*cmd, "true"], capture_output=True).returncode
        findings.append(("ok" if rc == 0 else "fail", f"a login to {target} {how}"))
    if any(level == "fail" for level, _ in findings[2:]):
        return None, findings
    facts = []
    for bdf, mount in drives(test):
        r = subprocess.run(
            [*SSH, target, "bash", "-s", "--", shlex.quote(bdf), shlex.quote(mount)],
            input=FACTS, capture_output=True, text=True)
        if r.returncode:
            findings.append(("fail", f"the facts of {target}: {r.stderr.strip()}"))
            return None, findings
        facts.append(dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line))
    return facts, findings


def report(config_dir=ROOT / "configs", run_cmd=""):
    """Print the findings of the target of the configs; the number of failures."""
    with open(Path(config_dir) / "test.toml", "rb") as f:
        test = tomllib.load(f)
    with open(Path(config_dir) / "transport.toml", "rb") as f:
        transport = tomllib.load(f)
    facts, findings = gather(test, transport)
    if facts is not None:
        findings += judge(facts, test, run_cmd)
    for level, text in findings:
        print(f"{ {'ok': '  ok', 'warn': 'warn', 'fail': 'FAIL'}[level]}  {text}")
    return sum(level == "fail" for level, _ in findings)


if __name__ == "__main__":
    failures = report(*sys.argv[1:2])
    if failures:
        fail(f"host check: {failures} not met")
        sys.exit(1)
    ok("host check")
