#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Record the state of a target before a job, and put the target back after.

A job on a machine of somebody else leaves it as it found it. save() records
what a job can change: the loaded modules, the drive's driver, the mounts,
the hugepages, the CPU governors, the GPU's persistence mode, the stack's
processes, and the files of the directories a build or a run writes to
outside its own. restore() unloads the modules loaded since, mounts the
datasets again, puts /run/homi back, removes the run's directory, and names
every difference that is left. It does that only when the stack is down and
the drive is back on its driver, and it removes nothing else: a file it does
not know is reported, not deleted. scripts/cijoe_job.py calls both.
"""

import os
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

from _helpers import fail, ok

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
# Where a build or a run writes outside its own directories, if anywhere
DIRS = ("/root", "/etc", "/usr/local", "/opt", "/var/cache", "/var/tmp",
        "/usr/lib/systemd/system", "/run/homi", "/dev/shm")
SHOWN = 20
# The tests put a directory here in place of /
SYSROOT = os.environ.get("OPENDS_SYSROOT", "")

# The name the kernel has for the namespace of a drive now. The kernel may give
# the drive another name when the drive is bound again.
NAMESPACE = r"""
namespace() {
	for blk in "$R"/sys/block/nvme*; do
		case "$(readlink -f "$blk/device" 2> /dev/null)" in
		*/"$1"/*) echo "/dev/${blk##*/}" && return ;;
		esac
	done
}
"""

# Runs on the target as root: sections of lines, "## name" before each.
PROBE = r"""
BDFS=$1
SKIP=$2
R=$3
%(namespace)s
echo "## modules"
cut -d' ' -f1 "$R/proc/modules" | sort
echo "## drive"
for BDF in ${BDFS//,/ }; do
	dev=$R/sys/bus/pci/devices/$BDF
	echo "$BDF driver $(basename "$(readlink "$dev/driver" 2> /dev/null)" 2> /dev/null)"
	echo "$BDF driver_override $(cat "$dev/driver_override" 2> /dev/null)"
done
echo "## mounts"
# the mount of a drive of the job has the drive's address as its source
declare -A drive
for BDF in ${BDFS//,/ }; do
	ns=$(namespace "$BDF")
	[ -z "$ns" ] || drive[$ns]=$BDF
done
findmnt -rno TARGET,SOURCE | while read -r at src; do
	echo "$at ${src:+${drive[$src]:-$src}}"
done | sort
echo "## hugepages"
for f in "$R"/sys/kernel/mm/hugepages/*/nr_hugepages; do
	[ ! -e "$f" ] || echo "$f $(cat "$f")"
done
echo "## cpu governors"
sort "$R"/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2> /dev/null | uniq -c
echo "## gpu persistence"
nvidia-smi --query-gpu=index,persistence_mode --format=csv,noheader 2> /dev/null
echo "## stack"
pgrep -a -x 'homid|xnvme-homi|xnvme-qublk|xal-server' | sort
echo "## files"
for d in %(dirs)s; do
	find "$R$d" -xdev -path "$SKIP" -prune -o -printf '%%p\t%%y\t%%s\t%%T@\n' 2> /dev/null
done
find "$R/tmp" -mindepth 1 -maxdepth 1 ! -path "$SKIP" -printf '%%p\t%%y\t0\t0\n' 2> /dev/null
""" % {"dirs": " ".join(DIRS), "namespace": NAMESPACE}


class Target:
    """The root login of the transport config, and the drives and the mount
    points of the test config. bdf is every drive, comma-separated."""

    def __init__(self, config_dir):
        with open(Path(config_dir) / "transport.toml", "rb") as f:
            ssh = tomllib.load(f)["cijoe"]["transport"]["ssh"]
        with open(Path(config_dir) / "test.toml", "rb") as f:
            test = tomllib.load(f)["test"]
        self.bdf = ",".join(filter(None, (test["nvme_bdf"], test.get("more_nvme_bdfs"))))
        self.mounts = [test["mount_point"],
                       *filter(None, test.get("more_mount_points", "").split(","))]
        self.login = [*SSH, f"{ssh['username']}@{ssh['hostname']}"]

    def run(self, script, *args, check=True):
        """Run a script on the target; its output, or its status without check."""
        r = subprocess.run(
            [*self.login, "bash", "-s", "--", *map(shlex.quote, map(str, args))],
            input=script, capture_output=True, text=True)
        if r.returncode and check:
            fail(f"on the target: {r.stderr.strip()}")
            sys.exit(1)
        return r.stdout if check else r.returncode

    def probe(self, skip):
        return self.run(PROBE, self.bdf, skip, SYSROOT)


def sections(text):
    out, name = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            name = line[3:]
            out[name] = []
        elif name:
            out[name].append(line)
    return out


def differences(before, after):
    """What after has that before has not, and the reverse, as lines to print."""
    b, a = sections(before), sections(after)
    out = []
    for name in b:
        if name == "files":
            continue
        gone = sorted(set(b[name]) - set(a.get(name, [])))
        new = sorted(set(a.get(name, [])) - set(b[name]))
        out += [f"{name}: was {x!r}" for x in gone]
        out += [f"{name}: is {x!r}" for x in new]
    old = {x.split("\t")[0]: x.split("\t")[1:] for x in b.get("files", [])}
    now = {x.split("\t")[0]: x.split("\t")[1:] for x in a.get("files", [])}
    out += [f"new: {p}" for p in sorted(set(now) - set(old))]
    out += [f"gone: {p}" for p in sorted(set(old) - set(now))]
    # a directory changes with what is in it, which the lines above name
    out += [f"changed: {p}" for p in sorted(set(old) & set(now))
            if old[p] != now[p] and old[p][0] != "d"]
    return out


def save(target, run_dir):
    """The state of the target before a job that has run_dir for itself."""
    # the stack's logs are overwritten by a run, so they are kept
    rc = target.run('mkdir "$1" || exit 17\n'
                    'mkdir "$1/state" "$1/tmp" && { [ ! -d "$2/run/homi" ] ||\n'
                    '\tcp -a "$2/run/homi" "$1/state/run-homi"; } || { rm -rf "$1"; exit 1; }',
                    run_dir, SYSROOT, check=False)
    if rc == 17:
        fail(f"{run_dir} is on the target already: another run has it, or one "
             "did not end. Look at it, and remove it when it is a leftover")
    elif rc:
        fail(f"no {run_dir} on the target: the login or the copy of /run/homi "
             f"failed with status {rc}")
    if rc:
        sys.exit(1)
    return target.probe(run_dir)


def restore(target, run_dir, before, undo=True):
    """Remove run_dir; the differences that are left. With undo, for a job
    that got as far as its stack, first unload the modules loaded since,
    mount the datasets when the job unmounted them, and put /run/homi back.
    A stack that is up, or a drive that is not back on its driver, stops all
    of it: the stack's own steps need run_dir and /run/homi to end that."""
    after = target.probe(run_dir)
    was, now = sections(before), sections(after)
    if undo and (set(now["stack"]) - set(was["stack"]) or now["drive"] != was["drive"]):
        return report(differences(before, after) + [f"kept: {run_dir}"])
    new = sorted(set(now["modules"]) - set(was["modules"])) if undo else []
    # a job that began with the datasets mounted ends with the drive not mounted
    bdfs = target.bdf.split(",")
    mounts = sorted((dev, at) for at, dev in (m.split(" ", 1) for m in
                                              set(was["mounts"]) - set(now["mounts"]))
                    if undo and at in target.mounts
                    and (dev in bdfs or dev.startswith("/dev/")))
    target.run(r"""
R=$2
%s
# a pass for each: a module goes only after the ones that use it. rmmod, since
# modprobe -r also takes modules that were loaded before the job
for _ in %s; do
	for m in %s; do rmmod "$m" 2> /dev/null; done
done
%s
if [ -n "$3" ]; then
	rm -rf "$2/run/homi"
	[ ! -d "$1/state/run-homi" ] || cp -a "$1/state/run-homi" "$2/run/homi"
fi
rm -rf -- "$1"
""" % (NAMESPACE, *[" ".join(map(shlex.quote, new))] * 2,
       "\n".join(f'mount "$(namespace {dev})" {shlex.quote(at)}' if dev in bdfs
                 else f"mount {shlex.quote(dev)} {shlex.quote(at)}"
                 for dev, at in mounts)),
               run_dir, SYSROOT, "undo" if undo else "")
    return report(differences(before, target.probe(run_dir)))


def report(found):
    if not found:
        ok("the target is as it was before the job")
        return found
    for line in found[:SHOWN]:
        print(line)
    if len(found) > SHOWN:
        print(f"... and {len(found) - SHOWN} more")
    fail(f"the target is not as it was before the job: {len(found)} differences")
    return found
