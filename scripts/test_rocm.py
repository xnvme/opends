#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Run the aisio tests on ROCm, in xnvme-devenv's guest with an emulated GPU.

Starts the host container of xnvme-devenv and, in the container, boots the
guest of the compute-node-emulated rig, with QEMU's NVMe controller and
rocjitsu's emulated AMD GPU. Builds xNVMe, xal and OpenDS with HIP in the
guest and runs the aisio tests that meson builds for ROCm, through the tasks
of the hardware suite. The run uses no device of the machine. The run shows
that the ROCm build works and moves the right bytes, and says nothing about
performance.

The machine needs docker, KVM and a checkout of xnvme-devenv at a release
tag (--devenv). The host image of that release is pulled on first use, and
the guest image is downloaded once into the cache (--cache).
"""

import argparse
import json
import os
import pwd
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from _helpers import ROOT, fail, ok, run_cijoe

NAME = "opends-test-rocm"
IMAGE = "ghcr.io/xnvme/xnvme-devenv/host"
RIG = "compute-node-emulated"
# Every aisio test of run_tests.py but python, whose package loads CUDA, and the ones that
# KNOWN_ISSUES says are not run
TESTS = ["sync_read", "sync_read_raw_mode", "sync_read_host", "mt_read", "coherency",
         "coherency_no_admission", "sparse_read", "async_read",
         "async_read_busy_spin", "batch_read", "stream_read", "stream_read_busy_spin",
         "sync_write", "sync_write_host", "stream_write", "p2p_write",
         "raw_block"]
# TODO: fix these. Each says what has to change first, and every run says so.
KNOWN_ISSUES = {
    "register_large": "is not run. It allocates 8 GiB at once, and the emulated GPU does not "
                      "come up with a VRAM aperture that holds it (configs/rocm-guest-test.toml)",
    "lease": "is not run. Its 1 GiB read takes more than its 30 s timeout on the guest's emulated "
             "NVMe, which moves about 17 MB/s",
    "multi_device": "is not run. The guest has one NVMe controller, and the test needs two",
    "stream_write": "writes 1 GiB, not 2 GiB, in its many-rounds case. The guest's kernel counts "
                    "a registered buffer twice against VRAM, and Linux counts it once since "
                    "16df12d7158f (tests/test_stream_write_aisio.c)",
}
SKIPPED = "skipped (backend not available)"
# The steps of tasks/rocm_guest.yaml that boot the guest, and the ones that make it ready
BOOT = ["guest_kill", "guest_initialize", "guest_start", "root_unlock",
        "gpu_vram", "gpu_plug", "gpu_up", "authorize"]
PREPARE = ["packages", "hugepages", "format", "dmabuf_import"]
APT_ARCHIVES = "localhost:/var/cache/apt/archives/"


def image(devenv):
    """The host image of the devenv checkout's release, or None when it is no checkout"""

    version = devenv / "VERSION"
    if not version.exists():
        return None
    return f"{IMAGE}:v{version.read_text().strip()}"


def clean(args):
    """Stop the container and give what its root wrote in the checkout to the checkout's owner"""

    subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
    host_image = image(Path(args.devenv).resolve())
    if not host_image:
        return 0
    owner = ROOT.stat()
    return subprocess.run([
        "docker", "run", "--rm", "-v", f"{ROOT}:/opends", host_image,
        "chown", "-R", f"{owner.st_uid}:{owner.st_gid}", "/opends",
    ]).returncode


def on_machine(args):
    """Start the host container and run this script in it"""

    devenv = Path(args.devenv).resolve()
    host_image = image(devenv)
    if not host_image:
        fail(f"{devenv} is not a checkout of xnvme-devenv")
        return 1
    for name in ["transport", "test"]:
        mine = ROOT / "configs" / f"{name}.toml"
        if mine.exists() and mine.read_bytes() != (ROOT / "configs" / f"rocm-guest-{name}.toml").read_bytes():
            fail(f"{mine} is in the way. The run puts the guest's config there")
            return 1
    cache = Path(args.cache).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
    try:
        return subprocess.run([
            "docker", "run", "--rm", "--privileged", "--ulimit", "memlock=-1",
            "--name", NAME,
            "-v", f"{cache}:/cache", "-v", f"{devenv}:/src", "-v", f"{ROOT}:/opends",
            "-e", "HOME=/cache", "-e", "PYTHONDONTWRITEBYTECODE=1",
            # the checkout belongs to another user than the container's root
            "-e", "GIT_CONFIG_COUNT=1", "-e", "GIT_CONFIG_KEY_0=safe.directory",
            "-e", "GIT_CONFIG_VALUE_0=/opends",
            "-w", "/opends", host_image,
            "scripts/test_rocm.py", "--in-container",
        ]).returncode
    finally:
        clean(args)
        for name in ["transport", "test"]:
            (ROOT / "configs" / f"{name}.toml").unlink(missing_ok=True)
        # an annotation on the run of a GitHub job, a line of the log elsewhere
        for test, why in KNOWN_ISSUES.items():
            print(f"::warning title=test-rocm known issue::{test} {why}", flush=True)


def make_key():
    """A key pair for this run and the SSH config entry that uses it. Returns the public key"""

    # OpenSSH reads the config of the account's home, whatever HOME says
    ssh_dir = Path(pwd.getpwuid(os.getuid()).pw_dir) / ".ssh"
    key = ssh_dir / "opends-rocm-guest"
    ssh_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not key.exists():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "",
                        "-C", key.name, "-f", str(key)], check=True)
    config = ssh_dir / "config"
    config.write_text(
        "Host localhost\n"
        "    Port 4200\n"
        "    User root\n"
        f"    IdentityFile {key}\n"
        "    IdentitiesOnly yes\n"
        "    StrictHostKeyChecking no\n"
        "    UserKnownHostsFile /dev/null\n"
        "    LogLevel ERROR\n")
    config.chmod(0o600)
    return key.with_suffix(".pub").read_text().strip()


def write_gpu_config():
    """The devenv's config of the emulated GPU with our VRAM aperture, where the rig's server line reads it"""

    with open(ROOT / "configs" / "rocm-guest-test.toml", "rb") as f:
        conf = tomllib.load(f)
    gpu = json.loads(Path(conf["rocjitsu"]["config"]).read_text())
    gpu["vm"]["gpu"]["pci"]["vram_aperture_bytes"] = conf["rocjitsu"]["vram_aperture_bytes"]
    server = conf["rig"]["devices"]["gpu0"]["server"]
    Path(re.search(r"--config (\S+)", server).group(1)).write_text(json.dumps(gpu))


def devenv_cijoe(task, *steps, out):
    """Run a task with the devenv's configs and rig, from where its rig scripts are"""

    return subprocess.run(
        ["cijoe", "-m", "-o", str(ROOT / out),
         "-c", "../lock.toml", "-c", "configs/images.toml",
         "-c", "configs/host-tools.toml", "-c", f"../rigs/{RIG}.toml",
         "-c", str(ROOT / "configs" / "rocm-guest-test.toml"),
         str(task), *steps],
        cwd="/src/cijoe",
    ).returncode


def sync_debs(src, dst):
    """Copy the packages of apt's archive cache between the guest and the devenv's cache"""

    subprocess.run(["rsync", "-a", "--include=*.deb", "--exclude=*", src, dst])


def script(*argv):
    """Run one of the suite's scripts against the guest. Exits when the script fails"""

    rc = subprocess.run([str(ROOT / "scripts" / argv[0]), *argv[1:]]).returncode
    if rc:
        sys.exit(rc)


def in_container():
    """Boot the guest, build and test in it, stop it"""

    # cijoe renders every step of rocm_guest.yaml, whichever ones it runs
    os.environ["OPENDS_GUEST_PUBKEY"] = make_key()
    for name in ["transport", "test"]:
        shutil.copy(ROOT / "configs" / f"rocm-guest-{name}.toml",
                    ROOT / "configs" / f"{name}.toml")

    rc = devenv_cijoe("tasks/guest-reuse.yaml", out="cijoe-output-guest-reuse")
    reused = Path(os.environ["HOME"]) / "system_imaging" / "disk" / "xnvme-devenv-guest-x86_64.reused"
    if rc or not reused.exists() or not reused.stat().st_size:
        fail("xnvme-devenv has no published guest for this checkout's lock")
        return rc or 1

    write_gpu_config()
    task = ROOT / "tasks" / "rocm_guest.yaml"
    try:
        rc = devenv_cijoe(task, *BOOT, out="cijoe-output-guest-up")
        if not rc:
            # a step that makes the guest ready runs a script of the tree
            script("rsync.py")
            # The guest's package lists are those of its image, so apt asks for
            # the same packages at every boot. Fetch them once
            debs = Path(os.environ["HOME"]) / "opends-test-rocm" / "debs"
            debs.mkdir(parents=True, exist_ok=True)
            sync_debs(f"{debs}/", APT_ARCHIVES)
            rc = devenv_cijoe(task, *PREPARE, out="cijoe-output-guest-prepare")
            sync_debs(APT_ARCHIVES, f"{debs}/")
        if rc:
            fail(f"{task.name} (rc={rc})")
            return rc
        run_cijoe("tasks/setup_xnvme.yaml")
        run_cijoe("tasks/setup_xal.yaml")
        run_cijoe("tasks/setup_opends.yaml", out="cijoe-output-build")
        script("run_tests.py", "--backend", "aisio",
               *[arg for test in TESTS for arg in ("--test", test)])
        # the test of a backend that is not built is a stub that passes
        for output in (ROOT / "cijoe-output-test").rglob("cmd_*.output"):
            if SKIPPED in output.read_text(errors="replace"):
                fail(f"a test is a stub, so the aisio backend was not built: {output.parent.name}")
                return 1
        return 0
    finally:
        devenv_cijoe(task, "guest_kill", out="cijoe-output-guest-down")


parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument(
    "--devenv", default=os.environ.get("XNVME_DEVENV", "xnvme-devenv"),
    help="The xnvme-devenv checkout. Default: $XNVME_DEVENV, or ./xnvme-devenv.",
)
parser.add_argument(
    "--cache", default="~/.cache/xnvme-devenv",
    help="The devenv's cache, where the guest image is kept. Default: %(default)s.",
)
parser.add_argument(
    "--clean", action="store_true",
    help="Only stop the container of a run that was killed and take back what it wrote.",
)
parser.add_argument("--in-container", action="store_true", help=argparse.SUPPRESS)
args = parser.parse_args()

if args.clean:
    sys.exit(clean(args))
rc = in_container() if args.in_container else on_machine(args)
if rc:
    fail(f"test_rocm (rc={rc})")
    sys.exit(rc)
ok("test_rocm")
