#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Run one hardware job of the CI on a machine of choice, from this checkout.

  scripts/cijoe_job.py <host> <job> [<command> ...]

Runs the steps of .github/workflows/run-on-nvme-cuda.yml for a job of
.github/workflows/ci.yml, with cijoe driving the machine over ssh as in the
README's manual flow. <host> names a config pair, ~/.config/opends-ci/<host>/:
a transport.toml as configs/transport.toml.example, and a test.toml with the
machine's nvme_bdf and mount_point, and more_nvme_bdfs and more_mount_points
when it has more drives to test on. A command after the job runs in place of
the job's own, for example a bench narrowed to one dataset.

The run keeps nothing on the machine. Every path of the job is in one
directory there, which goes when the job has ended. A model the job names
comes from ~/.cache/opends-bench/ here, unless the machine has it. Before the
job scripts/host_check.py checks that the machine is set up, and after it
scripts/host_state.py compares the machine with how it was. The results and
the logs end in ~/opends-runs/<host>/.

It takes no lease: hold the machine yourself. When the stack is up at the
end, the drive is not back on its driver or the machine does not answer,
nothing there is touched, and the next run stops at the directory: end the
stack with the steps in it, then remove it.
"""

import argparse
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

import host_check
import host_state
from _helpers import ROOT, fail, ok

CI = ROOT / ".github/workflows/ci.yml"
SHARED = ROOT / ".github/workflows/run-on-nvme-cuda.yml"
RUN_DIR = f"{host_state.SYSROOT}/tmp/opends-run"
MODELS = Path("~/.cache/opends-bench").expanduser()
MACHINE_MODELS = "/var/cache/opends-bench"
OUTPUT = ("configs/test.toml", "configs/transport.toml", "results", "cijoe-output-*")
NOT_AS_FOUND = 3
# A build on the machine must not fill the compiler cache in root's home there,
# nor leave its temporary files in /tmp
RUN_ENV = f'\n[cijoe.run.env]\nCCACHE_DISABLE = "1"\nTMPDIR = "{RUN_DIR}/tmp"\n'
TEST_TOML = """[test]
repo_path = "{d}/src/opends"
build_dir = "{d}/build/opends"
model_cache = "{d}/cache"
nvme_bdf = "{nvme_bdf}"
mount_point = "{mount_point}"
{more}
[deps]
src_root = "{d}/src"
build_root = "{d}/build"
install_prefix = "{d}/prefix"
"""


def test_toml(test, d=RUN_DIR):
    """The test config of a run in d, for the drives of a pair's [test] table."""
    more = "".join(f'{k} = "{test[k]}"\n'
                   for k in ("more_nvme_bdfs", "more_mount_points") if k in test)
    return TEST_TOML.format(d=d, more=more, **test)


def jobs():
    """The jobs of ci.yml that call the shared workflow: name -> its inputs."""
    found, job, shared, inputs = {}, None, False, None
    for line in CI.read_text().splitlines():
        if re.fullmatch(r"  [\w-]+:", line):
            job, shared, inputs = line.strip()[:-1], False, None
        elif line.strip() == f"uses: ./{SHARED.relative_to(ROOT)}":
            shared = True
        elif line == "    with:" and shared:
            inputs = found.setdefault(job, {})
        elif inputs is not None and (m := re.fullmatch(r"      ([\w-]+): (.*)", line)):
            inputs[m[1]] = m[2].strip().strip("\"'")
        elif line.strip() and not line.startswith("      "):
            inputs = None
    return found


def steps(inputs):
    """The one-line run steps of the shared workflow for a job, as
    (id, command, needs): needs names the step that must have passed for a
    step that runs whatever happened before it, and is None for the others."""
    text = SHARED.read_text()
    default = re.search(r"report-run:\n(?: {8}.*\n)*? {8}default: (.+)", text)[1]
    values = {"report-run": default, **inputs}
    out = []
    for block in text.split("    steps:\n")[1].split("\n      - ")[1:]:
        run = re.search(r"^ *run: (?!\|)(.+)$", block, re.MULTILINE)
        cond = re.search(r"^ *if: (.+)$", block, re.MULTILINE)
        cond = cond[1] if cond else ""
        if not run or ("inputs.report" in cond and inputs.get("report") != "true"):
            continue
        step = re.search(r"^ *id: (\w+)$", block, re.MULTILINE)
        needs = re.search(r"steps\.(\w+)\.outcome == 'success'", cond)
        out.append((step[1] if step else None,
                    re.sub(r"\$\{\{ inputs\.([\w-]+) \}\}", lambda m: values[m[1]], run[1]),
                    needs[1] if "always()" in cond and needs else None))
    return out


def models(inputs):
    """The models a job names, as (table, benchmark directory): the tables with
    a name, a url and a sha256 in the config that the job's teardown loads."""
    for path in re.findall(r"-c (\S+\.toml)", inputs["teardown"]):
        with open(ROOT / path, "rb") as f:
            for table in tomllib.load(f).values():
                m = table.get("model") if isinstance(table, dict) else None
                if m and {"name", "url", "sha256"} <= set(m):
                    yield m, (ROOT / path).parent


def send_model(target, m, bench):
    """Put a model in the run's cache: the machine's own copy, or the one here."""
    dst, have = f"{RUN_DIR}/cache/{m['name']}", f"{MACHINE_MODELS}/{m['name']}"
    if target.run('[ -f "$1" ] && echo "$2  $1" | sha256sum --check --status && '
                  'mkdir -p "$(dirname "$3")" && ln -s "$1" "$3"',
                  have, m["sha256"], dst, check=False) == 0:
        print(f"{m['name']}: the machine has it", flush=True)
        return 0
    fetch = [bench / "steps/fetch_model.sh", m["url"], m["sha256"], MODELS, m["name"]]
    return (subprocess.run(fetch).returncode
            or subprocess.run(["rsync", "--partial", "--mkpath", MODELS / m["name"],
                               f"{target.login[-1]}:{dst}"]).returncode)


def interrupt(signum, frame):
    raise KeyboardInterrupt


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("host", help="The name of a config pair")
    ap.add_argument("job", choices=list(jobs()), metavar="job",
                    help="One of: " + ", ".join(jobs()))
    ap.add_argument("command", nargs=argparse.REMAINDER,
                    help="Run this in place of the job's own command")
    ap.add_argument("--no-host-check", action="store_true",
                    help="Start although the machine may not be set up")
    a = ap.parse_args()
    # one argument is a command line as the workflow has it, several are its words
    command = a.command[0] if len(a.command) == 1 else shlex.join(a.command)
    inputs = {**jobs()[a.job], **({"run": command} if a.command else {})}

    in_the_way = [str(p.relative_to(ROOT)) for pat in OUTPUT for p in ROOT.glob(pat)]
    if in_the_way:
        fail(f"in the way, since a run writes them: {', '.join(in_the_way)}")
        return 1
    pair = Path(os.environ.get("OPENDS_CI_CONFIG_DIR", "~/.config/opends-ci")
                ).expanduser() / a.host
    if not (pair / "test.toml").is_file() or not (pair / "transport.toml").is_file():
        fail(f"no test.toml and transport.toml for {a.host} in {pair}")
        return 1
    with open(pair / "transport.toml", "rb") as f:
        conf = tomllib.load(f).get("cijoe", {})
    # without it cijoe runs the steps after one that failed, a mount among them
    if not any(conf.get(t, {}).get("fail_fast") for t in ("workflow", "task")):
        fail(f"transport.toml of {a.host} does not set fail_fast, as the example does")
        return 1
    with open(pair / "test.toml", "rb") as f, tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "test.toml").write_text(test_toml(tomllib.load(f)["test"]))
        transport = (pair / "transport.toml").read_text()
        Path(tmp, "transport.toml").write_text(
            transport + (RUN_ENV if "cijoe.run.env" not in transport else ""))
        env = {**os.environ, "OPENDS_CI_CONFIG_DIR": tmp, "OPENDS_CI_JOB": a.job}
        if not a.no_host_check and host_check.report(tmp, inputs["run"]):
            fail(f"{a.host} is not set up for the job")
            return 1
        target = host_state.Target(tmp)
        before = host_state.save(target, RUN_DIR)

        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGHUP, interrupt)
        plan, passed, rc = steps(inputs), set(), 0

        def run(step, cmd):
            print(f"\n=== {cmd}", flush=True)
            if subprocess.run(["bash", "-c", cmd], cwd=ROOT, env=env).returncode:
                return 1
            passed.add(step)
            return 0

        try:
            rc = any(send_model(target, *m) for m in models(inputs))
            for step, cmd, needs in plan:
                rc = rc or (not needs and run(step, cmd))
        except KeyboardInterrupt:
            rc = 1
        finally:
            teardowns = [(s, cmd) for s, cmd, needs in plan if needs and needs in passed]
            rc = any([run(s, cmd) for s, cmd in teardowns]) or rc
            try:
                # without a teardown the job did not get as far as the stack
                left = host_state.restore(target, RUN_DIR, before, undo=bool(teardowns))
            except SystemExit:
                left = [f"{a.host} did not answer", f"kept: {RUN_DIR}"]
            if f"kept: {RUN_DIR}" in left:
                fail(f"{a.host} was not put back. There, run "
                     f"{RUN_DIR}/src/opends/tasks/steps/homi_stack_down.sh "
                     f"{target.bdf} and remove {RUN_DIR}; not-as-found.txt "
                     "names what else differs")
                rc = 1
            out = Path.home() / "opends-runs" / a.host / time.strftime(f"{a.job}-%Y%m%d-%H%M%S")
            out.mkdir(parents=True)
            if left:
                (out / "not-as-found.txt").write_text("\n".join(left) + "\n")
            for p in [p for pat in OUTPUT for p in ROOT.glob(pat)]:
                p.unlink() if p.parent.name == "configs" else shutil.move(p, out)
            print(f"\nresults and logs are in {out}", flush=True)
    if rc:
        fail(a.job)
        return 1
    if left:
        fail(f"{a.job} passed, and {a.host} is not as it was before: see not-as-found.txt")
        return NOT_AS_FOUND
    ok(a.job)
    return 0


if __name__ == "__main__":
    sys.exit(main())
