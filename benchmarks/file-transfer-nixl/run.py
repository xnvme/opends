#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Run the NIXL file transfer benchmark on the target.

Builds NIXL and nixlbench at the commit in deps.toml beside this file, runs
nixlbench between GPU memory and a file on the test drive through the GDS and
the OPENDS plugin, reads and writes, and writes the records to
cijoe-output-bench/file-transfer-nixl/. The files are removed and the stack
brought down afterwards, also when a step fails. report.py beside this file
renders the table.

A record holds the rows nixlbench prints, one per block size, in the shape
cijoe-scripts/bench_run.py writes, so scripts/bench/results.py bundles it.
"""

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))

from _helpers import CONFIGS, ROOT, fail, ok

TASK = str(HERE.relative_to(ROOT) / "bench.yaml")
DEPS = str(HERE.relative_to(ROOT) / "deps.toml")
OUT = "cijoe-output-bench/file-transfer-nixl"

LEGS = ["gds_read", "gds_write", "opends_read", "opends_write"]
STEPS = ["check_stack_down", "cpu_governor", "load_nvidia_fs", "meta",
         "build", "bind_nvme", "mount", "bench_gds_read", "bench_gds_write",
         "homi_stack_up", "bench_opends_read", "bench_opends_write"]
TEARDOWN = ["remove_files", "homi_stack_down", "cpu_governor_restore"]
ENV_KEYS = ("hostname", "kernel", "kernel_cmdline", "cpu_model",
            "cpu_governor", "cuda", "nvme_bdf", "nvme_model", "nvme_link",
            "fs", "gpu_model", "hugepages_2m")
# block size, batch size, GB/s, then seven times in microseconds
ROW = re.compile(r"^(\d+) +(\d+) +([0-9.]+)" + r" +([0-9.]+)" * 7 + r" *$",
                 re.MULTILINE)
OPTIONS = {"pipeline_depth": "Pipeline depth", "num_iter": "Num iter",
           "large_blk_iter_ftr": "Large block iter factor",
           "total_buffer_size": "Total buffer size",
           "start_block_size": "Start block size",
           "max_block_size": "Max block size"}


def cijoe(out, steps):
    return subprocess.run(
        ["cijoe", "-m", "-s", "-o", out, *CONFIGS, "-c", DEPS, TASK, *steps],
        cwd=ROOT,
    ).returncode


def option(text, label):
    """One value of the configuration nixlbench prints before it runs."""
    found = re.search(rf"^{label} \(--\w+=N\) *: (\d+)$", text, re.MULTILINE)
    return int(found.group(1))


def rows(text):
    """The result rows of one nixlbench run, in the order it printed them."""
    return [{"block_size": int(m[1]), "batch_size": int(m[2]),
             "gb_per_s": float(m[3]), "avg_tx_us": float(m[9]),
             "p99_tx_us": float(m[10])} for m in ROW.finditer(text)]


def write_records(out):
    """Turn the output of the bench steps into history.jsonl records.

    Returns the legs that have no record: a leg that did not get through
    every block size has none.
    """
    artifacts = out / "artifacts"
    meta = json.loads((artifacts / "meta.json").read_text())
    with open(HERE / "deps.toml", "rb") as f:
        pins = tomllib.load(f)["nixl"]
    bad = []
    for leg in LEGS:
        text = "".join(p.read_text(errors="replace") for step in
                       sorted(out.glob(f"[0-9]*_bench_{leg}"))
                       for p in sorted(step.glob("cmd_*.output")))
        try:
            config = {k: option(text, label) for k, label in OPTIONS.items()}
        except AttributeError:
            bad.append(leg)
            continue
        result = rows(text)
        sizes = []
        size = config["start_block_size"]
        while size <= config["max_block_size"]:
            sizes.append(size)
            size *= 2
        if [r["block_size"] for r in result] != sizes:
            bad.append(leg)
            continue
        plugin, op = leg.split("_")
        raw = artifacts / f"nixlbench_{leg}.log"
        raw.write_text(text)
        record = {
            "schema_version": 3,
            "run_id": f"{meta['timestamp']}-{meta['hostname']}",
            "run_timestamp": meta["timestamp"],
            "opends": {"sha": meta.get("commit_sha", ""),
                       "dirty": meta.get("dirty", False)},
            "deps": meta.get("deps", {}),
            "env": {k: meta.get(k) for k in ENV_KEYS},
            "ci": meta.get("ci"),
            "config": {
                "backend": "nixl",
                "dataset": "nixlbench",
                "mode": leg,
                "plugin": plugin.upper(),
                "op": op,
                "batch_size": result[0]["batch_size"],
                **config,
                "nixl_sha": pins["repository"]["ref"],
            },
            "result": {"rows": result},
            "raw_log": raw.name,
        }
        with (artifacts / "history.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
    return bad


def main():
    rc = cijoe(OUT, STEPS)
    bad = []
    # No meta.json: check_stack_down failed, and a stack that was up before
    # the run is not this run's to take down.
    if (ROOT / OUT / "artifacts" / "meta.json").is_file():
        bad = write_records(ROOT / OUT)
        cijoe(f"{OUT}/_teardown", TEARDOWN)
    if rc:
        fail(f"{TASK} (rc={rc})")
        sys.exit(rc)
    if bad:
        fail(f"{TASK}: no complete result for {', '.join(bad)}")
        sys.exit(1)
    ok("file-transfer-nixl")


if __name__ == "__main__":
    main()
