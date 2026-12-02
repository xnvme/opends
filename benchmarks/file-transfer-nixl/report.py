#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Render the NIXL file transfer records into report.md.

Reads the nixl records under the bench output dir and writes one row per
block size with the rate nixlbench reports for each plugin and direction.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))

from _helpers import ROOT, fail, iter_history, ok

LEGS = (("opends_read", "OPENDS read"), ("gds_read", "GDS read"),
        ("opends_write", "OPENDS write"), ("gds_write", "GDS write"))


def _size(nbytes):
    for unit, shift in (("MiB", 20), ("KiB", 10)):
        if nbytes >= 1 << shift and nbytes % (1 << shift) == 0:
            return f"{nbytes >> shift} {unit}"
    return f"{nbytes} B"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("in_dir", nargs="?", default="cijoe-output-bench",
                    help="Bench output dir (default: cijoe-output-bench); "
                         "report.md is written into it")
    a = ap.parse_args()
    in_dir = Path(a.in_dir) if Path(a.in_dir).is_absolute() else ROOT / a.in_dir

    records = {}
    for _, path in iter_history([in_dir]):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("config", {}).get("backend") == "nixl":
                records[rec["config"]["mode"]] = rec
    if not records:
        fail(f"no nixl records under {in_dir}")
        sys.exit(1)

    legs = [(leg, title) for leg, title in LEGS if leg in records]
    cfg = records[legs[0][0]]["config"]
    # nixlbench prints GB/s, the other reports of this repository are in MiB/s
    rates = {leg: {r["block_size"]: r["gb_per_s"] * 1e9 / (1 << 20)
                   for r in records[leg]["result"]["rows"]}
             for leg, _ in legs}
    md = ["## File transfers with NIXL", "",
          f"`nixlbench`, NIXL `{cfg['nixl_sha'][:7]}`, between GPU memory and "
          f"one file, {cfg['batch_size']} blocks in a request and "
          f"{cfg['pipeline_depth']} requests in flight. MiB/s.", "",
          "| Block size | " + " | ".join(title for _, title in legs) + " |",
          "|---|" + "---|" * len(legs)]
    for size in sorted({s for leg, _ in legs for s in rates[leg]}):
        cells = [f"{rates[leg][size]:.0f}" if size in rates[leg] else ""
                 for leg, _ in legs]
        md.append(f"| {_size(size)} | " + " | ".join(cells) + " |")
    (in_dir / "report.md").write_text("\n".join(md) + "\n")
    ok(f"report: {len(legs)} legs -> {in_dir / 'report.md'}")


if __name__ == "__main__":
    main()
