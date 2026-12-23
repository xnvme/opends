# SPDX-License-Identifier: BSD-3-Clause
"""Run a single filperf bench and stash its stdout as an artifact.

The artifact is the verbatim filperf output (CSV plus `--summary`
block) written to artifacts/<backend>_<data_dir>_<mode>.log.

Each bench run runs filperf under `prlimit --nofile`. nofile is
required for opends and harmless elsewhere. cufile runs get a cold-cache `drop_caches`; opends
reads files on the HOMI/qublk mount via DMA into GPU memory, so the
kernel page cache is irrelevant. The mode selects the filperf backend:
opends, opends-stream or opends-async, and cufile or cufile-stream.
"""

import json
import logging as log
import os
import re
from pathlib import Path

NOFILE = 1048576

MODE_SUFFIX = {"sync": "", "stream": "-stream", "async": "-async"}

SUMMARY_FIELDS = {
    "Total time": "total_time_s",
    "Prep time": "prep_time_s",
    "IO time": "io_time_s",
    "File/s": "files_per_s",
    "MiB/s": "mib_s",
    "IOPS": "iops",
    "Number of IOs": "num_ios",
}


INT_FIELDS = {"num_ios"}


def _parse_summary(text):
    out = {}
    for label, field in SUMMARY_FIELDS.items():
        m = re.search(rf"^\s*{re.escape(label)}:\s*([0-9.]+)\s*$", text, re.MULTILINE)
        if m:
            out[field] = int(float(m.group(1))) if field in INT_FIELDS \
                else float(m.group(1))
    return out


def _append_record(cijoe, args, log_name, text, workers_per_drive, queue_depth,
                   cpu_mask, assume_aligned_only, idle_spin, busy_spin,
                   read_admission, error=None):
    artifacts = Path(cijoe.output_path) / "artifacts"
    meta_path = artifacts / "meta.json"
    if not meta_path.is_file():
        log.warning("no meta.json; skipping history record")
        return
    meta = json.loads(meta_path.read_text())
    opends = args.backend == "opends"
    env_keys = ("hostname", "kernel", "kernel_cmdline", "cpu_model",
                "cpu_governor", "cuda", "nvme_bdf", "nvme_model", "nvme_link",
                "fs", "gpu_model", "hugepages_2m")
    record = {
        "schema_version": 4,
        "run_id": f"{meta['timestamp']}-{meta['hostname']}",
        "run_timestamp": meta["timestamp"],
        "opends": {"sha": meta.get("commit_sha", ""),
                   "dirty": meta.get("dirty", False)},
        "deps": meta.get("deps", {}),
        "env": {k: meta.get(k) for k in env_keys},
        "ci": meta.get("ci"),
        "config": {
            "backend": args.backend,
            "dataset": args.data_dir,
            "mode": args.mode,
            "cold_cache": True,
            "batches": args.batches,
            "batch_size": args.batch_size,
            "workers_per_drive": int(workers_per_drive)
            if opends and workers_per_drive else None,
            "queue_depth": int(queue_depth) if opends and queue_depth else None,
            "cpu_mask": cpu_mask if opends and cpu_mask else None,
            "assume_aligned_only": bool(assume_aligned_only) if opends else None,
            "idle_spin_us": int(idle_spin) if opends and idle_spin is not None
            else None,
            "busy_spin": bool(busy_spin) if opends else None,
            "read_admission": int(not read_admission.startswith("0"))
            if opends and read_admission else None,
            "n": 1,
        },
        "result": _parse_summary(text),
        "raw_log": log_name,
    }
    if error is not None:
        record["error"] = error
    with (artifacts / "history.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")


def _override(env, data_dir, default):
    """Per-dataset override of a leg's number from env ("ds=N,ds=N"):
    OPENDS_BENCH_BATCHES for the batches, OPENDS_BENCH_BATCH_SIZE for their size.

    Returns None (fails the step) on a matching entry whose count is not
    a positive integer.
    """
    spec = os.environ.get(env, "")
    for item in spec.split(","):
        ds, _, n = item.partition("=")
        if ds.strip() == data_dir and n.strip():
            if not n.strip().isdigit() or int(n) == 0:
                log.error(f"{env}: {item.strip()!r} is not "
                          "<dataset>=<positive integer>")
                return None
            return int(n)
    return default


def add_args(parser):
    parser.add_argument("--backend", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--batches", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--mnt", default="")
    parser.add_argument("--mode", choices=list(MODE_SUFFIX), default="sync")


def _gpu_workers(spec):
    """The GPU count of an OPENDS_AISIO_WORKERS_PER_DRIVE value, or None."""
    for item in (spec or "").split(","):
        key, _, count = item.partition("=")
        if key.startswith("gpu"):
            return count
    return None


def main(args, cijoe):
    args.batches = _override("OPENDS_BENCH_BATCHES", args.data_dir, args.batches)
    args.batch_size = _override("OPENDS_BENCH_BATCH_SIZE", args.data_dir,
                                args.batch_size)
    if args.batches is None or args.batch_size is None:
        return 1
    workers = os.environ.get("OPENDS_AISIO_WORKERS_PER_DRIVE")
    workers_per_drive = _gpu_workers(workers)
    queue_depth = os.environ.get("OPENDS_AISIO_QUEUE_DEPTH")
    cpu_mask = os.environ.get("OPENDS_AISIO_CPU_MASK")
    aligned = os.environ.get("OPENDS_AISIO_ASSUME_ALIGNED_ONLY")
    assume_aligned_only = bool(aligned and aligned != "0")
    spin = os.environ.get("OPENDS_AISIO_IDLE_SPIN")
    busy_spin = spin == "busy"
    idle_spin = None if busy_spin else spin
    admission = os.environ.get("OPENDS_AISIO_READ_ADMISSION")
    knobs = (f" workers_per_drive={workers_per_drive}"
             f" queue_depth={queue_depth} cpu_mask={cpu_mask}"
             f" assume_aligned_only={int(assume_aligned_only)}"
             f" idle_spin={spin} read_admission={admission}"
             if args.backend == "opends" else "")
    print(f"--- {args.backend} {args.data_dir} {args.mode} "
          f"(batches={args.batches} batch_size={args.batch_size}{knobs}) ---",
          flush=True)
    repo = cijoe.getconf("test.repo_path")
    prefix = cijoe.getconf("deps.install_prefix", "/usr/local")
    env = ""
    extra = []
    mnt = args.mnt or cijoe.getconf("test.mount_point")
    if args.backend == "opends":
        # The homi id is what homi_stack_up.sh starts the stack with. filperf
        # hands it to the OpenDS driver, which joins the homi group and maps
        # the files under a lease on the mount. Without an index name filperf
        # lists the dataset from the directory, as it does for cufile.
        extra = ["--homi-id 1"]
        env += f"OPENDS_HOMI_MNT='{mnt}' "
        if workers:
            env += f"OPENDS_AISIO_WORKERS_PER_DRIVE='{workers}' "
        if queue_depth:
            env += f"OPENDS_AISIO_QUEUE_DEPTH='{queue_depth}' "
        if cpu_mask:
            env += f"OPENDS_AISIO_CPU_MASK='{cpu_mask}' "
        if assume_aligned_only:
            env += "OPENDS_AISIO_ASSUME_ALIGNED_ONLY='1' "
        if spin:
            env += f"OPENDS_AISIO_IDLE_SPIN='{spin}' "
        if admission:
            env += f"OPENDS_AISIO_READ_ADMISSION='{admission}' "

    filperf = [
        f"{env}prlimit --nofile={NOFILE}:{NOFILE} --",
        "filperf",
        f"--backend {args.backend}{MODE_SUFFIX[args.mode]}",
        f"--data-dir '{mnt}/{args.data_dir}'",
        f"--batches {args.batches} --batch-size {args.batch_size}",
        *extra,
        "--summary",
    ]

    cmd = (f". '{repo}/tasks/steps/install_prefix.sh' '{prefix}'\n"
           "echo 3 > /proc/sys/vm/drop_caches\n" + " \\\n  ".join(filperf))
    err, state = cijoe.run(cmd)
    # assume_aligned_only rejects any read with a sub-LBA tail, so a dataset
    # whose files are not LBA-multiples fails by construction. Record it and
    # let the sweep reach the datasets that do qualify.
    if err and not assume_aligned_only:
        return err

    out = (Path(cijoe.output_path) / "artifacts"
           / f"{args.backend}_{args.data_dir}_{args.mode}.log")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(state.output())
    log.info(f"wrote {out}")
    _append_record(cijoe, args, out.name, state.output(), workers_per_drive,
                   queue_depth, cpu_mask, assume_aligned_only, idle_spin,
                   busy_spin, admission,
                   error=f"filperf rc={err}" if err else None)
    if err:
        log.warning(f"{args.data_dir}/{args.mode}: filperf rc={err} under "
                    f"assume_aligned_only; recorded and continuing")
    return 0
