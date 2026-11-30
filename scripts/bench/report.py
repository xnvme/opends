#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Pivot bench/sweep history.jsonl into comparison tables and a plot.

Reads every history.jsonl under the input dirs (one record per leg, written by
cijoe-scripts/bench_run.py) and, per opends (dataset, mode), renders a MiB/s
matrix over (workers_per_drive x queue_depth). Legs run with
OPENDS_AISIO_ASSUME_ALIGNED_ONLY=1, a non-default OPENDS_AISIO_IDLE_SPIN or
OPENDS_AISIO_READ_ADMISSION=0 get their own sections rather than sharing
those cells, and stay out of the plot. When cufile legs are present among the
records, also renders a cuFile-vs-OpenDS table per (queue_depth,
workers_per_drive) point. Writes report.md and sweep.csv (all backends) to the output dir, plus
report.png unless --no-plot (needs matplotlib).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _helpers import ROOT, iter_history, ok

SHIPPED_KNOBS = {"assume_aligned_only": 0, "idle_spin_us": 200,
                 "busy_spin": 0, "read_admission": 1}

# The lines run from light for the fewest workers to dark for the most.
# The other colors are the plot's background, text and grid.
RAMP_LIGHT = (0x86, 0xb6, 0xef)
RAMP_DARK = (0x0d, 0x36, 0x6b)
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

MODE_ROWS = ("async", "stream", "sync")


def _records(in_dirs):
    for _, hist in iter_history(in_dirs):
        for line in hist.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("schema_version", 1) < 2:
                cfg = rec.get("config", {})
                if cfg.get("mode") == "async":
                    cfg["mode"] = "stream"
            yield rec


def _collect(in_dirs):
    # (dataset, mode) -> {(workers_per_drive, queue_depth): mib_s}
    grids = {}
    aligned = {}        # same, for OPENDS_AISIO_ASSUME_ALIGNED_ONLY=1 legs
    variants = {}       # knob label -> same, for other non-default knobs
    cufile = {}         # (dataset, mode) -> mib_s
    rows = []
    workers_seen, depths_seen = set(), set()
    for rec in _records(in_dirs):
        cfg = rec.get("config", {})
        res = rec.get("result", {})
        t, q = cfg.get("workers_per_drive"), cfg.get("queue_depth")
        aa = cfg.get("assume_aligned_only")
        spin = cfg.get("idle_spin_us")
        busy = cfg.get("busy_spin")
        admission = cfg.get("read_admission")
        rows.append({"backend": cfg.get("backend"),
                     "dataset": cfg.get("dataset"), "mode": cfg.get("mode"),
                     "workers_per_drive": t, "queue_depth": q,
                     "assume_aligned_only": int(bool(aa)),
                     "idle_spin_us": spin, "busy_spin": int(bool(busy)),
                     "read_admission": admission,
                     "mib_s": res.get("mib_s"), "iops": res.get("iops"),
                     "error": rec.get("error")})
        if cfg.get("backend") == "opends":
            knobs = {"assume_aligned_only": int(bool(aa)),
                     "idle_spin_us": spin,
                     "busy_spin": int(bool(busy)),
                     "read_admission": admission}
            parts = [f"{k}={v}" for k, v in knobs.items()
                     if v is not None and v != SHIPPED_KNOBS[k]]
            if not parts:
                dst = grids
            elif parts == ["assume_aligned_only=1"]:
                dst = aligned
            else:
                dst = variants.setdefault(", ".join(parts), {})
            dst.setdefault((cfg.get("dataset"), cfg.get("mode")), {})[
                (t, q)] = res.get("mib_s")
            workers_seen.add(t)
            depths_seen.add(q)
        elif cfg.get("backend") == "cufile":
            key = (cfg.get("dataset"), cfg.get("mode"))
            if key in cufile:
                print(f"warning: multiple cufile records for "
                      f"{key[0]}/{key[1]}; keeping the last", file=sys.stderr)
            cufile[key] = res.get("mib_s")
    workers = sorted(x for x in workers_seen if x is not None)
    depths = sorted(x for x in depths_seen if x is not None)
    return grids, aligned, variants, cufile, rows, workers, depths


def _pivot_md(ds, mode, grid, workers, depths):
    lines = [f"### {ds} / {mode} (MiB/s)", ""]
    lines.append("| workers_per_drive \\ queue_depth | "
                 + " | ".join(str(q) for q in depths) + " |")
    lines.append("|" + "---|" * (len(depths) + 1))
    for t in workers:
        cells = [f"{grid[(t, q)]:.0f}" if grid.get((t, q)) is not None else "-"
                 for q in depths]
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _compare_md(grids, cufile, workers, depths):
    keys = sorted(grids, key=lambda k: (k[0] or "", k[1] or ""))
    lines = []
    for q in depths:
        for t in workers:
            body = []
            for ds, mode in keys:
                o = grids[(ds, mode)].get((t, q))
                if o is None:
                    continue
                g = cufile.get((ds, mode))
                body.append(f"| {ds} | {mode} | "
                            + (f"{g:.0f}" if g else "-")
                            + f" | {o:.0f} | "
                            + (f"{o / g:.2f}" if g else "-") + " |")
            if not body:
                continue
            lines += [f"### queue_depth={q}, workers_per_drive={t}", "",
                      "| Dataset | Mode | cuFile (MiB/s) | OpenDS (MiB/s) | "
                      "Speedup |",
                      "|---|---|---|---|---|"]
            lines += body
            lines.append("")
    return lines


def _series(grid_wm):
    out = {}
    for (t, q), v in grid_wm.items():
        if t is not None and q is not None and v is not None:
            out.setdefault(t, {})[q] = v
    return {t: dict(sorted(d.items())) for t, d in out.items()}


def _ramp(workers):
    """Interpolate the blue ramp over the observed workers_per_drive values."""
    n = len(workers)
    out = {}
    for i, t in enumerate(workers):
        f = i / (n - 1) if n > 1 else 1.0
        out[t] = "#" + "".join(f"{round(a + (b - a) * f):02x}"
                               for a, b in zip(RAMP_LIGHT, RAMP_DARK))
    return out


def _plot(grids, workers, depths, dst, spec_mbs=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.ticker import MaxNLocator
    except ImportError:
        print("matplotlib not installed; skipping plot", file=sys.stderr)
        return False

    ramp = _ramp(workers)
    spec = spec_mbs * 1e6 / 2**20 if spec_mbs else None
    peak = max((v for g in grids.values() for v in g.values()
                if v is not None), default=0)
    top = 1.07 * max(peak, spec or 0) or 1000

    workloads = sorted({wl for wl, _ in grids})
    seen = {mode for _, mode in grids}
    modes = [m for m in MODE_ROWS if m in seen] or ["sync"]

    height = 2.9 * len(modes)
    fig, axes = plt.subplots(
        len(modes), len(workloads),
        figsize=(13, height), dpi=160,
        sharex=True, sharey=True, squeeze=False,
        facecolor=SURFACE,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=1 - 1.05 / height,
                        bottom=0.64 / height, hspace=0.22, wspace=0.10)

    for r, mode in enumerate(modes):
        for c, wl in enumerate(workloads):
            ax = axes[r][c]
            ax.set_facecolor(SURFACE)
            ax.set_xscale("log", base=2)
            ax.set_ylim(0, top)
            ax.set_xlim(0.85, 620)

            ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(BASELINE)
                ax.spines[side].set_linewidth(0.8)
            ax.tick_params(colors=INK_MUTED, labelsize=8, length=3,
                           width=0.8, labelcolor=INK_MUTED)
            ax.set_xticks([1, 8, 64, 512])
            ax.set_xticks(depths, minor=True)
            ax.xaxis.set_major_formatter(lambda v, _: f"{int(v)}")
            ax.xaxis.set_minor_formatter(lambda v, _: "")
            ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))

            if spec is not None:
                ax.axhline(spec, color=BASELINE, linewidth=0.8, zorder=1)

            for th, series in sorted(_series(grids.get((wl, mode), {})).items()):
                ax.plot(
                    list(series), list(series.values()),
                    color=ramp.get(th, INK_MUTED), linewidth=1.6,
                    marker="o", markersize=4.2,
                    markeredgecolor=SURFACE, markeredgewidth=0.7,
                    zorder=3,
                )

            if r == 0:
                ax.set_title(wl, fontsize=10.5, color=INK_PRIMARY, pad=8)
            if c == 0:
                ax.set_ylabel(f"{mode}\nMiB/s", fontsize=9,
                              color=INK_SECONDARY, labelpad=6)
            if r == len(modes) - 1:
                ax.set_xlabel("queue depth", fontsize=8.5, color=INK_MUTED)

    if spec is not None:
        axes[0][0].annotate(
            f"device spec seq. read ({spec_mbs:g} MB/s)",
            xy=(1, spec), xytext=(0, 4), textcoords="offset points",
            fontsize=7.5, color=INK_MUTED, va="bottom",
        )

    fig.suptitle("NVMe read throughput sweep", x=0.075,
                 y=1 - 0.145 / height,
                 ha="left", fontsize=14, color=INK_PRIMARY)
    fig.text(0.075, 1 - 0.551 / height,
             "MiB/s by queue depth and workers_per_drive, "
             + " vs ".join(modes) + ", per workload",
             fontsize=9.5, color=INK_SECONDARY)

    handles = [
        Line2D([], [], color=ramp[th], linewidth=1.6, marker="o",
               markersize=4.2, markeredgecolor=SURFACE, markeredgewidth=0.7,
               label=str(th))
        for th in workers
    ]
    fig.legend(
        handles=handles, title="workers_per_drive",
        loc="upper right", bbox_to_anchor=(0.985, 1 - 0.174 / height),
        ncol=4, frameon=False,
        fontsize=8.5, title_fontsize=8.5,
        labelcolor=INK_SECONDARY, alignment="right",
    ).get_title().set_color(INK_SECONDARY)

    fig.savefig(dst, facecolor=SURFACE)
    return True


def _resolve(dirs):
    return [d if d.is_absolute() else ROOT / d for d in (Path(x) for x in dirs)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="in_dirs", action="append", metavar="DIR",
                    help="Dir to scan for history.jsonl (recursive). "
                         "Repeatable. Default cijoe-output-bench.")
    ap.add_argument("--out", metavar="DIR",
                    help="Output dir for report.md/sweep.csv/report.png. "
                         "Default: first --in dir.")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--spec-mbs", type=float, metavar="MBS",
                    help="Device spec sequential-read MB/s; draws a reference "
                         "line in the plot. Default: no line.")
    a = ap.parse_args()

    in_dirs = _resolve(a.in_dirs or ["cijoe-output-bench"])
    out_dir = (Path(a.out) if a.out else in_dirs[0])
    out_dir.mkdir(parents=True, exist_ok=True)

    grids, aligned, variants, cufile, rows, workers, depths = _collect(in_dirs)
    if not rows:
        sys.exit("no history.jsonl records found under: "
                 + ", ".join(str(d) for d in in_dirs))

    md = []
    for (ds, mode), grid in sorted(grids.items(),
                                   key=lambda kv: (kv[0][0] or "",
                                                   kv[0][1] or "")):
        md += _pivot_md(ds, mode, grid, workers, depths)
    if aligned:
        md += ["## Aligned-only (OPENDS_AISIO_ASSUME_ALIGNED_ONLY=1)",
               "",
               "Datasets whose files are not LBA-multiples fail by "
               "construction and show as `-`.", ""]
        for (ds, mode), grid in sorted(aligned.items(),
                                       key=lambda kv: (kv[0][0] or "",
                                                       kv[0][1] or "")):
            md += _pivot_md(ds, mode, grid, workers, depths)
    for label in sorted(variants):
        md += [f"## {label}", ""]
        for (ds, mode), grid in sorted(variants[label].items(),
                                       key=lambda kv: (kv[0][0] or "",
                                                       kv[0][1] or "")):
            md += _pivot_md(ds, mode, grid, workers, depths)
    if cufile:
        md += ["## cuFile vs OpenDS", ""]
        md += _compare_md(grids, cufile, workers, depths)
    report = out_dir / "report.md"
    report.write_text("\n".join(md) + "\n")

    csv_path = out_dir / "sweep.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["backend", "dataset", "mode",
                                          "workers_per_drive", "queue_depth",
                                          "assume_aligned_only",
                                          "idle_spin_us", "busy_spin",
                                          "read_admission",
                                          "mib_s", "iops", "error"])
        w.writeheader()
        w.writerows(rows)

    outs = [report, csv_path]
    if not a.no_plot and grids:
        png = out_dir / "report.png"
        if _plot(grids, workers, depths, png, a.spec_mbs):
            outs.append(png)

    print("wrote " + ", ".join(str(p) for p in outs))
    ok("report")


if __name__ == "__main__":
    main()
