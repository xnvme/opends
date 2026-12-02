# File transfers with NIXL

Measures how fast NIXL moves data between GPU memory and a file on one NVMe
drive, through its `GDS` plugin on NVIDIA cuFile and through an `OPENDS`
plugin on OpenDS. The benchmark is NIXL's own, `nixlbench`. The `OPENDS`
plugin comes from a fork of NIXL. OpenDS itself does not depend on NIXL; only
this benchmark fetches it.

`deps.toml` pins what is measured: the NIXL commit. NIXL's build fetches the
libraries it has wrap files for, at the versions those pin, where the target
does not have them.

## What a run does

`run.py` builds NIXL and `nixlbench` at the pinned commit, the `OPENDS` plugin
against the installed OpenDS, into a prefix of their own under the build
root. It runs `nixlbench` four times, a read and a write for each plugin.
`GDS` runs while the kernel `nvme` driver owns the drive, with nvidia-fs
loaded. Then the HOMI stack comes up and `OPENDS` runs. Then the files are
removed and the stack brought down.

A run of `nixlbench` goes through the block sizes from 64 KiB to 16 MiB. At
each one it posts requests of 8 blocks and keeps 4 requests in flight, for
1008 requests after 112 to warm up, or 63 after 7 above 1 MiB, which are its
defaults. The buffer is 2 GiB of GPU memory and the file is as large.
`nixlbench` makes the file and fills it through the kernel before it
measures, so a write lands in blocks the file already has. After each block
size it compares what arrived with what was sent; a mismatch fails the run.

A run of `nixlbench` moves 133 GiB, so the two write runs write 267 GiB to
the drive.

Each run prints the GPU's performance state and PCIe link generation before
and after, as `gpu_link_before` and `gpu_link_after`. NIXL moves the data by
DMA and starts no kernel, and a GPU that sees no work can lower its link
speed during a run.

## Run it

With OpenDS installed on the target as for the other benchmarks:

```sh
benchmarks/file-transfer-nixl/run.py
benchmarks/file-transfer-nixl/report.py
```

The records land in `cijoe-output-bench/file-transfer-nixl/`, the table in
`cijoe-output-bench/report.md`. In CI the `bench-file-transfer-nixl` label
runs both.

The target needs what NIXL and `nixlbench` build with and do not fetch: the
CUDA toolkit with cuFile, and the Python headers (`python3-dev` on Ubuntu).
