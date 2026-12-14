# Continuous integration

One workflow, `.github/workflows/ci.yml`, whose hardware jobs share
their steps through `run-on-nvme-cuda.yml`. The `lint` and `test-ref` jobs run
on GitHub-hosted runners for every push to main and every pull request,
and both are intended as required checks.

`lint` runs `scripts/lint_check.py` (clang-format 18, pinned by the
ubuntu-24.04 image).

`test-ref` builds without CUDA, so only the ref backend and its tests
are compiled, then runs the ref test binaries against a pattern file in
the build directory and the Python binding tests under `python/tests`.

The cufile and aisio backends need CUDA, the pinned dependency stack
and a machine with an NVMe device and a GPU with dma-buf P2P support,
so the hosted jobs do not cover them. Their suite runs on a self-hosted
runner behind the `test-full` label, and the benchmarks behind the
`bench` labels, as described below. Without a label those checks are
skipped, and the manual flow in the README (`rsync.py`, `build.py`,
`run_tests.py` against a configured target) remains available.

The aisio backend on ROCm has a check of its own, `test-rocm`, behind the
label of that name. It needs no hardware, see "The ROCm check" below.

## Hardware checks

The `test-full` check runs the full test suite, aisio included, on a
hardware machine. It is opt-in per PR.

A maintainer puts the `test-full` label on the PR. The label starts a
`test-full / nvme-cuda` check. The check waits for the hosted `lint` and
`test-ref` jobs. When they pass, the job runs on the hardware
machine's persistent runner. The job first queues for the machine's
labgrid place as `gh-run-<run id>-<job>`, printing who holds it, and
waits up to a day; each job's timeout is its run budget plus that day.
It then checks that the stack is down: no HOMI process running,
nothing mounted over ublk, and the NVMe controller on the kernel
driver, or on `vfio-pci` or `uio_pci_generic` with no process that has
it open.
Otherwise the job fails before it installs anything, names what is in
the way, and leaves the machine alone. The place is given back when
the job ends, cancelled or not. Someone who needs the machine while a
job waits or runs cancels the run and re-runs it afterwards. The check
is required, so a labeled PR cannot merge before the suite passes. A
new push or a label change cancels the superseded run, queued or
mid-suite, and starts a fresh one.

The job runs the PR's own workflow and scripts as root on the machine.
The label is the only gate, and it stays on the PR, so later pushes by
the author run on the hardware without another look. The machine is
therefore sacrificial: it holds no credentials and nothing trusts it.
GitHub's setting for workflows from fork pull requests, which can
require approval for outside collaborators, covers these jobs like the
hosted ones.

The job checks out the PR on the machine. It drives the hardware
through cijoe over a local SSH loop (`root@localhost`). This is the
same rsync/build/run_tests flow as manual development (the quick
start in the README). The full log lands on the workflow run.

The bench labels work the same way, except that a bench job waits for
`test-full` and is skipped when that one fails; without the `test-full`
label it runs on its own. `bench` runs one leg at the default knobs,
`bench-sweep` runs the standard sweep (`scripts/bench/sweep.toml`), and
`bench-full-sweep` runs the whole knob cross product. `bench-cufile`
runs the `bench` leg and, before it, the same datasets through NVIDIA
cuFile, so its report has the cuFile-vs-OpenDS table.
`bench-model-load-llama-cpp` runs the benchmark in
`benchmarks/model-load-llama-cpp`, which builds llama.cpp and downloads its
model on first use. `bench-kv-cache-lmcache` runs the benchmark in
`benchmarks/kv-cache-lmcache`, which installs LMCache into a venv on first
use. `bench-file-transfer-nixl` runs the benchmark in
`benchmarks/file-transfer-nixl`, which builds NIXL and its `nixlbench`.
Every job uploads its cijoe output as a workflow
artifact on the run. A bench job that ran its legs also uploads
`results-<job>`: `results.json` with the run's provenance, every
record, the raw filperf logs and the report, and `report.md` beside it,
so a collector fetches one artifact per job. The reference datasets
must already be present on the machine. The suite removes its files at
the end of a run.

### A job on another machine

`scripts/cijoe_job.py <host> <job>` runs one of these jobs on a machine
of choice, from a checkout on a workstation. It is for checking a change
on a machine other than the CI's, so that nothing is tuned to that one
machine. cijoe drives the machine over ssh, as in the README's manual
flow, through the steps that `run-on-nvme-cuda.yml` has for the job: the
sync, the stack check, the dependency and OpenDS builds, the job, its
report and its results bundle, and the teardown, which also runs when a
step failed or the run was interrupted. A command after the job runs in
place of the job's own, for example a bench narrowed to one dataset or
to some knob values.

`<host>` names a config pair in `~/.config/opends-ci/<host>/`: a
`transport.toml` as `configs/transport.toml.example`, with the machine's
address, a key that logs in to root there and `fail_fast` as the example
has it, and a `test.toml` with the machine's `nvme_bdf` and `mount_point`.
A machine with more drives to test on lists them in `more_nvme_bdfs` and
`more_mount_points`, as `configs/test.toml.example` shows. The test on
several drives then runs, and without them its steps do nothing:

```sh
scripts/cijoe_job.py <host> test-full \
  "scripts/run_tests.py --backend aisio --test multi_device"
```

Alone it runs on a machine whose drives never go to the kernel driver,
which the rest of `test-full` needs.

The run keeps nothing on the machine, so that it measures the commit and
its pins and nothing a run before it left. Every path of the job is in
one directory under `/tmp` there, `/tmp/opends-run`, which goes when the
job has ended. A run stops at the start when the directory is there. A
model that the job's benchmark names comes from `~/.cache/opends-bench/`
on the workstation, where it is downloaded once, unless the machine has
it in `/var/cache/opends-bench/`. Before the job `scripts/host_check.py`
asks the machine for what the README requires and stops when something
is not met. After it `scripts/host_state.py` compares the machine with
how it was: the loaded modules, the drive's driver, the mounts, the
hugepages, the governors, the GPU's persistence mode, and the files of
the directories a build or a run could write to. For a job whose stack
came up and went down again, it unloads the modules the run loaded,
mounts the datasets when the job unmounted them, and puts `/run/homi`
back. Anything else that differs it names and leaves, and the run then
ends with status 3. The bundle and the logs end in
`~/opends-runs/<host>/`.

The script takes no lease and uploads nothing: hold the machine
yourself. When the stack is still up at the end, the drive is not back
on its driver, or the machine does not answer, the script touches
nothing there: the steps that end a stack need the directory and
`/run/homi`. Run
`/tmp/opends-run/src/opends/tasks/steps/homi_stack_down.sh <BDF>` there,
with the drives of the config as one comma-separated list, then remove the
directory. `not-as-found.txt` beside the logs lists what else differs. On
a machine that keeps its drive on `vfio-pci` or `uio_pci_generic`, the
opends bench runs and leaves the drive there. A job that needs the kernel
driver stops at the step that binds it. The workstation needs cijoe and an
rsync of 3.2.3 or newer, and the machine needs step 1 of "Runner machine"
below. A record of such a run has no `ci` block.

`scripts/tests` runs the script against stub commands in the `test-ref`
job.

## The ROCm check

The `test-rocm` label starts the `test-rocm` check, which runs
`scripts/test_rocm.py`. The script starts the host container of
[xnvme-devenv](https://github.com/xnvme/xnvme-devenv) and boots the guest
of the devenv's `compute-node-emulated` rig in the container. The guest
has Ubuntu with ROCm, QEMU's NVMe controller, and rocjitsu's emulated AMD
GPU behind the same PCIe switch. In the guest the script builds xNVMe
with its HIP backend, xal and OpenDS with
`accel_backend=rocm`, brings the homi stack up on the emulated controller,
and runs the aisio tests that meson builds for ROCm, through the tasks of
the hardware suite. `configs/rocm-guest-test.toml` holds the build options
and the paths in the guest, and the workflow pins the xnvme-devenv release.
Before the stack comes up, the job replaces the guest image's
`dmabuf_import` module by one built from the uPCIe commit that the same
file pins. The image's module returns the addresses of a buffer it pinned
before the buffer's fences have signalled, and the first reads into a
buffer that was just registered then came back wrong in some runs.

The check proves that the ROCm build works and moves the right bytes. It
says nothing about performance, and nothing in it has run on an AMD card.
The tests call the CUDA API, so `tests/hip/cuda.h` gives HIP's calls the
CUDA names.
Every aisio test of `run_tests.py` runs except the Python one and the
known issue below, and every step runs even after one has failed, so one
run shows all that fails.

The check is not green yet, for a reason outside OpenDS: one
`stream_write` case registers a buffer of 2 GiB, and the stream it creates
next gets no memory. The guest's kernel, 7.3.0, counts a registered buffer
twice against the VRAM of its process, which leaves nothing of 4 GiB.
Linux counts it once since 16df12d7158f ("amdkfd: Fix memory availability
double accounting of kfd pinned objects").

The guest's amdgpu uses as much VRAM as the emulated GPU's aperture, 2 GiB
in the rig's own config, where one `stream_write` case allocates 2 GiB at
once. So the job starts rocjitsu with the aperture `vram_aperture_bytes`
of `configs/rocm-guest-test.toml`, 4 GiB, and sets `vramlimit` of the
guest's amdgpu to the same before the GPU is plugged. The two have to
match, so that all of VRAM is CPU-visible. With 8 GiB or more the GPU does
not come up in the guest.

`register_large` is a known issue and is not run. It allocates 8 GiB at
once, and the GPU did not come up in the guest with an aperture of 8 GiB
or of 16 GiB. `KNOWN_ISSUES` in `scripts/test_rocm.py` lists what is left out
and why, and every run of the job shows it as a warning.

The job uses no device of the machine. The job takes a few minutes
after the wait, once the images are there. The guest image, 6 GB, is
downloaded into `~/.cache/xnvme-devenv` on first use and kept, and docker
pulls the host image, 9 GB, on first use.

To run the check by hand on a machine with docker and KVM:

    git clone --branch v0.16.0 https://github.com/xnvme/xnvme-devenv
    scripts/test_rocm.py

### Repository setup

One-time GitHub configuration on the repository the workflow runs in:

1. Create the `test-full`, `test-rocm`, `bench`, `bench-cufile`,
   `bench-sweep`, `bench-full-sweep`, `bench-model-load-llama-cpp`,
   `bench-kv-cache-lmcache` and `bench-file-transfer-nixl` labels.
2. Add the nine checks, `test-full / nvme-cuda`, `test-rocm`,
   `bench / nvme-cuda`, `bench-cufile / nvme-cuda`,
   `bench-sweep / nvme-cuda`, `bench-full-sweep / nvme-cuda`,
   `bench-model-load-llama-cpp / nvme-cuda`,
   `bench-kv-cache-lmcache / nvme-cuda` and
   `bench-file-transfer-nixl / nvme-cuda`, to the
   required status checks. A skipped check satisfies the requirement,
   so unlabeled PRs are unaffected.

### Runner machine

One-time setup on the hardware machine, as an unprivileged user:

1. Provision the machine as "Getting started" in the README says.
   Populate the reference datasets for bench.
2. Install the GitHub Actions runner under `~/actions-runner`.
   Register it with an extra `nvme-cuda` label. Install it as a
   service (`sudo ./svc.sh install <user> && sudo ./svc.sh start`) and
   leave it running: GitHub deletes the registration of a runner that
   has not connected for 14 days. The stack check, not a stopped
   service, is what keeps a labeled run off a machine in use.
3. Create the local SSH loop: Make a passphrase-less key pair for the
   runner user and authorize it for `root@localhost`.
4. Copy `configs/{test,transport}.toml.example` to
   `~/.config/opends-ci/{test,transport}.toml` and fill them in. Set
   `localhost` as the hostname. Use a `repo_path`, a `build_dir`, a
   `deps.src_root`, a `deps.build_root` and a `deps.install_prefix`
   dedicated to CI: a job deletes and clones the dependency checkouts
   afresh, and installs nothing into /usr/local; homi's install still
   writes its unit to /usr/lib/systemd and its default config to
   /etc/homi. The workflow copies the files into the checkout.
5. Install cijoe and the python dependencies of `scripts/` for the
   runner user. `config.sh` records the PATH of the shell that runs it
   in the runner's `.path`, so configure from a shell that finds them.
6. Check that rsync on the machine is 3.2.3 or newer: `scripts/rsync.py`
   passes `--mkpath`.
7. Install [labgrid](https://labgrid.readthedocs.io/), run
   `labgrid-coordinator` as a service bound to localhost, and create a
   place for the machine. Put `LG_PLACE=<place>` in the runner's
   `.env`. Everyone who uses the machine acquires that place first;
   the job queues for it with a reservation and gives it back with
   `release-from`.
8. For the ROCm check, install docker, let the runner user run it, and
   check that the user may open `/dev/kvm`. The job keeps the guest
   image in the user's `~/.cache/xnvme-devenv`.
