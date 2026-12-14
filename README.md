# OpenDS

Open source accelerator direct storage. Vendor-neutral API modeled on
NVIDIA's cuFile (GDS), powered by AiSIO for high-throughput PCIe P2P DMA from
NVMe straight into GPU memory.

## Basic example

```c
#define _GNU_SOURCE
#include <opends.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

int main(void)
{
    size_t size = 1024 * 1024;
    void *buf;

    cudaMalloc(&buf, size);
    opends_driver_open();
    opends_buf_register(buf, size, 0);

    int fd = open("/mnt/nvme/a.bin", O_RDONLY | O_DIRECT);
    opends_handle_t fh;
    opends_handle_register(&fh, fd);

    ssize_t n = opends_sync_read(fh, buf, size, 0, 0);
    printf("read %zd bytes\n", n);

    opends_handle_deregister(fh);
    close(fd);
    opends_buf_deregister(buf);
    cudaFree(buf);
    opends_driver_close();

    return 0;
}
```

`examples/` holds complete programs with error handling. `sync_read.c` reads a
file and checks the bytes against a kernel read, `async_read.c` reads two
files at once with the async API, and `stream_read.cu` enqueues a read, a
kernel over the bytes and a copy back on one CUDA stream.

## Getting started

### Requirements

NOTE: The [AiSIO](https://github.com/xnvme/aisio) guide sets all of this up on a
fresh Ubuntu installation.

- An NVIDIA GPU with the NVIDIA driver and the CUDA toolkit, `nvcc` on the
  `PATH`.
- In the BIOS setup:
  - Resizable BAR enabled, so that the GPU's BAR1 window covers all of its
    memory. Check with `nvidia-smi -q -d memory`.
  - ACS disabled.
- An NVMe drive that is not the boot disk, with an XFS file system that holds
  the files to read.
- The two kernel modules of [uPCIe](https://github.com/safl/upcie), from its
  `upcie-experimental-dkms` package in the version of the uPCIe that the
  pinned xNVMe builds, 0.12.1. `dmabuf_import` resolves the DMA addresses of
  GPU memory, and `iommu_map_pa` maps GPU memory for a drive behind the
  IOMMU.
- One of the two ways to attach the drive:
  - The IOMMU on, and the drive bound to `vfio-pci`. Where xNVMe's default
    vfio mode is refused, as on a 6.8 kernel, set
    `XNVME_UPCIE_VFIO_MODE=type1`.
  - The IOMMU off or in passthrough mode (`iommu=pt`), and the drive bound to
    `uio_pci_generic`.
- The `ublk_drv` kernel module.
- 1024 hugepages of 2 MiB, which are enough for the default settings.
- Meson, Ninja, a C11 compiler, Git and liburing, to build the dependencies.

### Build

xNVMe (2b33902f, on its main past v0.8.1), xal (v0.5.1) and OpenDS:

```sh
git clone https://github.com/xnvme/xnvme
cd xnvme
git checkout 2b33902fdf19bbf1fa83ef77c60ef0bf8833d83b
git submodule update --init --recursive
meson setup build
meson compile -C build
meson install -C build
cd ..

git clone https://github.com/xnvme/xal
cd xal
git checkout v0.5.1
git submodule update --init --recursive
meson setup build
meson compile -C build
meson install -C build
cd ..

git clone https://github.com/xnvme/opends
cd opends
meson setup build
meson compile -C build
meson install -C build
ldconfig
```

xNVMe brings the `homi` and `qublk` tools.

### Run

As root, in one terminal. Name the drive, its mount point and the driver that
will hold it:

```sh
export BDF=<pci-address>   # of the drive, as lspci -D prints it: 0000:01:00.0
export MNT=<mount-point>   # where its file system is mounted
export DRIVER=vfio-pci     # uio_pci_generic with the IOMMU off or in passthrough mode
```

Check the address twice. The next block takes that drive away from the
kernel, and it must not be the one the system runs from.

Take the drive from the kernel's NVMe driver and bind it to that driver, so
that xNVMe can open it:

```sh
umount $MNT
echo $BDF > /sys/bus/pci/drivers/nvme/unbind
echo 1 > /sys/bus/pci/devices/$BDF/reset
modprobe $DRIVER
modprobe ublk_drv
echo $DRIVER > /sys/bus/pci/devices/$BDF/driver_override
echo $BDF > /sys/bus/pci/drivers/$DRIVER/bind
```

Start `homi`, which holds the controller, and wait until it prints
`HOMI started successfully`:

```sh
# 512 MiB of host memory: room for qublk and for OpenDS
xnvme homi serve $BDF --homi-id 1 --be upcie --host-heap-size $((512 * 1024 * 1024)) &
```

Start `qublk`, which exports the drive as a block device for the file system,
and wait until it prints `/dev/ublkb0 ... ready`:

```sh
xnvme qublk serve $BDF --homi-id 1 --be upcie --nqueues 1 &
```

Mount the file system:

```sh
mount /dev/ublkb0 $MNT
```

Run your OpenDS application, with the variable that tells OpenDS where the
mount is. For example, from the OpenDS checkout, the example that reads a
file into GPU memory:

```sh
export OPENDS_HOMI_MNT=$MNT
build/sync_read_example $MNT/<file>
```

With several drives, name them all to `xnvme homi serve`, start one
`xnvme qublk serve` and mount one file system for each, and list the mounts
in `OPENDS_HOMI_MNT` in the order `xnvme homi status --homi-id 1` prints the
drives.

Stop the two in reverse order, and give the drive back to the kernel:

```sh
umount $MNT
kill %qublk; wait %qublk
kill %homi; wait %homi
echo $BDF > /sys/bus/pci/drivers/$DRIVER/unbind
echo > /sys/bus/pci/devices/$BDF/driver_override
echo $BDF > /sys/bus/pci/drivers/nvme/bind
```

`tasks/steps/homi_stack_up.sh` and `homi_stack_down.sh` do the same in one
call, with waits and checks. They bind the driver that fits the IOMMU's mode,
or the one `HOMI_NVME_DRIVER` names. A drive that is on `vfio-pci` or
`uio_pci_generic` already stays there, also after the stack is down. The
steps that need it on the kernel driver, as the tests and the cuFile legs
do, stop on such a drive.

## Backends

- **Reference** (`libopends_ref`): POSIX `pread`/`pwrite` on host buffers. No
  external dependencies. Serves as a correctness baseline and template for
  hardware-specific backends.
- **cuFile** (`libopends_cufile`): Wraps NVIDIA cuFile for GPUDirect Storage. Buffers
  are GPU memory allocated with `cudaMalloc` and registered via
  `cuFileBufRegister`. Requires CUDA toolkit and the cuFile (GDS) library. Built
  conditionally when both are found.
- **AiSIO** (`libopends_aisio`): PCIe P2P DMA between NVMe and GPU memory via
  [xNVMe](https://xnvme.io)'s `upcie-cuda` backend (no filesystem or kernel
  `nvme` driver in the read data path). Based on
  [AiSIO](https://github.com/xnvme/aisio). A homi server (an xNVMe tool) is
  the primary of an xNVMe multi-process group and holds the userspace NVMe
  controllers up. The driver joins that group as a secondary and allocates its
  own I/O queues. The driver takes its device set from the group's runtime:
  every device the server holds gets its own queues and I/O threads. File
  extents come from xal, which maps a registered file under a lease, on the
  file system mounted from the qublk-exported block device, and the mount
  that holds a file binds it to its device. Reads are P2P DMA, and so are
  writes inside the file's written extents; see Reads, writes and the lease
  below. A handle can also be a drive itself (raw block mode, below), with
  reads and writes as P2P DMA at namespace offsets. Requires xNVMe, xal, and
  the CUDA toolkit.

## OpenDS AiSIO configuration

The AiSIO backend reads its configuration from environment variables at
`opends_driver_open`. Values that are out of range, or not a number, fail
the open. The devices are not configured here: the driver takes them from
the multi-process runtime the homi server created, so the homi command line
is the only place that lists them. A group of more than 16 devices fails the
open. The exception is `OPENDS_AISIO_FABRICS`, which gives an NVMe-oF target
instead of a homi group.

- `OPENDS_HOMI_MNT`: Mountpoints of the filesystems on the devices the homi
  group holds, a comma-separated list paired with the runtime's device order,
  which `xnvme homi status` prints, so a mount path cannot hold a comma. The
  driver maps a registered file there, under a lease on the registered
  descriptor, and reads no index. The mount that holds a file binds it to its
  device. There is no default, and the open fails without it, except in raw
  block mode, where the registration of a file fails instead. In raw block
  mode an entry may also be empty, for a device with no filesystem. The open
  also fails when the file system at a mount is not the one on its device,
  told by the unique id of the file system. Two drives that hold copies of one
  file system have the same id and are not told apart.
- `OPENDS_AISIO_WORKERS_PER_DRIVE`: The I/O worker threads each drive runs,
  one count per memory. Each worker owns one NVMe queue on its drive.

  ```
  OPENDS_AISIO_WORKERS_PER_DRIVE=gpu0=1          # the default
  OPENDS_AISIO_WORKERS_PER_DRIVE=gpu0=4,cpu0=1
  OPENDS_AISIO_WORKERS_PER_DRIVE=gpu0=0,cpu0=2   # CPU memory only
  ```

  `gpu0` is CUDA device 0, the ordinal the process sees, and `cpu0` is
  CPU memory on NUMA node 0, the only node served for now. The second
  line runs four workers per drive for GPU buffers and one for CPU
  buffers, so four drives are twenty threads and twenty queues. `gpu`
  alone names the GPU of the context that is current at open, for
  launchers that share one environment across ranks. Any other ordinal
  fails the open until multi-GPU is supported. A dual-port drive is two
  controllers to the group and gets the workers twice.

  A count is 0 to 16, and 0 gives a memory no workers. A row has to name
  the GPU, so `cpu0=2` alone fails the open, and it has to give some
  memory a worker. CPU memory is served only when `cpu0` has a count
  above 0. With `gpu0=0` the driver serves CPU memory only: it opens no
  GPU handle on the drives, makes no accelerator call and needs no CUDA
  context. The ordinal of a GPU with no workers is not checked.

  A buffer in CPU memory comes from `opends_mem_alloc` with
  `OPENDS_MEM_CPU`, out of the hugepage heap the homi server shares
  (`--host-heap-size`), or it is the caller's own, registered with
  `opends_buf_register`. A driver that serves both memories asks the
  accelerator whether a registered buffer is GPU memory. A driver that
  serves one takes every buffer as that memory. The drives map the
  caller's memory as it is: a drive behind an IOMMU takes whole pages,
  and a drive on `uio_pci_generic` takes hugepages of the heap's size
  only. Reads and raw writes go by DMA as with GPU memory. A write to a
  file from CPU memory goes through the file system, also where one from
  GPU memory goes by DMA, and without the staging a GPU source needs: in
  place when the buffer address, the offset and the size are multiples of
  4096 bytes, and through a copy otherwise. The stream calls
  take GPU buffers only. `opends_stream_read` and `opends_stream_write`
  return `OPENDS_MEMORY_TYPE_INVALID` for a buffer in CPU memory, and
  `opends_stream_register` returns `OPENDS_IO_NOT_SUPPORTED` on a driver
  without GPU workers.
- `OPENDS_AISIO_FABRICS`: An NVMe-oF target in place of the homi group, as
  `addr:port/subnqn`.

  ```
  OPENDS_AISIO_FABRICS=172.16.16.8:4420/nqn.2014-08.org.nvmexpress:uuid:3f9d2e6c-0c5b-4b1e-9b7a-6d2f1c8a4e10
  ```

  The target is opened through xNVMe's `rdma` backend, as a controller of this
  process alone, at namespace 1 of the subsystem. The address is IPv4, and the
  transport is RDMA only. The driver takes one target: the backend registers a
  buffer for one device, and the driver allocates through its first. No homi
  server is involved, and the homi and heap variables are ignored. A file is
  still mapped under a lease on a mount, here a kernel mount of the same
  namespace (`nvme connect`), listed in `OPENDS_HOMI_MNT` as for a local
  drive. `tasks/steps/fabrics_loop_up.sh` sets that up on a single host over
  Soft-RoCE. The backend reaches the RDMA device through userspace libibverbs,
  so the host needs the matching provider library
  (`RDMAV_DRIVERS=<dir>/librxe` gives one that is not installed). Only CPU
  memory is served, so `OPENDS_AISIO_WORKERS_PER_DRIVE` has to be
  `gpu0=0,cpu0=N`. Anything else fails the open, the default included.
  `OPENDS_AISIO_QUEUE_DEPTH` has to be below the largest queue the target
  takes. A Linux kernel target takes 128 entries over RDMA by default, and the
  depth is a power of two, so 64 is the highest there. The default depth fails
  the open. The backend looks a buffer up on every command in a table that is
  not locked, so a buffer registered while I/O runs, or more than one worker
  on a drive, can race in xNVMe. This is a prototype.
- `OPENDS_AISIO_QUEUE_DEPTH`: xNVMe queue depth per worker. Default 256. Above
  depth 1, a read of several commands that does not start where the last
  read on its drive ended waits until the reads before it are off that
  drive, so such reads go one at a time on a drive, whatever the depth and
  the number of workers. A read issued after one that waits on the same
  drive goes after it, whatever its size, and a stream read that waits keeps
  its stream waiting. At depth 1 no read waits.
- `OPENDS_AISIO_READ_ADMISSION`: `0` turns that waiting off, so every read
  goes to the drive as soon as its worker reaches it. Default `1`. The
  waiting helps a drive that slows down when reads at different places
  interleave, and it was measured on one such drive. On a drive that does
  not slow down, it only limits what is in flight.
- `OPENDS_AISIO_CPU_MASK`: Hex mask of CPUs for the workers (e.g. `0xf0`).
  Each worker gets a one-CPU affinity via `pthread_attr_setaffinity_np(3)`:
  worker i takes set bit i mod popcount, so a mask with fewer bits than
  there are workers pins more than one worker to a CPU. Unset or `0` leaves
  placement to the scheduler.
- `OPENDS_AISIO_IDLE_SPIN`: How long an idle IO worker keeps yielding after
  its last activity before it naps, in microseconds. Default 200. `0` naps at
  once. `busy` never yields or naps: the worker polls flat out and holds a CPU
  until the driver closes.
- `OPENDS_AISIO_ASSUME_ALIGNED_ONLY`: `1` declares that every read is
  LBA-aligned. Reads that start or end off an LBA boundary fail with
  `OPENDS_INVALID_VALUE`, and the stream path stops enqueueing the bounce
  kernel.
- `OPENDS_AISIO_HOMI_ID`: xNVMe multi-process group to join. Default 1, which
  the test tasks also pass to homi, so both sides agree. The driver takes
  every device the group holds.
- `OPENDS_AISIO_HOST_HEAP_MB`: Host DMA heap for this process, holding its own
  queue rings and PRP lists. Default 256. The heap comes out of the hugepages
  every process in the group shares, so xNVMe's 1 GiB default is too large.
- `OPENDS_AISIO_DEVICE_HEAP_MB`: GPU device heap for this process. Default 0,
  which leaves it at the xNVMe default.
- `OPENDS_AISIO_RAW_BLOCK`: `1` turns raw block mode on (below). Default off,
  which changes nothing for a process that uses files only.
- `OPENDS_AISIO_WRITE_BUF_MB`: Size of one pinned host buffer a write is staged
  through, in MiB. Default 16. A larger write goes through its buffer in
  rounds.
- `OPENDS_AISIO_WRITE_BUFS`: Most buffers the driver pins, allocated as writes
  need them. Default four per I/O thread. Every staged write in flight holds
  one: a stream write from its call, the others from their dispatch. A stream
  write call that finds none free waits for one, so an application that queues
  many stream writes behind work its own thread must still release needs a
  pool at least that large.

### Reads, writes and the lease

`opends_handle_register` takes a lease on the file (`F_SETLEASE`): a read
lease through a read-only descriptor, a write lease otherwise. Every read
takes the file's extents under that lease, so another process that opens the
file for writing, or truncates it, waits until the reads in flight are done.
A read that starts after that stays pending until the other process has
closed the file, and then maps the file again. After 5 seconds it fails
with `OPENDS_FS_SETUP_ERROR`.

- The file must be on a file system that `OPENDS_HOMI_MNT` lists. A file of
  another one fails the registration with `OPENDS_DEVICE_NOT_FOUND`.
- The process must own the file or hold `CAP_LEASE`. Without either the
  registration fails with `OPENDS_PERMISSION_DENIED`.
- A file is registered once. A second descriptor of it fails with
  `OPENDS_HANDLE_ALREADY_REGISTERED`.
- A read-only descriptor needs the file to be open for writing nowhere, and a
  descriptor open for writing needs it to be open nowhere else. Otherwise the
  registration fails with `OPENDS_FS_SETUP_ERROR`. Under a write lease every
  other open of the file waits for the reads, not only one for writing.
- Reads have to finish within `/proc/sys/fs/lease-break-time` seconds of the
  other process's open, 45 by default. After that the kernel lets it through,
  and a read in flight fails with `OPENDS_FS_SETUP_ERROR`.
- While the driver is open, the application must not use `SIGRTMIN+7`, nor
  rely on `SIGIO` sent to the process. xal takes the lease breaks through
  them.

A write whose range lies inside the file's written extents, at or below the
file size, goes GPU to NVMe by DMA when it is LBA-aligned and its source is a
registered buffer. The descriptor has to be open for reading and writing,
without `O_APPEND`, `O_DSYNC` or `O_SYNC`. The choice is made at the call, on
the values of the call, so a stream write takes this path only on a stream
registered with the three `FIXED` flags described below. When the write
starts, it takes the file's extents under the lease and holds them until it
has landed, so a writer elsewhere waits for it. It waits for the lease as a
read does, up to 5 seconds while another process has the file open. A write
that does not get the lease, or whose range the file no longer holds data
blocks for by then, fails with `OPENDS_FS_SETUP_ERROR`. The write changes no
mapping, so a read that follows returns the written bytes.

Every other write, an append, a write into a hole or into an unwritten or
shared extent, an unaligned one, or a stream write without the flags, goes
through the kernel-mounted filesystem, which allocates blocks as needed, and
is correct too: the bytes land in the file, and a kernel read sees them. So
does a read through OpenDS: the driver maps the file again before the next
read of it, and a read or a write by DMA in flight during it is not
disturbed. A write from a buffer that is not registered is refused on either
path with `OPENDS_MEMORY_NOT_REGISTERED`, and a write through a read-only
descriptor takes the kernel path, which refuses it.

The application may also change the file through the registered descriptor
itself. The driver sees a change by the file's size and ctime, and a read or
a write that starts after it uses the new layout. A read in flight during it
fails with `OPENDS_FS_SETUP_ERROR`, since the change may have freed the
blocks it read. A write by DMA in flight during it fails the same way, after
it may have written to those blocks: do not truncate or punch a file while a
write to it is in flight. A change that moves neither size nor ctime is not
seen, so a write by DMA after it can land on blocks the file no longer holds
alone: a reflink copy taken from the registered descriptor, or a second
change in the same timestamp tick as the one before.

The source of a kernel-path write is copied out of GPU memory into a pinned
buffer, on the user's stream for a stream write, and the I/O thread only
polls for the copy: it never makes a CUDA call that waits, since a stream may
be waiting at a gate for that thread.

A stream write on a stream registered with the three `FIXED` flags of
`opends_stream_register` (`OPENDS_STREAM_FIXED_BUF_OFFSET`,
`_FIXED_FILE_OFFSET`, `_FIXED_FILE_SIZE`, the flags of
`cuFileStreamRegister`) takes its size and offsets at the call and, unless it
goes by DMA, copies with the copy engine; a value the stream changes later
fails the write with `OPENDS_INVALID_VALUE`. Without the flags a kernel on the stream reads the
values when the stream reaches the write and copies them, staying resident
until the last round of a write larger than the buffer has landed. A write
of more than 64 buffers goes through the kernel with the flags too, since a
stream takes only so many queued commands. Pass the flags when the values
are set before the call, which is the common case.

The DMA path writes only extents that hold the file's data. A range
preallocated with `fallocate`, which the filesystem reads as zeros, and blocks
shared by reflink take the kernel path, which converts or unshares them. A DMA
write leaves the file's timestamps alone and drops the cached pages of its
range when it has landed.

### Raw block mode

With `OPENDS_AISIO_RAW_BLOCK=1`, `opends_handle_register` accepts a character
device that answers for a controller of the group, such as the one homi serves
(`/dev/xnvme/<bdf>`), opened without `O_DIRECT`. On such a handle
`file_offset` is the byte offset on the namespace: `file_offset / lba_size` is
the LBA, with no filesystem or extent lookup in the path. All I/O families
work: sync, async, stream and batch.

In this mode `opends_driver_open` does not need `OPENDS_HOMI_MNT`: the driver
opens xal on the mounts when the first regular file is registered. A failure
there is final until the driver is closed and opened again.

A raw handle needs no extents, so the stack for raw block mode is
`xnvme homi serve` alone: no qublk and no file system. This is
the uGDS-style use, a KV cache for instance, where the process owns the drive
and lays it out itself. `test_raw_block_aisio` runs that way in the test suite.

- Reads and writes go between GPU memory and the NVMe as P2P DMA, and are
  short when they cross the end of the namespace.
- A read may start and end anywhere, but its whole LBAs must land on a 4-byte
  boundary in GPU memory: a raw handle has no kernel path to fall back to. A
  stream read must start on an LBA boundary, as on a file.
- A write, unless empty, must start and end on an LBA boundary, come from a
  GPU address on a 4-byte boundary and start before the end of the namespace.
- I/O that breaks these rules fails with `OPENDS_INVALID_VALUE`, I/O against
  the access mode of the fd with `OPENDS_INVALID_FILE_OPEN_FLAG`. A refused
  write writes nothing.
- Only a character device for a controller this driver opened is accepted,
  and the handle is bound to that device. homi serves one,
  `/dev/xnvme/<bdf>`, when xNVMe is built with CUSE, the `cuse` module is
  loaded and `--no-cuse` is not given, and it is told by its device number.
  Another character device is told by the serial number its identify
  returns, and is refused when several devices of the group report that
  serial number.
- The process must own the drive: do not run qublk or mount a file system on
  a drive used in raw block mode. Raw writes bypass them, and they would not
  see the change.

## Performance

_From the [`bench-cufile` run of 2026-12-03](https://github.com/xnvme/opends/tree/artifacts/snapshots/20261203-9fa5e8b-bench-cufile-47077415455)._

| Dataset       | mode   | cuFile (MiB/s) | OpenDS (MiB/s) |
|---------------|--------|----------------|----------------|
| filesize8gib  | sync   |           6860 |           7037 |
| filesize8gib  | stream |           5032 |           7057 |
| filesize8gib  | async  |              - |           7072 |
| tiktokish     | sync   |           5472 |           6141 |
| tiktokish     | stream |           5137 |           6204 |
| tiktokish     | async  |              - |           6206 |
| imagenetish   | sync   |            654 |            683 |
| imagenetish   | stream |            986 |           2982 |
| imagenetish   | async  |              - |           3709 |
| lmcacheish    | sync   |           5643 |           6415 |
| lmcacheish    | stream |           4715 |           6444 |
| lmcacheish    | async  |              - |           6433 |

## OpenDS API

C programs find OpenDS through `pkg-config --cflags --libs opends` or meson's
`dependency('opends')`. That name is the reference backend; `opends_aisio`
and `opends_cufile` are the other two. Python bindings are in `python/`; see
`python/README.md`.

| OpenDS family     | cuFile equivalent                    |
|-------------------|--------------------------------------|
| `opends_async_*`  | none                                 |
| `opends_sync_*`   | `cuFileRead`/`cuFileWrite`           |
| `opends_stream_*` | `cuFileReadAsync`/`cuFileWriteAsync` |
| `opends_batch_*`  | `cuFileBatchIO*`                     |

`opends_async_*` is per-operation async without streams (no cuFile
counterpart), shown in `examples/async_read.c`. The future must stay at
the same address until awaited.

`opends_sync_*` blocks until completion.

`opends_stream_*` is stream-ordered I/O, cuFile's ReadAsync/WriteAsync, shown
in `examples/stream_read.cu`: operations enqueue on a registered stream (e.g. a
CUDA stream) and complete in stream order. Sizes, offsets, and the byte-count result are passed as
pointers, read and written at stream execution time rather than submission
time.

`opends_batch_*` submits many independent operations in one call and reaps
completions by polling `opends_batch_get_status`. Operations complete in
any order. `opends_batch_setup` fixes how many the handle holds in flight,
and a slot frees once its completion is delivered.

### Threading and context

I/O submission and registration (handles, buffers, streams) are thread-safe once
`opends_driver_open` has returned. `opends_driver_open` and
`opends_driver_close` are not. Deregistering or freeing an object with I/O still
in flight on it is undefined, as with closing a file descriptor that has I/O
in flight.

The AiSIO backend captures the CUDA context current at `opends_driver_open` and
requires that same context to be current on every thread that submits I/O
through the API. A submit from a thread with a different context current fails
with `OPENDS_CONTEXT_MISMATCH`. An application that uses only the CUDA runtime
API meets this automatically, since every thread on the same device shares the
primary context. An application that creates contexts with the driver API
(`cuCtxCreate`) must bind the driver-open context on each submitting thread with
`cuCtxSetCurrent`. `cudaSetDevice` binds the primary context and is not
equivalent.

### Error handling

Functions returning `opends_error_t` carry both an opends error code and an
optional backend-specific code. Functions returning `ssize_t` (read/write)
return the byte count on success or a negated error on failure.

```c
opends_error_t err = opends_handle_register(&fh, fd);

if (err.err != OPENDS_SUCCESS) {
    fprintf(stderr, "%s\n", opends_op_status_error(err.err));
}

ssize_t n = opends_sync_read(fh, buf, size, offset, 0);
if (n < 0) {
    fprintf(stderr, "read: %s\n",
            opends_op_status_error((opends_op_error_t)-n));
}
```

## Testing on a target machine

The test suites and the benchmarks run from a workstation against a target
machine over ssh, through [cijoe](https://github.com/refenv/cijoe)
(`pipx install cijoe`). Create the configs and fill in the target details:

```sh
cp configs/transport.toml.example configs/transport.toml  # hostname, ssh key
cp configs/test.toml.example configs/test.toml            # NVMe BDF, mount point
```

Then sync the tree, install the pinned dependencies (xNVMe, xal, fil, first
run only), build, and run the suites. They attach the drive through
`uio_pci_generic`:

```sh
python scripts/rsync.py
python scripts/setup_deps.py
python scripts/build.py
python scripts/run_tests.py
```

## Benchmarking with filperf

Throughput benchmarks use `filperf` from [fil](https://github.com/xnvme/fil)
against four reference datasets. The AiSIO guide's `setup_dataset.yaml`
writes `filesize8gib`, `tiktokish` and `imagenetish` during provisioning.
`scripts/bench/setup_dataset.py` writes `lmcacheish` once.

With OpenDS installed and the datasets in place:

```sh
python scripts/bench/run.py          # --full-sweep measures the whole grid
python scripts/bench/report.py
```

`run.py` measures the configs in `scripts/bench/sweep.toml`. `report.py`
turns the records into `report.md`, `sweep.csv` and `report.png`. Each
script's `--help` covers its own flags. `--sweep-file` takes another list:
`scripts/bench/enterprise-drive-sweep.toml` is the one for a machine with
an enterprise drive, with the read admission off.

The perf table above is edited by hand from these reports. Every `filperf`
run drops page caches first, so the numbers are cold-cache, N=1.

## Model loading with llama.cpp

Every loader llama.cpp ships moves the weights twice: off the drive into
host memory, then across the bus again into VRAM. OpenDS cuts the host
out and lets the drive write them into VRAM itself. Our fork of llama.cpp,
[fmma/llama.cpp](https://github.com/fmma/llama.cpp/tree/opends-loader),
adds `--load-mode opends`, which reads every tensor of a GGUF file that
way, over PCIe P2P DMA with no kernel in the data path. One drive is
enough to beat dio, the fastest loader llama.cpp ships.

![dio and opends loading the same model](docs/llama-load.gif)

Qwen3-14B, 11.5 GiB of weights, one Samsung 990 PRO:

| `--load-mode` | Whole process | Model load   |
|---------------|---------------|--------------|
| opends        | 3.1 s         | 2.0 s        |
| dio           | 3.3 to 3.6 s  | 2.2 to 2.5 s |
| none          | 3.9 to 4.0 s  | 2.8 s        |
| mmap          | 6.3 s         | 5.1 s        |

dio, llama.cpp's direct I/O loader, is the fastest of the existing ones,
and it runs the drive at its rate, about 6.9 GB/s, as opends does. What
opends saves is the host round trip: dio's pinned staging buffers, their
setup and their teardown.

### Try it

With OpenDS installed as in [Getting started](#getting-started), build the `opends-loader`
branch of the fork, bring the stack up over the drive that holds the
model, and load. `$OPENDS` is this repository, `$BDF` the drive and `$MNT`
its mount point:

```sh
git clone -b opends-loader https://github.com/fmma/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DLLAMA_OPENDS=ON
cmake --build build --target llama-completion

$OPENDS/tasks/steps/homi_stack_up.sh $BDF $MNT
export OPENDS_AISIO_DEVICE_HEAP_MB=64
echo "What is the capital of France? /no_think" |
    build/bin/llama-completion -m $MNT/models/Qwen3-14B-Q6_K.gguf -st \
        --load-mode opends
```

For the baselines, stop the stack, give the drive back to the kernel
(`clear_homi_stack.sh`, `rebind_nvme.sh`) and run the same command with
`--load-mode dio`, `none` or `mmap`.

_Measured 2026-11-02: OpenDS `5d37dff`, llama.cpp `opends-loader` at
`86d65e6`, kernel `6.8.12-dmabuf`, RTX 2000 Ada, Qwen3-14B-Q6_K, five runs
per mode with the page cache dropped, GPU persistence mode on and the token
embedding in VRAM (`-ot token_embd.weight=CUDA0`). The recording is one run
of each mode with the command above, recorded one after the other since
the drive cannot be on both drivers at once, laid side by side with the
two Enters on the same frame. The environment of both holds
`OPENDS_AISIO_DEVICE_HEAP_MB=64`, which keeps the backend's GPU heap out
of the way of llama.cpp's memory fit on a 16 GB card._
