# Adding a GPU vendor to the aisio backend

The aisio backend reads NVMe straight into GPU memory over xNVMe P2P DMA.
Its only GPU dependency is a narrow runtime surface, `struct opends_accel_ops`
in `src/accel/opends_accel.h`: context capture, binding and device ordinal,
a test for device memory, pinned-mapped host allocation, a host/device
copy, a stream-ordered host callback, and a deferred stream-ordered copy.
The NVMe and extent code calls only through the active-ops pointer
`opends_accel`, never a vendor symbol.

A port is one implementation file, `src/accel/opends_accel_<backend>.c`, that fills in
`struct opends_accel_ops` and binds `opends_accel` to it, plus a `meson.build`
branch (keyed on the `accel_backend` option) that selects it and links the
vendor runtime. Read `opends_accel.h` for the contract and `opends_accel_cuda.c` for
a worked example. CUDA and ROCm are implemented, and "ROCm" below gives
the state of the second. Device buffers are not in
the table: allocation is delegated to xNVMe (`xnvme_buf_alloc`).

## What needs care

Most of the surface is mechanical. Two things are not, and both are worth
validating on real hardware before trusting a port:

- Stream ordering. `launch_host_func` must run a host callback in stream
  order and hold the stream until it returns, and the runtime must retire it
  host-side rather than through the device's command processor. A primitive
  the device has to schedule serialises behind foreign GPU work and costs
  milliseconds per operation under contention.
- Thread-to-device binding (`ctx_set`) for the I/O thread.

`copy_stream` closes out a sub-LBA tail on the user's stream: its parameters
are published after it is enqueued, by host stores the I/O thread makes
while the stream is parked in the callback. CUDA needs a kernel for that,
shipped in `opends_bounce_kernel_cuda.cu`; a vendor whose runtime can defer a
stream copy may not need a separate kernel translation unit at all. Setting
`OPENDS_AISIO_ASSUME_ALIGNED_ONLY=1` drops the bounce path entirely
(unaligned reads then fail with `OPENDS_INVALID_VALUE`).
Driver open validates the ops the chosen mode drives and fails cleanly when
one is missing, so a partial table may leave the other mode's ops NULL.
The test for device memory is needed only where GPU and CPU workers run
together, and a driver opened with no GPU workers (`gpu0=0` in
`OPENDS_AISIO_WORKERS_PER_DRIVE`) calls nothing in the table.

Beyond the backend, the tests, the examples and the Python loader assume
CUDA. `tests/hip/cuda.h` gives HIP's calls the CUDA names the tests use.
The examples and the Python loader would need the same vendor-awareness.

External prerequisites this codebase does not own: an xNVMe `upcie-<vendor>`
P2P backend, and the hardware to validate on.

## ROCm

`opends_accel_rocm.c` is the HIP port, with its kernels in
`opends_bounce_kernel_rocm.hip`. Build with `-Daccel_backend=rocm` and
`-Drocm_arch=<gpu>`, the `--offload-arch` value hipcc compiles the kernels
for, against an xNVMe built with `-Dwith-hip=enabled`.

The port has run on an emulated GPU only. The `test-rocm` check (`docs/ci.md`)
runs the aisio tests in xnvme-devenv's guest. Neither of the two points
under "What needs care" has been checked on an AMD card, nor has any rate
been measured.

Buffers have to come from `opends_alloc`. `opends_buf_register` on a
`hipMalloc` buffer fails with xNVMe 0.8.0 unless the buffer is a whole
buffer object of ROCm, a multiple of 2 MiB: ROCm exports the buffer object
a range lies in, and xNVMe's served HIP path registers the range it is
given. The test cases that register a buffer of their own fail on ROCm
for that reason. The examples, the Python tests, the cuFile backend and
the benchmarks are not built for ROCm.
