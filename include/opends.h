/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * opends.h - Accelerator Direct Storage File I/O Interface
 *
 * Vendor-neutral API for direct storage access, structurally modeled
 * on NVIDIA's cuFile API. The API has four modes: async, sync, stream,
 * batch. Three modes have cuFile counterparts. The mapping between
 * cuFile and OpenDS API modes is:
 *
 *   (no cuFile counterpart)    -> opends_async_read/write/await
 *   cuFileRead/Write           -> opends_sync_read/write
 *   cuFileReadAsync/WriteAsync -> opends_stream_read/write
 *   cuFileBatchIO*             -> opends_batch_*
 *
 * Deviations from cuFile:
 *
 *   - Linux only. File handles are plain file descriptors; the
 *     cuFileDescr_t type/union and USERSPACE_FS handle type are
 *     not supported.
 *
 *   - Buffer registration (cuFileBufRegister/Deregister) is offered
 *     alongside backend-owned allocation via opends_mem_alloc/opends_free.
 *     Callers may allocate their own memory (e.g. cudaMalloc) and call
 *     opends_buf_register, or let the backend handle both with
 *     opends_mem_alloc.
 *
 * Error reporting:
 *
 *   Functions returning opends_error_t use a structured error with
 *   both an opends error code and an optional backend-specific code.
 *
 *   Functions returning ssize_t (read/write) return the byte count on
 *   success or a negated opends_op_error_t on failure.
 *
 * Thread safety:
 *
 *   Once opends_driver_open has returned, I/O submission and
 *   registration (handles, buffers, streams) may run concurrently
 *   from multiple threads. opends_driver_open and opends_driver_close
 *   must not run concurrently with any other opends call.
 *   Deregistering or freeing an object with I/O still in flight on it
 *   is undefined, as with closing a file descriptor that has I/O in
 *   flight.
 *
 * Alignment:
 *
 *   Files are opened with O_DIRECT, but the API does not inherit the
 *   POSIX direct I/O alignment rules. A read or write may start and
 *   end anywhere in the file.
 *
 *   aisio moves the partial LBAs at the ends of a read through a
 *   bounce buffer and the rest straight to the device. A read whose
 *   whole LBAs would land off a 4-byte boundary goes through the
 *   kernel instead, at the kernel's speed. A stream read must start
 *   on an LBA boundary and land on a 4-byte boundary, and only its
 *   tail may be partial; a violation fails with OPENDS_INVALID_VALUE,
 *   and so does a stream read of a hole or of an unwritten extent.
 *   With OPENDS_AISIO_ASSUME_ALIGNED_ONLY set, every read must be
 *   fully LBA-aligned.
 *   A raw handle (see opends_handle_register) has no kernel path: a
 *   read whose whole LBAs would land off a 4-byte boundary fails with
 *   OPENDS_INVALID_VALUE, and so does a write, unless empty, that
 *   does not start and end on an LBA boundary, come from a 4-byte
 *   boundary and start before the end of the namespace. A refused
 *   write writes nothing.
 */
#ifndef OPENDS_H_
#define OPENDS_H_

#ifdef __cplusplus
extern "C" {
#endif

#include <stdlib.h>
#include <sys/types.h>
#include <time.h>

/* Marks what a library exports; its other symbols stay inside it. */
#define OPENDS_API __attribute__((visibility("default")))

typedef int opends_result_t;

/* clang-format off */
typedef enum opends_op_error {
	OPENDS_SUCCESS                  = 0,
	OPENDS_DRIVER_NOT_INITIALIZED   = 5001,
	OPENDS_DRIVER_INVALID_PROPS     = 5002,
	OPENDS_DRIVER_UNSUPPORTED_LIMIT = 5003,
	OPENDS_DRIVER_VERSION_MISMATCH  = 5004,
	OPENDS_DRIVER_VERSION_READ_ERROR = 5005,
	OPENDS_DRIVER_CLOSING           = 5006,
	OPENDS_PLATFORM_NOT_SUPPORTED   = 5007,
	OPENDS_IO_NOT_SUPPORTED         = 5008,
	OPENDS_DEVICE_NOT_SUPPORTED     = 5009,
	OPENDS_FS_DRIVER_ERROR          = 5010,
	OPENDS_DEVICE_DRIVER_ERROR      = 5011,
	OPENDS_POINTER_INVALID          = 5012,
	OPENDS_MEMORY_TYPE_INVALID      = 5013,
	OPENDS_POINTER_RANGE_ERROR      = 5014,
	OPENDS_CONTEXT_MISMATCH         = 5015,
	OPENDS_INVALID_MAPPING_SIZE     = 5016,
	OPENDS_INVALID_MAPPING_RANGE    = 5017,
	OPENDS_INVALID_FILE_TYPE        = 5018,
	OPENDS_INVALID_FILE_OPEN_FLAG   = 5019,
	OPENDS_DIO_NOT_SET              = 5020,
	/* 5021 intentionally unused */
	OPENDS_INVALID_VALUE            = 5022,
	OPENDS_MEMORY_ALREADY_REGISTERED = 5023,
	OPENDS_MEMORY_NOT_REGISTERED    = 5024,
	OPENDS_PERMISSION_DENIED        = 5025,
	OPENDS_DRIVER_ALREADY_OPEN      = 5026,
	OPENDS_HANDLE_NOT_REGISTERED    = 5027,
	OPENDS_HANDLE_ALREADY_REGISTERED = 5028,
	OPENDS_DEVICE_NOT_FOUND         = 5029,
	OPENDS_INTERNAL_ERROR           = 5030,
	OPENDS_GETNEWFD_FAILED          = 5031,
	/* 5032 intentionally unused */
	OPENDS_FS_SETUP_ERROR           = 5033,
	OPENDS_IO_DISABLED              = 5034,
	OPENDS_BATCH_SUBMIT_FAILED      = 5035,
	OPENDS_MEMORY_PINNING_FAILED    = 5036,
	OPENDS_BATCH_FULL               = 5037,
	OPENDS_ASYNC_NOT_SUPPORTED      = 5038,
	OPENDS_IO_MAX_ERROR             = 5039,
} opends_op_error_t;
/* clang-format on */

typedef struct opends_error {
	opends_op_error_t err;
	/* Backend-specific subcode for err (e.g. a CUDA error code from the
	 * aisio backend's accelerator runtime); 0 or -1 when none applies. */
	opends_result_t dev_err;
} opends_error_t;

#define OPENDS_BASE_ERR 5000
#define IS_OPENDS_ERR(err) (abs((err)) > OPENDS_BASE_ERR)
#define OPENDS_ERRSTR(err) opends_op_status_error((opends_op_error_t)abs((err)))

OPENDS_API const char *opends_op_status_error(opends_op_error_t status);

typedef struct opends_drv_props {
	unsigned int major_version;
	unsigned int minor_version;
	size_t max_direct_io_size;
	unsigned int max_batch_io_size;
	unsigned int max_batch_io_timeout_msecs;
} opends_drv_props_t;

typedef void *opends_handle_t;

/*
 * Driver lifecycle. Call opends_driver_open() once before any other
 * opends operation. Call opends_driver_close() to release all
 * resources when done.
 *
 * Backends bound to an accelerator context (e.g. aisio) capture the
 * context current at opends_driver_open. Every thread that submits
 * I/O must have that same context current; the aisio backend fails
 * such submits with OPENDS_CONTEXT_MISMATCH.
 *
 * opends_use_count returns the number of registered file handles.
 * opends_get_version returns the version of the OpenDS library and
 * needs no open driver.
 * opends_driver_set_max_direct_io_size is forwarded to cuFile by the
 * cufile backend and ignored by ref and aisio.
 */
OPENDS_API opends_error_t opends_driver_open(void);
OPENDS_API opends_error_t opends_driver_close(void);
OPENDS_API long opends_use_count(void);
OPENDS_API opends_error_t opends_get_version(unsigned *major, unsigned *minor,
                                             unsigned *patch);
OPENDS_API opends_error_t
opends_driver_get_properties(opends_drv_props_t *props);
OPENDS_API opends_error_t
opends_driver_set_max_direct_io_size(size_t max_direct_io_size);

/*
 * File handle registration. Each file descriptor must be registered
 * before it can be used for I/O in any mode. The file must be
 * opened with O_DIRECT. Registration fails with OPENDS_DIO_NOT_SET
 * otherwise. Linux only.
 *
 * Raw block mode: with OPENDS_AISIO_RAW_BLOCK=1 the aisio backend also
 * accepts the character device that homi serves for a controller the
 * driver opened (/dev/xnvme/<bdf>). O_DIRECT is not required.
 * file_offset is then the byte offset on the
 * NVMe namespace, and no file system is involved: nothing
 * else may use the drive meanwhile. Any other character device fails
 * with OPENDS_INVALID_VALUE. A raw handle addresses the namespace the
 * driver opened, whatever the controller has.
 */
OPENDS_API opends_error_t opends_handle_register(opends_handle_t *fh, int fd);
OPENDS_API void opends_handle_deregister(opends_handle_t fh);

/*
 * Buffer allocation. Buffers used for I/O must be either allocated
 * through opends_mem_alloc, or registered with opends_buf_register so
 * the backend can set up DMA mappings.
 *
 * A buffer lives in one memory, either the memory of a GPU or CPU memory
 * that the storage device can DMA to. The memory is selected at
 * opends_mem_alloc by mem_kind, and ordinal is the index within that
 * kind, which is the GPU for GPU memory and the NUMA node for CPU memory.
 * The buffer is released with opends_free.
 *
 * Errors:
 * - OPENDS_INVALID_VALUE: mem_kind or ordinal is malformed.
 * - OPENDS_MEMORY_TYPE_INVALID: The backend does not serve the memory
 *   kind.
 * - OPENDS_DEVICE_NOT_FOUND: The GPU or NUMA node is not one the driver
 *   serves.
 * - OPENDS_INTERNAL_ERROR: That memory is exhausted.
 *
 * Known issue on ROCm. amdgpu moves the GPU memory of opends_mem_alloc to
 * system memory, so reads into it land in host RAM, not in VRAM. Until
 * xNVMe fixes that, allocate with hipMalloc and register the buffer with
 * opends_buf_register. A registered buffer stays in VRAM when the
 * controller is on uio_pci_generic.
 */
enum opends_mem_kind {
	OPENDS_MEM_GPU = 0, /* a GPU's memory */
	OPENDS_MEM_CPU = 1, /* CPU memory the storage device can DMA to */
};

OPENDS_API opends_error_t opends_mem_alloc(size_t size,
                                           enum opends_mem_kind mem_kind,
                                           int ordinal, void **out);
OPENDS_API void opends_free(void *buf);

/*
 * Register an externally allocated buffer for use in I/O calls. The
 * caller retains ownership of the allocation, so deregister before
 * freeing. flags is forwarded to the backend (e.g. cuFileBufRegister
 * flags for cufile). The aisio backend maps the allocation-granularity
 * chunks the range falls in (2 MiB on NVIDIA GPUs), so any base and
 * size work and buffers in one chunk share its mapping; I/O outside
 * the registered range is refused with OPENDS_MEMORY_NOT_REGISTERED.
 *
 * With CPU workers (OPENDS_AISIO_WORKERS_PER_DRIVE) the aisio backend
 * also takes a buffer in CPU memory. A driver with GPU and CPU workers
 * tells the two apart by asking the accelerator, and a driver with
 * workers for one memory takes every buffer as that memory. It registers
 * a CPU buffer for the drives as it is, so base and size have to be
 * multiples of what the drives map (a page, or a hugepage where the
 * drive is attached without an IOMMU).
 */
OPENDS_API opends_error_t opends_buf_register(const void *buf_base, size_t size,
                                              int flags);
OPENDS_API opends_error_t opends_buf_deregister(const void *buf_base);

/*
 * Asynchronous I/O. The primitive per-operation form:
 * opends_async_read and opends_async_write return without waiting for
 * completion, which the backend delivers through the caller-provided
 * future, and opends_async_await blocks until the operation completes
 * and returns its byte count (or a negated opends_op_error_t on
 * failure).
 *
 * cuFile's ReadAsync/WriteAsync are not this family: they are
 * stream-ordered and map to opends_stream_* below.
 *
 * The caller owns the future storage. The backend writes the
 * completion through it, so it must stay valid at the same address
 * from the read or write call until awaited. Awaiting an already
 * completed future again returns the same result. Operations may
 * complete and be awaited in any order. All three calls are
 * thread-safe. In-flight operations are bounded internally, so the
 * read and write calls apply backpressure rather than failing.
 */
typedef struct opends_async_future {
	unsigned done;
	ssize_t result;
} opends_async_future_t;

OPENDS_API opends_error_t opends_async_read(opends_handle_t fh, void *buf_base,
                                            size_t size, off_t file_offset,
                                            off_t buf_offset,
                                            opends_async_future_t *future);
OPENDS_API opends_error_t opends_async_write(opends_handle_t fh,
                                             const void *buf_base, size_t size,
                                             off_t file_offset,
                                             off_t buf_offset,
                                             opends_async_future_t *future);
OPENDS_API ssize_t opends_async_await(opends_async_future_t *future);

/*
 * Synchronous I/O. Returns byte count on success or a negated
 * opends_op_error_t on failure. The buf_offset parameter writes
 * into the buffer at an offset, useful for scatter reads into a
 * single allocation.
 */
OPENDS_API ssize_t opends_sync_read(opends_handle_t fh, void *buf_base,
                                    size_t size, off_t file_offset,
                                    off_t buf_offset);
OPENDS_API ssize_t opends_sync_write(opends_handle_t fh, const void *buf_base,
                                     size_t size, off_t file_offset,
                                     off_t buf_offset);

/*
 * Stream-ordered I/O (cuFileReadAsync/WriteAsync). Operations are
 * associated with a stream (e.g. a CUDA stream) and complete in stream
 * order. The size, offset, and byte count parameters are pointers so
 * the values can be read at stream execution time rather than
 * submission time. A NULL stream is the default stream. The flags of
 * opends_stream_register are cuFileStreamRegister's: each FIXED flag says
 * that the value is set at the call and may be read then. A stream write
 * on a stream registered with all three uses the values of the call, and
 * fails with OPENDS_INVALID_VALUE when it finds one changed; without them,
 * and for a write of more than 64 write buffers, a kernel on the stream
 * reads the values when the stream reaches the write.
 *
 * Backend limits (aisio): The stream calls take GPU buffers only.
 * opends_stream_read and opends_stream_write return
 * OPENDS_MEMORY_TYPE_INVALID for a buffer in CPU memory, and
 * opends_stream_register returns OPENDS_IO_NOT_SUPPORTED when the driver
 * has no GPU workers. At most 8192 streams may be registered at
 * once; opends_stream_register returns OPENDS_INTERNAL_ERROR past that.
 * Each I/O worker holds at most 1024 operations in flight; a full queue
 * applies back-pressure rather than failing. A stream write that the backend
 * copies holds one of its write buffers from the call until it completes, and a
 * call that finds none free waits for one: queue no more stream writes
 * ahead of a stream's progress than there are buffers when that progress
 * needs the calling thread.
 */
typedef void *opends_stream_t;

#define OPENDS_STREAM_FIXED_BUF_OFFSET 1
#define OPENDS_STREAM_FIXED_FILE_OFFSET 2
#define OPENDS_STREAM_FIXED_FILE_SIZE 4
#define OPENDS_STREAM_PAGE_ALIGNED_INPUTS 8

OPENDS_API opends_error_t opends_stream_read(opends_handle_t fh, void *buf_base,
                                             size_t *size_p,
                                             off_t *file_offset_p,
                                             off_t *buf_offset_p,
                                             ssize_t *bytes_read_p,
                                             opends_stream_t stream);
OPENDS_API opends_error_t opends_stream_write(opends_handle_t fh,
                                              void *buf_base, size_t *size_p,
                                              off_t *file_offset_p,
                                              off_t *buf_offset_p,
                                              ssize_t *bytes_written_p,
                                              opends_stream_t stream);
OPENDS_API opends_error_t opends_stream_register(opends_stream_t stream,
                                                 unsigned flags);
OPENDS_API opends_error_t opends_stream_deregister(opends_stream_t stream);

/*
 * Batch I/O. Submit multiple operations in a single call and poll for
 * completion, useful for overlapping I/O with computation. Operations
 * in a batch are independent and complete in any order; ordering
 * between two operations requires separate submits with a get_status
 * in between. opends_batch_get_status reports each completion exactly
 * once: it returns once at least min_nr undelivered completions are
 * available or the timeout expires (NULL waits without limit), and
 * delivers up to *nr of them. The nr passed to opends_batch_setup is
 * the most operations the handle holds in flight at once. A slot is
 * free again after get_status has delivered its completion.
 * opends_batch_submit returns OPENDS_BATCH_FULL when it submits more
 * operations than there are free slots. It returns OPENDS_INVALID_VALUE
 * and starts none of the operations when one has a mode other than
 * OPENDS_BATCH or an opcode other than OPENDS_READ and OPENDS_WRITE.
 *
 * opends_batch_cancel cannot stop I/O the backend already accepted:
 * it awaits outstanding operations and reports their undelivered
 * completions as canceled. A batch handle is not thread-safe. Guard a
 * batch shared between threads externally.
 */
typedef enum opends_opcode {
	OPENDS_READ = 0,
	OPENDS_WRITE = 1,
} opends_opcode_t;

typedef enum opends_status {
	OPENDS_WAITING = 0x000001,
	OPENDS_PENDING = 0x000002,
	OPENDS_INVALID = 0x000004,
	OPENDS_CANCELED = 0x000008,
	OPENDS_COMPLETE = 0x000010,
	OPENDS_TIMEOUT = 0x000020,
	OPENDS_FAILED = 0x000040,
} opends_status_t;

typedef enum opends_batch_mode {
	OPENDS_BATCH = 1,
} opends_batch_mode_t;

typedef struct opends_io_params {
	opends_batch_mode_t mode;
	union {
		struct {
			void *dev_ptr_base;
			off_t file_offset;
			off_t dev_ptr_offset;
			size_t size;
		} batch;
	} u;
	opends_handle_t fh;
	opends_opcode_t opcode;
	void *cookie;
} opends_io_params_t;

typedef struct opends_io_events {
	void *cookie;
	opends_status_t status;
	size_t ret;
} opends_io_events_t;

typedef void *opends_batch_handle_t;

OPENDS_API opends_error_t opends_batch_setup(opends_batch_handle_t *batch_idp,
                                             unsigned nr);
OPENDS_API opends_error_t opends_batch_submit(opends_batch_handle_t batch_idp,
                                              unsigned nr,
                                              opends_io_params_t *iocbp,
                                              unsigned int flags);
/* Poll for at least min_nr completions, returning up to *nr events. */
OPENDS_API opends_error_t opends_batch_get_status(
        opends_batch_handle_t batch_idp, unsigned min_nr, unsigned *nr,
        opends_io_events_t *iocbp, struct timespec *timeout);
OPENDS_API opends_error_t opends_batch_cancel(opends_batch_handle_t batch_idp);
OPENDS_API void opends_batch_destroy(opends_batch_handle_t batch_idp);

#ifdef __cplusplus
}
#endif

#endif /* OPENDS_H_ */
