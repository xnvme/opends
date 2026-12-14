/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * opends_aisio.h - the aisio backend's own types and the calls its source
 * files share. opends_aisio.c holds the P2P paths and the driver;
 * opends_aisio_posix.c the path through the mounted file system.
 * opends_aisio_cpu.c holds what a worker does for CPU memory.
 */
#ifndef OPENDS_AISIO_H_
#define OPENDS_AISIO_H_

#include "accel/opends_accel.h"
#include "opends_aisio_config.h"
#include "opends_stream_map.h"
#include "accel/opends_bounce_kernel.h"
#include "opends_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include <libxal.h>
#include <libxnvme.h>

#define MAX_DEVICES 16
/* xNVMe backend of the handle that serves CPU memory */
#define HOST_XNVME_BE "upcie"
#define FABRICS_XNVME_BE "rdma"
#define MAX_BUF_ENTRIES 8192
#define DEFAULT_BOUNCE_SIZE (128 * 1024)
#define NVME_MAX_NLB 65536
#define NVME_PRP_OFFSET_ALIGN 4
#define BOUNCE_SLOTS 2
#define MAX_STREAMS 8192
#define STREAM_WORDS_BYTES (MAX_STREAMS * sizeof(uint32_t))
#define FILE_OP_QUEUE_SIZE 1024
/* Rounds of one stream write that are queued at the call. Each is a few
 * stream commands, a stream takes a bounded number, and the I/O thread
 * cannot take a round before the call has returned. */
#define OPENDS_FIXED_ROUNDS_MAX 64
#define FILE_OP_QUEUE_MASK (FILE_OP_QUEUE_SIZE - 1)
#define STREAM_MAP_SIZE (2 * MAX_STREAMS)
#define STREAM_MAP_MASK (STREAM_MAP_SIZE - 1)

enum file_op_state {
	FILE_OP_FREE = 0,
	FILE_OP_PENDING = 1,
	FILE_OP_IN_FLIGHT = 2,
};

/* One extent of a file: a byte range and the LBA it starts at. */
struct opends_extent {
	uint64_t file_offset;
	uint64_t slba;
	uint64_t length;
	/* bits of enum xal_extent_flag; 0 holds the file's data */
	uint8_t flag;
};

struct buf_entry {
	const void *base;
	size_t length;
	bool owned; /* true: xnvme_buf_alloc; false: xnvme_buf_register. */
	enum opends_mem_kind kind;
};

/* One registration of whole allocation chunks, made through every device. A
 * registered buffer references every run its chunks fall in; the run is
 * unmapped when the last one leaves.
 */
struct map_run {
	uintptr_t base;
	size_t nbytes;
	int refs;
};
#define MAX_MAP_RUNS MAX_BUF_ENTRIES

struct nvme_device;

struct registered_file {
	int fd;
	int oflags;
	bool readable;
	bool writable;
	bool raw;
	struct registered_file *next;
	struct registered_file **prevp;
	struct xal_inode *lease; /* the file as attached to xal; NULL if raw */
	/* size and ctime when the map was last checked; under lock */
	off_t size;
	struct timespec ctime;
	pthread_mutex_t lock; /* orders the map again against acquires */
	uint32_t wr_started;  /* writes through OpenDS: dispatched */
	uint32_t wr_done;     /* and completed */
	struct nvme_device *dev;
};

struct opends_stream {
	uint32_t *gate;
	opends_accel_devptr_t gate_dptr;
	uint32_t next_seq;
	void *bounce_buf;
	struct opends_bounce_copy *bounce_desc_host;
	opends_accel_devptr_t bounce_desc_dev;
	bool fixed; /* registered with the three FIXED flags */
};

enum file_op_mode {
	FILE_OP_STREAM,
	FILE_OP_ASYNC,
};

struct file_op_stream {
	size_t *size_p;
	off_t *file_offset_p;
	off_t *buf_offset_p;
	ssize_t *bytes_read_p;
	struct opends_stream *opends_stream;
	uint32_t seq;
};

struct file_op_async {
	size_t size;
	off_t file_offset;
	off_t buf_offset;
	opends_async_future_t *future;
};

struct bounce_slot {
	void *dst;
	void *src;
	size_t nbytes;
};

/* A pinned host buffer a write is staged through. */
struct write_buf {
	void *host;
	opends_accel_devptr_t dptr; /* the buffer as the stage kernel sees it */
	struct write_buf *next;     /* the free list */
	struct write_buf *all_next; /* every buffer, for teardown */
};

/* A write's staging: the aligned span of the data goes through a buffer in
 * rounds of the buffer's size. Each round's copy is queued with a write of
 * landed behind it. The I/O thread pwrites a landed round and, for a stream
 * op, lets the stream copy the next one with turn. A deferred stream op
 * (a stream without the FIXED flags) is copied by the resident kernel of
 * opends_bounce_kernel.h instead, from a descriptor the thread fills for each
 * round, and every block of the kernel has a landed word. */
struct file_op_write {
	bool dma; /* in place, from src by DMA: no buffer, no rounds */
	struct write_buf *buf;
	bool deferred;
	struct opends_stage_copy *desc;
	opends_accel_devptr_t desc_dptr;
	const uint8_t *src;
	size_t size;
	off_t file_offset;
	off_t buf_offset;
	off_t start;
	size_t span;
	size_t head;
	size_t tail;
	uint32_t rounds;
	uint32_t round;    /* the next round to pwrite */
	uint32_t granted;  /* rounds the kernel was given (deferred) */
	uint32_t copies;   /* rounds whose copy is queued */
	uint32_t enqueued; /* rounds that will land */
	uint32_t *landed;  /* OPENDS_STAGE_BLOCKS words */
	uint32_t *turn;
	opends_accel_devptr_t landed_dptr;
	opends_accel_devptr_t turn_dptr;
};

/* Where an op lands on the drive, resolved once before it is admitted. */
struct io_plan {
	struct opends_extent *extents;
	uint32_t extent_count;
	struct opends_extent raw; /* the one extent of a raw handle */
	uint64_t req_start;
	uint64_t req_end;
	uint8_t *dst_base;
	bool kernel;        /* whole LBAs land off a dword: a kernel read */
	uint32_t spans;     /* extents it sends commands for */
	uint64_t first_lba; /* first LBA of those */
	uint64_t end_lba;   /* one past the last LBA of those */
};

struct file_op {
	enum file_op_mode mode;
	bool is_write;
	enum file_op_state state;
	struct registered_file *h;
	void *buf_base;
	int chunks_remaining;
	int bounces_outstanding;
	size_t bytes_acc;
	int err;
	bool fill; /* waits for the worker's marker to reach fill_seq */
	uint32_t fill_seq;
	struct bounce_slot bounces[BOUNCE_SLOTS];
	int n_bounces;
	void *bounce_buf;
	/* counted as a reader of the file's extents until released */
	bool held;
	uint64_t lease_wait_ns; /* since when the op waits for the lease */
	uint32_t wr_seen;       /* wr_started of the handle at the acquire */
	bool wr_busy;           /* a write was in flight then */
	struct file_op_write wr;
	uint64_t ticket; /* submission order */
	bool planned;
	bool admitted;
	struct io_plan plan;
	union {
		struct file_op_stream stream;
		struct file_op_async async;
	} u;
};

struct io_cursor {
	struct xnvme_queue *queue;
	uint64_t cur_slba;
	uint8_t *abs_buf;
	size_t remaining;
};

struct driver;
struct handle;

/* One read through the kernel at a time for each worker, in chunks through
 * buf. The default stream writes seq to word when a chunk has landed. */
struct kernel_read {
	void *buf;
	size_t buf_nbytes;
	uint32_t *word;
	opends_accel_devptr_t word_dptr;
	uint32_t seq;
	struct file_op *op;
	uint8_t *dst;
	uint64_t off;
	size_t remaining;
	bool last;
	bool broken;
};

struct io_worker {
	struct driver *drv;
	struct nvme_device *dev;
	struct handle *hdl; /* what it submits on */
	struct xnvme_queue *queue;
	struct kernel_read kread;
	void *edge_buf; /* one block, for the edges of a staged write */
	struct opends_stage_copy *descs; /* one for each op slot */
	opends_accel_devptr_t descs_dptr;
	struct file_op file_op_queue[FILE_OP_QUEUE_SIZE];
	uint32_t queue_head;
	uint32_t queue_tail;
	pthread_t thread;
};

/* An xnvme_dev on a controller for one memory, and the workers that submit
 * on it. A drive holds them by enum opends_mem_kind, and has one only for a
 * memory that has workers. */
struct handle {
	enum opends_mem_kind kind;
	const char *be;
	/* the subsystem to connect, or NULL to join the homi group */
	const char *subnqn;
	struct xnvme_dev *xdev;
	struct io_worker *workers;
	int n_workers;
	uint32_t rr_next;
};
#define MAX_HANDLES AISIO_CONFIG_MEMS

struct nvme_device {
	char dev_uri[XNVME_IDENT_URI_LEN];
	char subnqn[AISIO_NQN_LEN];
	/* mountpoint of its filesystem, empty when it has none */
	char mount[AISIO_CONFIG_MOUNT_MAXLEN];
	/* its own handle, opened on the mount in the read-lease mode
	 * (xal_attach) */
	struct xal *xal;
	int attach_rc; /* why the attach failed; it is tried only once */
	uint32_t nsid;
	uint32_t lba_size;
	uint32_t lba_shift;
	uint32_t mdts_nbytes;
	uint64_t ns_nbytes;
	int fs_read_rc;      /* 1 while the read of the first block is out */
	bool fs_found;       /* the namespace starts with a file system */
	uint8_t fs_uuid[16]; /* its unique id, as xal reads it */
	struct handle handles[MAX_HANDLES];

	/* Read admission, see admit_read(). Under admit_lock. */
	pthread_mutex_t admit_lock;
	uint32_t active_reads;   /* admitted, commands not all done */
	uint64_t next_lba;       /* where the last admitted read ends */
	uint64_t waiting_ticket; /* oldest read refused, NO_WAITER if none */
};

struct driver {
	struct nvme_device devices[MAX_DEVICES];
	int n_devices;
	bool fabrics; /* the drives are NVMe-oF targets, CPU memory only */
	struct aisio_config cfg;  /* from the environment at open */
	uint32_t max_lba_size;    /* largest over the devices */
	uint32_t min_mdts_nbytes; /* smallest over the devices */
	struct buf_entry bufs[MAX_BUF_ENTRIES]; /* sorted by base */
	int buf_count;
	/* entries in CPU memory, 0 lets an op skip the lookup */
	int n_cpu_bufs;
	size_t chunk_nbytes; /* allocation granularity registrations round to */
	struct map_run runs[MAX_MAP_RUNS]; /* disjoint, sorted by base */
	int run_count;

	bool workers_ready;
	opends_accel_ctx_t accel_ctx;
	int gpu_ordinal; /* the accelerator of accel_ctx */

	struct opends_stream streams[MAX_STREAMS];
	int n_streams;
	void *stream_words_host;
	opends_accel_devptr_t stream_words_dptr;

	struct opends_stream_map_entry stream_map[STREAM_MAP_SIZE];

	struct write_buf *write_bufs_free;
	struct write_buf *write_bufs_all;
	int write_buf_count;
	int write_buf_live; /* made or being made, not kept out of the pool */
	pthread_mutex_t write_buf_lock;

	struct registered_file *handles; /* under reg_lock */

	uint64_t next_ticket; /* under submit_lock */
	pthread_mutex_t submit_lock;
	pthread_mutex_t reg_lock;
	pthread_mutex_t alloc_lock;
	pthread_mutex_t attach_lock;
	bool stop;
};

/* Shared between the backend's source files, hidden from the library's
 * users. */
static inline void
release_gate(struct opends_stream *s, uint32_t seq)
{
	__atomic_store_n(s->gate, 2 * seq + 1, __ATOMIC_RELEASE);
}

/* the counters wrap, so compare the signed difference */
static inline void
spin_until(const uint32_t *word, uint32_t target)
{
	while ((int32_t)(__atomic_load_n(word, __ATOMIC_ACQUIRE) - target) < 0)
		;
}

/* opends_aisio.c */
bool opends_aisio_range_registered(struct driver *d, const void *ptr,
                                   size_t size, enum opends_mem_kind kind);
void opends_aisio_future_complete(opends_async_future_t *fut, ssize_t result);

/* opends_aisio.c: what every worker shares, whatever memory it serves. The
 * functions it takes are the worker's own for that memory. */
typedef bool (*worker_dispatch_fn)(struct io_worker *w, struct file_op *op);
typedef void (*worker_reap_fn)(struct io_worker *w, struct file_op *op);
typedef int (*worker_fill_fn)(struct io_worker *w, struct file_op *op,
                              uint8_t *dst, size_t nbytes);
bool opends_aisio_plan_op(struct io_worker *w, struct file_op *op);
void opends_aisio_submit_op(struct io_worker *w, struct file_op *op,
                            worker_fill_fn fill);
ssize_t opends_aisio_retire_op(struct file_op *op);
void opends_aisio_worker_loop(struct io_worker *w, worker_dispatch_fn dispatch,
                              worker_reap_fn reap);

/* opends_aisio_posix.c: writes through the file system, staged in pinned
 * buffers an I/O thread only polls for, and reads through the kernel. */
struct write_buf *opends_write_buf_take(struct driver *d);
int opends_write_buf_take_or_grow(struct driver *d, struct write_buf **out);
void opends_write_buf_put(struct driver *d, struct write_buf *s);
void opends_write_buf_teardown(struct driver *d);
int opends_write_words_setup(struct driver *d, struct io_worker *w, int idx);
void opends_write_init(struct file_op_write *wr, const uint8_t *src,
                       size_t size, off_t file_offset, off_t buf_offset);
void opends_write_geometry(struct driver *d, struct file_op_write *wr);
int opends_stream_write_enqueue(struct driver *d, struct file_op *op,
                                opends_accel_stream_t cus);
int opends_stream_write_enqueue_deferred(struct driver *d, struct file_op *op,
                                         opends_accel_stream_t cus);
bool opends_dispatch_write(struct io_worker *w, struct file_op *op);
void opends_write_poll(struct io_worker *w, struct file_op *op);
void opends_kernel_read_start(struct io_worker *w, struct file_op *op,
                              uint8_t *dst, size_t size, uint64_t req_start);
void opends_kernel_read_poll(struct io_worker *w);
int opends_kernel_read_setup(struct io_worker *w);
void opends_kernel_read_teardown(struct io_worker *w);

/* opends_aisio_cpu.c: the thread of a worker for CPU memory. */
void *opends_cpu_thread_main(void *arg);

#endif /* OPENDS_AISIO_H_ */
