/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * opends_aisio.c - aisio backend for raw-NVMe direct storage.
 *
 * Reads go straight from an NVMe device into GPU memory via xNVMe's upcie-cuda
 * backend (PCIe P2P DMA). The HOMI server ("xnvme homi serve") is the
 * primary of an xNVMe multi-process group and holds the controllers up. This
 * driver joins the same group as a secondary, takes its device set from the
 * group's runtime, and allocates its own I/O queues. A registered file's
 * extents come from xal, which maps the file under a lease held on the
 * registered descriptor, through the handle of the device whose mount holds
 * the file. They are in byte units, and this driver converts to LBAs with
 * its own device geometry.
 *
 * Requires: libxnvme and the CUDA toolkit. The NVMe kernel driver must be
 * unbound from the target device before opends_driver_open runs.
 *
 * A write that lands inside a file's written extents goes the same way in
 * reverse, GPU memory to NVMe by DMA, under the lease. Any other write to a
 * file goes through the mounted file system; see opends_aisio_posix.c.
 *
 * A buffer can also be CPU memory. A second handle of each controller, on
 * xNVMe's plain upcie backend, serves it: from that backend's heap, or the
 * caller's own memory once it is registered. Its workers run the functions
 * of opends_aisio_cpu.c. A drive opens a handle only for a memory that has
 * workers, and a driver without GPU workers makes no accelerator call.
 *
 * OPENDS_AISIO_FABRICS gives an NVMe-oF target in place of the homi group.
 * It is this process's own controller on xNVMe's rdma backend, and such a
 * driver serves CPU memory only.
 */

#define _GNU_SOURCE

#include "opends_aisio.h"

#include <sys/ioctl.h>

#include <linux/nvme_ioctl.h>

#define NO_WAITER UINT64_MAX

static struct driver *drv;
static long use_count;

static inline uint64_t
max_u64(uint64_t a, uint64_t b)
{
	return a > b ? a : b;
}

static inline uint64_t
monotonic_ns(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline void
cpu_relax(void)
{
#if defined(__x86_64__) || defined(__i386__)
	__builtin_ia32_pause();
#elif defined(__aarch64__)
	__asm__ __volatile__("yield");
#endif
}

/* The heap of a memory is the process's, so one device stands in for all of
 * them on an alloc or a free. NULL when the driver does not serve kind. */
static inline struct xnvme_dev *
mem_dev(struct driver *d, enum opends_mem_kind kind)
{
	return d->devices[0].handles[kind].xdev;
}

/* A registration is for the device it is made through, so a range goes
 * through every device that can read into it. */
static int
devices_buf_register(struct driver *d, enum opends_mem_kind kind, void *base,
                     size_t nbytes)
{
	int err = 0;
	int n;

	for (n = 0; n < d->n_devices; n++) {
		err = xnvme_buf_register(d->devices[n].handles[kind].xdev, base,
		                         nbytes);
		if (err < 0) {
			break;
		}
	}
	if (err < 0) {
		while (n-- > 0) {
			xnvme_buf_unregister(d->devices[n].handles[kind].xdev,
			                     base);
		}
	}
	return err;
}

static void
devices_buf_unregister(struct driver *d, enum opends_mem_kind kind, void *base)
{
	for (int i = 0; i < d->n_devices; i++) {
		xnvme_buf_unregister(d->devices[i].handles[kind].xdev, base);
	}
}

/* ------------------------------------------------------------------ */
/*  Buffer table and chunk mappings                                   */
/* ------------------------------------------------------------------ */

static int
buf_lower_bound(const struct driver *d, const void *base)
{
	int lo = 0, hi = d->buf_count;

	while (lo < hi) {
		int mid = lo + (hi - lo) / 2;
		if ((uintptr_t)d->bufs[mid].base < (uintptr_t)base)
			lo = mid + 1;
		else
			hi = mid;
	}
	return lo;
}

static struct buf_entry *
buf_find(struct driver *d, const void *base)
{
	int i = buf_lower_bound(d, base);

	if (i < d->buf_count && d->bufs[i].base == base)
		return &d->bufs[i];
	return NULL;
}

/* The entry whose range holds [ptr, ptr + size), or NULL. */
static const struct buf_entry *
buf_covering(const struct driver *d, const void *ptr, size_t size)
{
	int i = buf_lower_bound(d, ptr);

	if (i < d->buf_count && d->bufs[i].base == ptr)
		i++;
	while (i-- > 0) {
		const struct buf_entry *e = &d->bufs[i];
		uintptr_t off = (uintptr_t)ptr - (uintptr_t)e->base;

		if (off <= e->length && size <= e->length - off)
			return e;
	}
	return NULL;
}

static struct buf_entry *
buf_insert(struct driver *d, const void *base, size_t length, bool owned,
           enum opends_mem_kind kind)
{
	int i = buf_lower_bound(d, base);
	struct buf_entry *e;

	if (d->buf_count >= MAX_BUF_ENTRIES)
		return NULL;
	memmove(&d->bufs[i + 1], &d->bufs[i],
	        (size_t)(d->buf_count - i) * sizeof(*e));
	d->buf_count++;
	e = &d->bufs[i];
	e->base = base;
	e->length = length;
	e->owned = owned;
	e->kind = kind;
	if (kind == OPENDS_MEM_CPU) {
		__atomic_fetch_add(&d->n_cpu_bufs, 1, __ATOMIC_RELEASE);
	}
	return e;
}

static void
buf_remove(struct driver *d, struct buf_entry *e)
{
	int i = (int)(e - d->bufs);

	if (e->kind == OPENDS_MEM_CPU) {
		__atomic_fetch_sub(&d->n_cpu_bufs, 1, __ATOMIC_RELEASE);
	}
	memmove(&d->bufs[i], &d->bufs[i + 1],
	        (size_t)(d->buf_count - i - 1) * sizeof(*e));
	d->buf_count--;
}

/* A chunk mapping also covers neighbouring allocations, which xnvme then
 * cannot refuse, so every op is checked against the table it came from. */
bool
opends_aisio_range_registered(struct driver *d, const void *ptr, size_t size,
                              enum opends_mem_kind kind)
{
	const struct buf_entry *e;
	bool ok;

	pthread_mutex_lock(&d->reg_lock);
	e = buf_covering(d, ptr, size);
	ok = e && e->kind == kind;
	pthread_mutex_unlock(&d->reg_lock);
	return ok;
}

/* The memory of the buffer ptr lies in, which names the workers its op goes
 * to. With one memory served, every buffer is that memory. With both, a
 * pointer in no buffer counts as GPU memory, and its op is refused there. */
static enum opends_mem_kind
buf_kind(struct driver *d, const void *ptr)
{
	enum opends_mem_kind kind = OPENDS_MEM_GPU;
	const struct buf_entry *e;

	if (!mem_dev(d, OPENDS_MEM_GPU)) {
		return OPENDS_MEM_CPU;
	}
	if (!__atomic_load_n(&d->n_cpu_bufs, __ATOMIC_ACQUIRE)) {
		return kind;
	}
	pthread_mutex_lock(&d->reg_lock);
	e = buf_covering(d, ptr, 1);
	if (e) {
		kind = e->kind;
	}
	pthread_mutex_unlock(&d->reg_lock);
	return kind;
}

/* First run ending after addr; runs are disjoint and sorted. */
static int
run_lower_bound(const struct driver *d, uintptr_t addr)
{
	int lo = 0, hi = d->run_count;

	while (lo < hi) {
		int mid = lo + (hi - lo) / 2;
		if (d->runs[mid].base + d->runs[mid].nbytes <= addr)
			lo = mid + 1;
		else
			hi = mid;
	}
	return lo;
}

static void
run_insert(struct driver *d, uintptr_t base, size_t nbytes)
{
	int i = run_lower_bound(d, base);

	memmove(&d->runs[i + 1], &d->runs[i],
	        (size_t)(d->run_count - i) * sizeof(d->runs[0]));
	d->run_count++;
	d->runs[i].base = base;
	d->runs[i].nbytes = nbytes;
	d->runs[i].refs = 1;
}

static void
run_remove(struct driver *d, int i)
{
	memmove(&d->runs[i], &d->runs[i + 1],
	        (size_t)(d->run_count - i - 1) * sizeof(d->runs[0]));
	d->run_count--;
}

struct run_gap {
	uintptr_t base;
	size_t nbytes;
};

/* Map the chunks of [lo, hi) no run covers yet, one registration per gap,
 * and reference every run the range touches. A gap never overlaps a live
 * mapping, which is what xnvme's registry refuses. Returns 0 or a negative
 * errno. */
static int
runs_acquire(struct driver *d, uintptr_t lo, uintptr_t hi)
{
	int err = 0;
	int first = run_lower_bound(d, lo);
	int ngaps = 0, mapped;
	uintptr_t cursor = lo;
	struct run_gap *gaps;

	for (int i = first; i < d->run_count && d->runs[i].base < hi; i++) {
		if (cursor < d->runs[i].base)
			ngaps++;
		cursor = d->runs[i].base + d->runs[i].nbytes;
	}
	if (cursor < hi)
		ngaps++;
	if (d->run_count + ngaps > MAX_MAP_RUNS)
		return -ENOSPC;

	gaps = calloc(ngaps ? (size_t)ngaps : 1, sizeof(*gaps));
	if (!gaps)
		return -ENOMEM;
	ngaps = 0;
	cursor = lo;
	for (int i = first; i < d->run_count && d->runs[i].base < hi; i++) {
		if (cursor < d->runs[i].base) {
			gaps[ngaps].base = cursor;
			gaps[ngaps].nbytes = d->runs[i].base - cursor;
			ngaps++;
		}
		cursor = d->runs[i].base + d->runs[i].nbytes;
	}
	if (cursor < hi) {
		gaps[ngaps].base = cursor;
		gaps[ngaps].nbytes = hi - cursor;
		ngaps++;
	}

	for (mapped = 0; mapped < ngaps; mapped++) {
		err = devices_buf_register(d, OPENDS_MEM_GPU,
		                           (void *)gaps[mapped].base,
		                           gaps[mapped].nbytes);
		if (err < 0) {
			fprintf(stderr,
			        "opends_buf_register: "
			        "xnvme_buf_register(%p, %zu) rc=%d\n",
			        (void *)gaps[mapped].base, gaps[mapped].nbytes,
			        err);
			break;
		}
	}
	if (err < 0) {
		for (int i = 0; i < mapped; i++)
			devices_buf_unregister(d, OPENDS_MEM_GPU,
			                       (void *)gaps[i].base);
		free(gaps);
		return err;
	}

	for (int i = first; i < d->run_count && d->runs[i].base < hi; i++)
		d->runs[i].refs++;
	for (int i = 0; i < ngaps; i++)
		run_insert(d, gaps[i].base, gaps[i].nbytes);
	free(gaps);
	return 0;
}

/* Drop the references [lo, hi) holds; unmap the runs nobody references. */
static void
runs_release(struct driver *d, uintptr_t lo, uintptr_t hi)
{
	int i = run_lower_bound(d, lo);

	while (i < d->run_count && d->runs[i].base < hi) {
		if (--d->runs[i].refs > 0) {
			i++;
			continue;
		}
		devices_buf_unregister(d, OPENDS_MEM_GPU,
		                       (void *)d->runs[i].base);
		run_remove(d, i);
	}
}

static void
runs_clear(struct driver *d)
{
	for (int i = 0; i < d->run_count; i++)
		devices_buf_unregister(d, OPENDS_MEM_GPU,
		                       (void *)d->runs[i].base);
	d->run_count = 0;
}

/* The chunk span a buffer falls in. */
static void
buf_chunks(const struct driver *d, const void *base, size_t size, uintptr_t *lo,
           uintptr_t *hi)
{
	uintptr_t mask = d->chunk_nbytes - 1;

	*lo = (uintptr_t)base & ~mask;
	*hi = ((uintptr_t)base + size + mask) & ~mask;
}

static void *
buf_alloc_locked(struct driver *d, enum opends_mem_kind kind, size_t nbytes)
{
	/* the heap is the process's: any device does for an alloc or a free */
	pthread_mutex_lock(&d->alloc_lock);
	void *p = xnvme_buf_alloc(mem_dev(d, kind), nbytes);
	pthread_mutex_unlock(&d->alloc_lock);
	return p;
}

static void
buf_free_locked(struct driver *d, enum opends_mem_kind kind, void *p)
{
	pthread_mutex_lock(&d->alloc_lock);
	xnvme_buf_free(mem_dev(d, kind), p);
	pthread_mutex_unlock(&d->alloc_lock);
}

/* ------------------------------------------------------------------ */
/*  Staging buffers                                                     */
/* ------------------------------------------------------------------ */

void
opends_aisio_future_complete(opends_async_future_t *fut, ssize_t result)
{
	fut->result = result;
	__atomic_store_n(&fut->done, 1, __ATOMIC_RELEASE);
}

/* Allocate the tail-bounce slot and copy descriptor for a stream. GPU alloc
 * APIs do a device-wide sync, so this must run on a host thread: on the aisio
 * I/O thread it could deadlock waiting on the thread's own gated stream.
 * Returns 0 on success; on failure, the dev_err to report (vendor code or
 * -1), with the fields left zeroed. */
static int
stream_bounce_alloc(struct opends_stream *s, struct driver *d)
{
	s->bounce_buf = NULL;
	s->bounce_desc_host = NULL;
	s->bounce_desc_dev = 0;

	/* DEVICEMAP'd so the I/O thread fills it via host stores and the
	 * kernel reads it on the GPU. Zero-init keeps a bounce-free op
	 * (n_bytes == 0) kernel-safe. */
	void *desc_host = NULL;
	opends_accel_devptr_t desc_dev = 0;
	int rc = opends_accel->host_alloc_mapped(
	        sizeof(struct opends_bounce_copy), &desc_host, &desc_dev);
	if (rc != 0)
		return rc;
	memset(desc_host, 0, sizeof(struct opends_bounce_copy));

	/* One slot suffices: at most one bounce per op, and the per-stream gate
	 * serialises ops. A stream is not bound to a device, so the slot takes
	 * the largest lba_size in the set. */
	void *buf = buf_alloc_locked(d, OPENDS_MEM_GPU, d->max_lba_size);
	if (!buf) {
		opends_accel->host_free(desc_host);
		return -1;
	}

	s->bounce_desc_host = (struct opends_bounce_copy *)desc_host;
	s->bounce_desc_dev = desc_dev;
	s->bounce_buf = buf;
	return 0;
}

static void
stream_bounce_free(struct opends_stream *s, struct driver *d)
{
	if (s->bounce_buf) {
		buf_free_locked(d, OPENDS_MEM_GPU, s->bounce_buf);
		s->bounce_buf = NULL;
	}
	if (s->bounce_desc_host) {
		opends_accel->host_free(s->bounce_desc_host);
		s->bounce_desc_host = NULL;
	}
	s->bounce_desc_dev = 0;
}

/* The extents of a registered file, from the lease taken at registration.
 * xal counts the caller as a reader until the matching release, which is
 * what keeps a writer's open() or truncate() waiting until the DMA is done.
 * An extent without an address cannot be read raw. The handle carries no
 * LBA size, so convert with our own geometry. -EAGAIN: the old map is being
 * recalled, try again later. */
static int
lease_extents(struct registered_file *h, struct opends_extent **out,
              uint32_t *out_n)
{
	struct nvme_device *dev = h->dev;
	struct xal_extents *xe;
	struct opends_extent *ex;
	struct stat st;
	int rc;

	/* A write through the descriptor leaves the map behind. A release
	 * finds that, and the acquire after it maps the file again; the lock
	 * keeps another acquire from taking the old map meanwhile. */
	pthread_mutex_lock(&h->lock);
	if (h->writable && fstat(h->fd, &st) == 0 &&
	    (st.st_size != h->size || st.st_ctim.tv_sec != h->ctime.tv_sec ||
	     st.st_ctim.tv_nsec != h->ctime.tv_nsec)) {
		rc = xal_extents_acquire(dev->xal, h->lease, &xe);
		if (rc == 0) {
			xal_extents_release(dev->xal, h->lease);
			h->size = st.st_size;
			h->ctime = st.st_ctim;
		}
	}
	rc = xal_extents_acquire(dev->xal, h->lease, &xe);
	pthread_mutex_unlock(&h->lock);
	if (rc < 0) {
		return rc;
	}

	ex = calloc(xe->count ? xe->count : 1, sizeof(*ex));
	if (!ex) {
		rc = -ENOMEM;
		goto err;
	}
	for (uint32_t i = 0; i < xe->count; i++) {
		struct xal_extent *e =
		        xal_extent_at(dev->xal, xe->extent_idx + i);
		struct xal_extent_converted b = {0};

		if (!e || (e->flag & XAL_EXTENT_NOADDR)) {
			rc = -ENOENT;
			goto err;
		}
		rc = xal_extent_in_bytes(dev->xal, e, &b);
		if (rc < 0) {
			goto err;
		}
		if (b.start_block & (uint64_t)(dev->lba_size - 1)) {
			rc = -EIO;
			goto err;
		}
		ex[i].file_offset = b.start_offset;
		ex[i].slba = b.start_block >> dev->lba_shift;
		ex[i].length = b.size;
		ex[i].flag = e->flag;
	}
	*out = ex;
	*out_n = xe->count;
	return 0;

err:
	free(ex);
	xal_extents_release(dev->xal, h->lease);
	return rc;
}

/* Whole LBAs cannot be DMAed to a destination off a dword: upcie wants the
 * data buffer dword aligned, and the PRP offset is dword granular. Every LBA
 * boundary of a read lands at the same offset modulo 4, so one test covers
 * them all. A read with no whole LBA is bounced whatever its destination. */
static bool
needs_kernel_read(const struct nvme_device *dev, const uint8_t *dst,
                  size_t size, uint64_t req_start)
{
	uint64_t lba_mask = dev->lba_size - 1;
	uint64_t first_lba = (req_start + lba_mask) & ~lba_mask;
	uintptr_t shift = (uintptr_t)dst - req_start;

	if (size < dev->lba_size ||
	    first_lba + dev->lba_size > req_start + size)
		return false;
	return (shift & (NVME_PRP_OFFSET_ALIGN - 1)) != 0;
}

static int
open_handle(struct driver *d, struct nvme_device *dev, struct handle *h)
{
	struct xnvme_opts opts = {0};

	xnvme_opts_set_defaults(&opts);
	opts.be = h->be;
	if (h->subnqn) {
		/* A fabrics controller is this process's own: there is no
		 * group to join and no heap to size. */
		opts.subnqn = h->subnqn;
	} else {
		/* Joins the group the HOMI server is primary of. Whoever opens
		 * first wins the role election, so a homi_id the server does
		 * not serve would silently make this process the controller
		 * owner; both sides use homi_id 1 by convention unless
		 * overridden. */
		opts.homi_id = d->cfg.homi_id;
		opts.host_heap_size = d->cfg.host_heap_nbytes;
		opts.device_heap_size = d->cfg.device_heap_nbytes;
	}

	h->xdev = xnvme_dev_open(dev->dev_uri, &opts);
	if (!h->xdev && h->subnqn) {
		fprintf(stderr,
		        "aisio open_device: xnvme_dev_open(%s, be=%s, "
		        "subnqn=%s) failed\n",
		        dev->dev_uri, opts.be, h->subnqn);
		return -EIO;
	}
	if (!h->xdev) {
		fprintf(stderr,
		        "aisio open_device: xnvme_dev_open(%s, be=%s, "
		        "homi_id=%u) failed\n",
		        dev->dev_uri, opts.be, d->cfg.homi_id);
		return -EIO;
	}
	/* xNVMe sizes every transfer from the geometry of the handle, which
	 * it derives at the first call of this. */
	(void)xnvme_dev_get_geo(h->xdev);
	return 0;
}

/* An open handle of the device, for what every handle of it answers
 * alike. */
static struct xnvme_dev *
dev_xdev(const struct nvme_device *dev)
{
	for (int i = 0; i < MAX_HANDLES; i++) {
		if (dev->handles[i].xdev) {
			return dev->handles[i].xdev;
		}
	}
	return NULL;
}

static void
close_device(struct nvme_device *dev)
{
	for (int i = MAX_HANDLES - 1; i >= 0; i--) {
		if (dev->handles[i].xdev) {
			xnvme_dev_close(dev->handles[i].xdev);
			dev->handles[i].xdev = NULL;
		}
	}
}

static int
open_device(struct driver *d, struct nvme_device *dev)
{
	const struct xnvme_geo *geo;
	struct xnvme_dev *xdev;
	struct handle *h;
	int err;

	if (d->cfg.workers_per_drive[OPENDS_MEM_GPU]) {
		dev->handles[OPENDS_MEM_GPU].be = opends_accel->xnvme_be;
	}
	if (d->cfg.workers_per_drive[OPENDS_MEM_CPU]) {
		dev->handles[OPENDS_MEM_CPU].be =
		        d->fabrics ? FABRICS_XNVME_BE : HOST_XNVME_BE;
	}
	for (int i = 0; i < MAX_HANDLES; i++) {
		h = &dev->handles[i];
		if (!h->be) {
			continue;
		}
		h->kind = (enum opends_mem_kind)i;
		h->subnqn = d->fabrics ? dev->subnqn : NULL;
		err = open_handle(d, dev, h);
		if (err < 0) {
			close_device(dev);
			return err;
		}
	}

	xdev = dev_xdev(dev);
	geo = xnvme_dev_get_geo(xdev);
	dev->nsid = xnvme_dev_get_nsid(xdev);
	dev->lba_size = geo->lba_nbytes ? geo->lba_nbytes : geo->nbytes;
	dev->mdts_nbytes =
	        geo->mdts_nbytes ? geo->mdts_nbytes : DEFAULT_BOUNCE_SIZE;
	dev->ns_nbytes = geo->tbytes;

	if (dev->lba_size == 0) {
		fprintf(stderr,
		        "aisio open_device(%s): zero geometry from "
		        "xnvme_dev_open (lba_nbytes=%u nbytes=%u "
		        "mdts_nbytes=%u); controller likely needs a PCI reset "
		        "before this open\n",
		        dev->dev_uri, geo->lba_nbytes, geo->nbytes,
		        geo->mdts_nbytes);
		close_device(dev);
		return -EIO;
	}
	if (dev->lba_size & (dev->lba_size - 1)) {
		fprintf(stderr,
		        "aisio open_device(%s): lba_size=%u is not a power of "
		        "2\n",
		        dev->dev_uri, dev->lba_size);
		close_device(dev);
		return -EIO;
	}
	dev->lba_shift = (uint32_t)__builtin_ctz(dev->lba_size);
	pthread_mutex_init(&dev->admit_lock, NULL);
	dev->waiting_ticket = NO_WAITER;

	return 0;
}

static void
close_devices(struct driver *d)
{
	for (int i = 0; i < d->n_devices; i++) {
		struct nvme_device *dev = &d->devices[i];

		if (dev_xdev(dev)) {
			close_device(dev);
			pthread_mutex_destroy(&dev->admit_lock);
		}
	}
}

static int
open_devices(struct driver *d)
{
	int err;

	for (int i = 0; i < d->n_devices; i++) {
		err = open_device(d, &d->devices[i]);
		if (err < 0) {
			close_devices(d);
			return err;
		}
	}

	d->max_lba_size = 0;
	d->min_mdts_nbytes = UINT32_MAX;
	for (int i = 0; i < d->n_devices; i++) {
		struct nvme_device *dev = &d->devices[i];

		if (dev->lba_size > d->max_lba_size) {
			d->max_lba_size = dev->lba_size;
		}
		if (dev->mdts_nbytes < d->min_mdts_nbytes) {
			d->min_mdts_nbytes = dev->mdts_nbytes;
		}
	}

	return 0;
}

/* ------------------------------------------------------------------ */
/*  I/O engine                                                        */
/* ------------------------------------------------------------------ */

static void
chunk_cb(struct xnvme_cmd_ctx *ctx, void *opaque)
{
	struct file_op *op = opaque;
	if (xnvme_cmd_ctx_cpl_status(ctx)) {
		op->err = OPENDS_DEVICE_DRIVER_ERROR;
	} else {
		uint32_t lba_size = op->h->dev->lba_size;
		op->bytes_acc += ((uint64_t)ctx->cmd.nvm.nlb + 1) * lba_size;
	}
	op->chunks_remaining--;
	xnvme_queue_put_cmd_ctx(ctx->async.queue, ctx);
}

static int
submit_middle(struct nvme_device *dev, struct io_cursor *c, struct file_op *op,
              uint64_t middle_lbas)
{
	uint32_t lba_nbytes = dev->lba_size;
	uint64_t max_chunk_lbas = dev->mdts_nbytes >> dev->lba_shift;
	uint64_t lbas_done = 0;
	while (lbas_done < middle_lbas) {
		uint64_t chunk_lbas =
		        XNVME_MIN_U64(middle_lbas - lbas_done, max_chunk_lbas);
		chunk_lbas = XNVME_MIN_U64(chunk_lbas, NVME_MAX_NLB);

		struct xnvme_cmd_ctx *ctx;
		for (;;) {
			ctx = xnvme_queue_get_cmd_ctx(c->queue);
			if (ctx)
				break;
			xnvme_queue_poke(c->queue, 0);
		}
		xnvme_cmd_ctx_set_cb(ctx, chunk_cb, op);

		uint16_t nlb = (uint16_t)(chunk_lbas - 1);
		uint64_t chunk_slba = c->cur_slba + lbas_done;
		uint8_t *buf_chunk = c->abs_buf + lbas_done * lba_nbytes;

		op->chunks_remaining++;
		int srv = op->is_write
		                  ? xnvme_nvm_write(ctx, dev->nsid, chunk_slba,
		                                    nlb, buf_chunk, NULL)
		                  : xnvme_nvm_read(ctx, dev->nsid, chunk_slba,
		                                   nlb, buf_chunk, NULL);
		if (srv == -EBUSY) {
			op->chunks_remaining--;
			xnvme_queue_put_cmd_ctx(c->queue, ctx);
			xnvme_queue_poke(c->queue, 0);
			continue;
		}
		if (srv < 0) {
			op->chunks_remaining--;
			xnvme_queue_put_cmd_ctx(c->queue, ctx);
			op->err = OPENDS_DEVICE_DRIVER_ERROR;
			return -1;
		}

		lbas_done += chunk_lbas;
	}

	c->cur_slba += middle_lbas;
	c->abs_buf += middle_lbas * lba_nbytes;
	c->remaining -= middle_lbas * lba_nbytes;
	return 0;
}

static void
bounce_cb(struct xnvme_cmd_ctx *ctx, void *opaque)
{
	struct file_op *op = opaque;
	if (xnvme_cmd_ctx_cpl_status(ctx) && !op->err)
		op->err = OPENDS_DEVICE_DRIVER_ERROR;
	op->bounces_outstanding--;
	xnvme_queue_put_cmd_ctx(ctx->async.queue, ctx);
}

static int
submit_bounce_read(struct io_worker *w, struct file_op *op, void *bounce_buf,
                   uint8_t *abs_dst, uint64_t slba, size_t src_off,
                   size_t nbytes)
{
	struct nvme_device *dev = w->dev;

	if (op->n_bounces >= BOUNCE_SLOTS || src_off + nbytes > dev->lba_size) {
		op->err = OPENDS_INTERNAL_ERROR;
		return -1;
	}

	int slot = op->n_bounces;
	uint8_t *bounce = (uint8_t *)bounce_buf + (size_t)slot * dev->lba_size;
	uint16_t nlb = 0;

	for (;;) {
		struct xnvme_cmd_ctx *ctx;
		for (;;) {
			ctx = xnvme_queue_get_cmd_ctx(w->queue);
			if (ctx)
				break;
			xnvme_queue_poke(w->queue, 0);
		}
		xnvme_cmd_ctx_set_cb(ctx, bounce_cb, op);

		int srv =
		        xnvme_nvm_read(ctx, dev->nsid, slba, nlb, bounce, NULL);
		if (srv == -EBUSY) {
			xnvme_queue_put_cmd_ctx(w->queue, ctx);
			xnvme_queue_poke(w->queue, 0);
			continue;
		}
		if (srv < 0) {
			xnvme_queue_put_cmd_ctx(w->queue, ctx);
			op->err = OPENDS_DEVICE_DRIVER_ERROR;
			return -1;
		}
		break;
	}

	op->bounces[slot].dst = abs_dst;
	op->bounces[slot].src = bounce + src_off;
	op->bounces[slot].nbytes = nbytes;
	op->n_bounces = slot + 1;

	op->bounces_outstanding++;
	op->bytes_acc += nbytes;
	return 0;
}

static int
submit_stream_bounce(struct io_worker *w, struct file_op *op, uint8_t *abs_dst,
                     uint64_t cur_slba, size_t nbytes)
{
	struct opends_stream *s = op->u.stream.opends_stream;

	if (op->n_bounces) {
		op->err = OPENDS_INTERNAL_ERROR;
		return -1;
	}
	if (submit_bounce_read(w, op, s->bounce_buf, abs_dst, cur_slba, 0,
	                       nbytes) < 0)
		return -1;

	s->bounce_desc_host->dst = (uint64_t)(uintptr_t)abs_dst;
	s->bounce_desc_host->src = (uint64_t)(uintptr_t)s->bounce_buf;
	return 0;
}

static int
submit_host_bounce(struct io_worker *w, struct file_op *op, uint8_t *abs_dst,
                   uint64_t slba, size_t src_off, size_t nbytes)
{
	if (!op->bounce_buf)
		op->bounce_buf = buf_alloc_locked(
		        w->drv, w->hdl->kind,
		        BOUNCE_SLOTS * (size_t)w->dev->lba_size);
	if (!op->bounce_buf) {
		op->err = OPENDS_INTERNAL_ERROR;
		return -1;
	}
	return submit_bounce_read(w, op, op->bounce_buf, abs_dst, slba, src_off,
	                          nbytes);
}

static int
submit_partial(struct io_worker *w, struct file_op *op, uint8_t *abs_dst,
               uint64_t slba, size_t src_off, size_t nbytes)
{
	if (w->drv->cfg.assume_aligned_only) {
		op->err = OPENDS_INVALID_VALUE;
		return -1;
	}
	if (op->mode == FILE_OP_STREAM) {
		if (src_off) {
			op->err = OPENDS_INVALID_VALUE;
			return -1;
		}
		return submit_stream_bounce(w, op, abs_dst, slba, nbytes);
	}
	return submit_host_bounce(w, op, abs_dst, slba, src_off, nbytes);
}

static bool
raw_write_allowed(const struct nvme_device *dev, const uint8_t *src,
                  size_t size, uint64_t start)
{
	if (!size) {
		return true;
	}
	if ((start | size) & (dev->lba_size - 1)) {
		return false;
	}
	if ((uintptr_t)src & (NVME_PRP_OFFSET_ALIGN - 1)) {
		return false;
	}
	return start < dev->ns_nbytes;
}

/* True when every byte of [start, end) is in an extent whose blocks hold the
 * file's data: not unwritten, not shared. The extents are in file order. */
static bool
range_covered(const struct opends_extent *ex, uint32_t n, uint64_t start,
              uint64_t end)
{
	uint64_t pos = start;

	for (uint32_t i = 0; i < n && pos < end; i++) {
		uint64_t ext_end = ex[i].file_offset + ex[i].length;

		if (ex[i].file_offset > pos) {
			return false;
		}
		if (ext_end > pos) {
			if (ex[i].flag) {
				return false;
			}
			pos = ext_end;
		}
	}
	return pos >= end;
}

/* True when the file holds data blocks of its own for all of [start, end), at
 * or below the file size: a DMA cannot move the size. */
static bool
range_is_data(const struct registered_file *h, const struct opends_extent *ex,
              uint32_t n, uint64_t start, uint64_t end)
{
	struct stat st;
	int err;

	err = fstat(h->fd, &st);
	if (err < 0 || end > (uint64_t)st.st_size) {
		return false;
	}
	return range_covered(ex, n, start, end);
}

/* Whether a write to a file goes by DMA: the device would take it from a raw
 * handle and the file holds data blocks for all of it, so it changes no
 * mapping. The op takes the extents again when it starts. A write that does
 * not qualify is staged, which is always safe. */
static bool
write_by_dma(struct driver *d, struct registered_file *h, const uint8_t *src,
             size_t size, off_t file_offset)
{
	uint64_t start = (uint64_t)file_offset;
	struct opends_extent *ex;
	uint32_t n;
	bool dma;
	int err;

	if (!size || file_offset < 0 || size > UINT64_MAX - start) {
		return false;
	}
	if (!raw_write_allowed(h->dev, src, size, start)) {
		return false;
	}
	/* the kernel refuses a read-only descriptor, and reads the edges of a
	 * write-only one through a second open, which waits for the lease */
	if (!h->writable || !h->readable) {
		return false;
	}
	/* the kernel appends, or returns when the data is stable */
	if (h->oflags & (O_APPEND | O_DSYNC)) {
		return false;
	}
	if (!opends_aisio_range_registered(d, src, size, OPENDS_MEM_GPU)) {
		return false;
	}
	err = lease_extents(h, &ex, &n);
	if (err < 0) {
		return false;
	}
	dma = range_is_data(h, ex, n, start, start + size);
	free(ex);
	xal_extents_release(h->dev->xal, h->lease);
	return dma;
}

/* Queue zeros for a part of a read that no extent covers, with the worker's
 * marker behind them on the default stream. The file system reads a hole as
 * zeros and counts it. A stream read has no such fill. */
static int
gpu_zero_fill(struct io_worker *w, struct file_op *op, uint8_t *dst,
              size_t nbytes)
{
	struct kernel_read *k = &w->kread;
	int err;

	/* a write by DMA was chosen for a range with data blocks all over */
	if (op->is_write) {
		op->err = OPENDS_INTERNAL_ERROR;
		return -1;
	}
	if (op->mode == FILE_OP_STREAM || !opends_accel->fill_dev_async ||
	    !opends_accel->stream_write_value32) {
		op->err = OPENDS_INVALID_VALUE;
		return -1;
	}
	err = opends_accel->fill_dev_async(dst, nbytes);
	if (err != 0) {
		op->err = OPENDS_DEVICE_DRIVER_ERROR;
		return -1;
	}
	err = opends_accel->stream_write_value32(NULL, k->word_dptr,
	                                         k->seq + 1);
	if (err != 0) {
		op->err = OPENDS_DEVICE_DRIVER_ERROR;
		return -1;
	}
	k->seq++;
	op->fill = true;
	op->fill_seq = k->seq;
	op->bytes_acc += nbytes;
	return 0;
}

static bool
fill_landed(const struct io_worker *w, const struct file_op *op)
{
	uint32_t word;

	if (!op->fill) {
		return true;
	}
	word = __atomic_load_n(w->kread.word, __ATOMIC_ACQUIRE);
	return (int32_t)(word - op->fill_seq) >= 0;
}

#define LEASE_WAIT_NS 5000000000ull

/* True while an op may go on waiting for a lease: the old map is being
 * recalled, or another process has the file open. */
static bool
lease_wait(const struct driver *d, struct file_op *op)
{
	uint64_t now = monotonic_ns();

	if (__atomic_load_n(&d->stop, __ATOMIC_ACQUIRE)) {
		return false;
	}
	if (!op->lease_wait_ns) {
		op->lease_wait_ns = now;
	}
	return now - op->lease_wait_ns < LEASE_WAIT_NS;
}

/* Resolve where a read of any handle, a write of a raw handle or a write to
 * a file by DMA lands on the drive; a staged write to a file takes
 * opends_dispatch_write. Sets op->err on failure, and clears op->planned
 * while the map is being recalled. */
static void
plan_io_op(struct io_worker *w, struct file_op *op)
{
	struct driver *d = w->drv;
	struct nvme_device *dev = w->dev;
	struct io_plan *p = &op->plan;
	uint32_t lba_mask = dev->lba_size - 1;
	size_t size;
	int err = 0;

	memset(p, 0, sizeof(*p));
	if (dev->lba_size == 0) {
		op->err = OPENDS_INTERNAL_ERROR;
		return;
	}
	if ((dev->mdts_nbytes >> dev->lba_shift) == 0) {
		op->err = OPENDS_INVALID_VALUE;
		return;
	}

	if (op->mode == FILE_OP_STREAM) {
		size = *op->u.stream.size_p;
		p->req_start = (uint64_t)*op->u.stream.file_offset_p;
		p->dst_base =
		        (uint8_t *)op->buf_base + *op->u.stream.buf_offset_p;
	} else {
		size = op->u.async.size;
		p->req_start = (uint64_t)op->u.async.file_offset;
		p->dst_base = (uint8_t *)op->buf_base + op->u.async.buf_offset;
	}
	/* DMA was chosen for a write to a file on the values of the call */
	if (op->is_write && !op->h->raw &&
	    (size != op->wr.size ||
	     p->req_start != (uint64_t)op->wr.file_offset ||
	     p->dst_base != op->wr.src)) {
		op->err = OPENDS_INVALID_VALUE;
		return;
	}
	if (!opends_aisio_range_registered(d, p->dst_base, size,
	                                   w->hdl->kind)) {
		op->err = OPENDS_MEMORY_NOT_REGISTERED;
		return;
	}
	if (size > UINT64_MAX - p->req_start) {
		op->err = OPENDS_INVALID_VALUE;
		return;
	}
	p->req_end = p->req_start + size;
	if (op->is_write ? !op->h->writable : !op->h->readable) {
		op->err = OPENDS_INVALID_FILE_OPEN_FLAG;
		return;
	}
	if (op->is_write &&
	    !raw_write_allowed(dev, p->dst_base, size, p->req_start)) {
		op->err = OPENDS_INVALID_VALUE;
		return;
	}
	if (!op->is_write &&
	    needs_kernel_read(dev, p->dst_base, size, p->req_start)) {
		/* a raw handle has no kernel read path */
		if (d->cfg.assume_aligned_only || op->mode == FILE_OP_STREAM ||
		    op->h->raw) {
			op->err = OPENDS_INVALID_VALUE;
			return;
		}
		/* read by the kernel: no commands, so not admitted */
		p->kernel = true;
		return;
	}

	if (op->h->raw) {
		/* A raw handle is one extent spanning the namespace. */
		p->raw = (struct opends_extent){0, 0, dev->ns_nbytes, 0};
		p->extents = &p->raw;
		p->extent_count = 1;
	} else {
		op->wr_seen =
		        __atomic_load_n(&op->h->wr_started, __ATOMIC_ACQUIRE);
		op->wr_busy = __atomic_load_n(&op->h->wr_done,
		                              __ATOMIC_ACQUIRE) != op->wr_seen;
		err = lease_extents(op->h, &p->extents, &p->extent_count);
	}
	if (err == -EAGAIN && lease_wait(d, op)) {
		/* the old map is being recalled: plan again on a later pass */
		op->planned = false;
		return;
	}
	op->lease_wait_ns = 0;
	if (err < 0) {
		op->err = OPENDS_FS_SETUP_ERROR;
		return;
	}
	/* the file may have changed since the call chose DMA for a write */
	if (op->is_write && !op->h->raw &&
	    !range_is_data(op->h, p->extents, p->extent_count, p->req_start,
	                   p->req_end)) {
		free(p->extents);
		p->extents = NULL;
		p->extent_count = 0;
		xal_extents_release(op->h->dev->xal, op->h->lease);
		op->err = OPENDS_FS_SETUP_ERROR;
		return;
	}
	op->held = !op->h->raw;

	for (uint32_t i = 0; i < p->extent_count; i++) {
		const struct opends_extent *e = &p->extents[i];
		uint64_t ext_start = e->file_offset;
		uint64_t span_start = max_u64(p->req_start, ext_start);
		uint64_t span_end =
		        XNVME_MIN_U64(p->req_end, ext_start + e->length);

		if (ext_start >= p->req_end) {
			break;
		}
		/* an unwritten extent is filled, not read */
		if (span_start >= span_end ||
		    (e->flag & XAL_EXTENT_UNWRITTEN)) {
			continue;
		}
		if (!p->spans) {
			p->first_lba = e->slba + ((span_start - ext_start) >>
			                          dev->lba_shift);
		}
		p->end_lba = e->slba + ((span_end - ext_start + lba_mask) >>
		                        dev->lba_shift);
		p->spans++;
	}
}

/* Whether the drive should take this read now. A read of several commands
 * that starts away from where the last one ended is slow while other commands
 * are in flight, so it waits until no admitted read has any. The oldest
 * refused read goes first and holds back younger ones. Each device admits on
 * its own, so a read on one drive never waits for another to drain. At queue
 * depth 1 no read waits: a read alone has one command in flight then. The
 * rule can be turned off, since not every drive is slow on such reads. */
static bool
admit_read(struct io_worker *w, struct file_op *op)
{
	struct nvme_device *dev = w->dev;
	const struct io_plan *p = &op->plan;
	bool one_cmd = p->spans == 1 && p->end_lba - p->first_lba <=
	                                        dev->mdts_nbytes >>
	                                        dev->lba_shift;
	bool continues;
	bool admit;

	if (!w->drv->cfg.read_admission || w->drv->cfg.queue_depth == 1) {
		return true;
	}

	pthread_mutex_lock(&dev->admit_lock);
	/* a read that starts inside an LBA shares it with the last one */
	continues = p->first_lba == dev->next_lba ||
	            p->first_lba + 1 == dev->next_lba;
	if (dev->active_reads == 0) {
		admit = op->ticket <= dev->waiting_ticket;
	} else {
		admit = (one_cmd || continues) &&
		        op->ticket < dev->waiting_ticket;
	}
	if (admit) {
		op->admitted = true;
		dev->active_reads++;
		dev->next_lba = p->end_lba;
		if (dev->waiting_ticket == op->ticket) {
			dev->waiting_ticket = NO_WAITER;
		}
	} else if (op->ticket < dev->waiting_ticket) {
		dev->waiting_ticket = op->ticket;
	}
	pthread_mutex_unlock(&dev->admit_lock);

	return admit;
}

static void
retire_read(struct nvme_device *dev, struct file_op *op)
{
	if (!op->admitted) {
		return;
	}
	op->admitted = false;
	pthread_mutex_lock(&dev->admit_lock);
	dev->active_reads--;
	pthread_mutex_unlock(&dev->admit_lock);
}

/* Plan a PENDING op and have its read admitted. Returns true while the op
 * has to stay pending: for its map, or for the drive to take it. */
bool
opends_aisio_plan_op(struct io_worker *w, struct file_op *op)
{
	bool behind;

	if (!op->planned && !op->is_write) {
		/* behind the waiting read it waits its turn: no lease yet */
		pthread_mutex_lock(&w->dev->admit_lock);
		behind = op->ticket > w->dev->waiting_ticket;
		pthread_mutex_unlock(&w->dev->admit_lock);
		if (behind) {
			return true;
		}
	}
	if (!op->planned) {
		op->chunks_remaining = 0;
		op->bounces_outstanding = 0;
		op->bytes_acc = 0;
		op->err = 0;
		op->n_bounces = 0;
		op->fill = false;
		op->held = false;
		op->planned = true;
		plan_io_op(w, op);
		if (!op->planned) {
			return true;
		}
	}
	return !op->err && !op->is_write && op->plan.spans &&
	       !admit_read(w, op);
}

/* Send the commands of a planned op. fill gives a read the zeros of a part
 * no extent covers. */
void
opends_aisio_submit_op(struct io_worker *w, struct file_op *op,
                       worker_fill_fn fill)
{
	struct nvme_device *dev = w->dev;
	struct io_plan *p = &op->plan;
	uint64_t req_start = p->req_start;
	uint64_t req_end = p->req_end;
	uint8_t *dst_base = p->dst_base;
	struct opends_extent *extents = p->extents;
	uint32_t extent_count = p->extent_count;
	uint32_t lba_shift = dev->lba_shift;
	uint32_t lba_mask = dev->lba_size - 1;
	uint64_t covered = req_start;
	uint64_t file_end;
	struct stat st;
	int err;

	for (uint32_t i = 0; i < extent_count; i++) {
		const struct opends_extent *e = &extents[i];
		uint64_t ext_start = e->file_offset;
		uint64_t ext_end = ext_start + e->length;
		if (ext_start >= req_end)
			break;

		uint64_t span_start = max_u64(req_start, ext_start);
		uint64_t span_end = XNVME_MIN_U64(req_end, ext_end);
		if (span_start >= span_end)
			continue;
		if (span_start > covered &&
		    fill(w, op, dst_base + (covered - req_start),
		         span_start - covered) < 0)
			goto out;
		covered = span_end;

		uint64_t off_in_ext = span_start - ext_start;
		size_t buf_off = span_start - req_start;
		uint8_t *abs_dst = dst_base + buf_off;
		uint64_t cur_slba = e->slba + (off_in_ext >> lba_shift);
		size_t remaining = span_end - span_start;

		if (e->flag & XAL_EXTENT_UNWRITTEN) {
			err = fill(w, op, abs_dst, remaining);
			if (err < 0) {
				goto out;
			}
			continue;
		}

		size_t head_off = off_in_ext & lba_mask;
		if (head_off) {
			size_t head_bytes = dev->lba_size - head_off;

			if (head_bytes > remaining)
				head_bytes = remaining;
			if (submit_partial(w, op, abs_dst, cur_slba, head_off,
			                   head_bytes) < 0)
				goto out;
			cur_slba++;
			abs_dst += head_bytes;
			remaining -= head_bytes;
		}

		size_t tail_bytes = remaining & lba_mask;
		uint64_t middle_lbas = (remaining - tail_bytes) >> lba_shift;
		if (middle_lbas) {
			struct io_cursor c = {
			        .queue = w->queue,
			        .cur_slba = cur_slba,
			        .abs_buf = abs_dst,
			        .remaining = remaining,
			};
			if (submit_middle(dev, &c, op, middle_lbas) < 0) {
				goto out;
			}
			cur_slba = c.cur_slba;
			abs_dst = c.abs_buf;
			remaining = c.remaining;
		}

		if (tail_bytes) {
			if (submit_partial(w, op, abs_dst, cur_slba, 0,
			                   tail_bytes) < 0)
				goto out;
		}
	}
	if (covered < req_end && !op->h->raw) {
		/* a hole up to the end of the file, or the end itself */
		file_end = covered;
		if (fstat(op->h->fd, &st) == 0) {
			file_end = XNVME_MIN_U64(req_end, (uint64_t)st.st_size);
		}
		if (file_end > covered) {
			fill(w, op, dst_base + (covered - req_start),
			     file_end - covered);
		}
	}
out:
	if (extents != &p->raw)
		free(extents);
	p->extents = NULL;
}

static void
park_gate_cb(void *arg)
{
	struct file_op *op = arg;
	struct opends_stream *s = op->u.stream.opends_stream;
	uint32_t seq = op->u.stream.seq;

	__atomic_store_n(s->gate, 2 * seq, __ATOMIC_RELEASE);
	spin_until(s->gate, 2 * seq + 1);
}

static int
gpu_bounce_copies(struct file_op *op)
{
	for (int i = 0; i < op->n_bounces; i++) {
		if (opends_accel->copy(op->bounces[i].dst, op->bounces[i].src,
		                       op->bounces[i].nbytes) != 0)
			return -1;
	}
	return 0;
}

/* Count the op out as a reader once its DMA is done. xal says -ESTALE when a
 * writer got past the lease meanwhile; the blocks may then not be the file's.
 * It says so for a write through OpenDS too, which frees no block, so the
 * op stands. */
static void
release_extents(struct file_op *op)
{
	struct registered_file *h = op->h;
	int rc;

	if (!op->held) {
		return;
	}
	rc = xal_extents_release(h->dev->xal, h->lease);
	op->held = false;
	if (rc == -ESTALE &&
	    (op->wr_busy || __atomic_load_n(&h->wr_started, __ATOMIC_ACQUIRE) !=
	                            op->wr_seen)) {
		rc = 0;
	}
	if (rc < 0 && !op->err) {
		op->err = OPENDS_FS_SETUP_ERROR;
	}
}

/* Count an op whose commands are done out of its extents and of the admitted
 * reads. What is left of it then needs no drive, so this may come before the
 * op completes, and again when it does. Returns what the op reports: the
 * bytes it moved, or its error negated. */
ssize_t
opends_aisio_retire_op(struct file_op *op)
{
	off_t page, lo, hi;

	/* the kernel did not see a write by DMA: the cached pages it touched
	 * are old, and only whole pages are dropped */
	if (op->held && op->is_write) {
		page = sysconf(_SC_PAGESIZE);
		lo = op->wr.file_offset & ~(page - 1);
		hi = (op->wr.file_offset + (off_t)op->wr.size + page - 1) &
		     ~(page - 1);
		posix_fadvise(op->h->fd, lo, hi - lo, POSIX_FADV_DONTNEED);
	}
	release_extents(op);
	retire_read(op->h->dev, op);
	return op->err ? -(ssize_t)op->err : (ssize_t)op->bytes_acc;
}

static void
gpu_complete_read(struct file_op *op)
{
	ssize_t n = opends_aisio_retire_op(op);

	if (op->mode == FILE_OP_STREAM) {
		struct opends_stream *s = op->u.stream.opends_stream;
		uint32_t tail_bytes = (op->err || !op->n_bounces)
		                              ? 0
		                              : (uint32_t)op->bounces[0].nbytes;

		*op->u.stream.bytes_read_p = n;
		s->bounce_desc_host->n_bytes = tail_bytes;
		release_gate(s, op->u.stream.seq);
		__atomic_store_n(&op->state, FILE_OP_FREE, __ATOMIC_RELEASE);
		return;
	}

	if (!op->err && gpu_bounce_copies(op) < 0)
		n = -(ssize_t)OPENDS_DEVICE_DRIVER_ERROR;

	opends_aisio_future_complete(op->u.async.future, n);
	__atomic_store_n(&op->state, FILE_OP_FREE, __ATOMIC_RELEASE);
}

/* ------------------------------------------------------------------ */
/*  Writes                                                            */
/* ------------------------------------------------------------------ */

/* A write to a raw handle goes to the device as a read does. A write to a
 * file does too when write_by_dma() took it at its call, and is staged
 * through the file system otherwise. */
static inline bool
write_to_file(bool is_write, const struct registered_file *h)
{
	return is_write && !h->raw;
}

static inline bool
write_is_staged(const struct file_op *op)
{
	return write_to_file(op->is_write, op->h) && !op->wr.dma;
}

/* Start a PENDING op. Returns true when it has to stay pending: a write
 * that waits for a buffer, or an op that waits for its map, for the kernel
 * read buffer or to be admitted. */
static bool
gpu_dispatch(struct io_worker *w, struct file_op *op)
{
	if (write_is_staged(op)) {
		return opends_dispatch_write(w, op);
	}
	if (opends_aisio_plan_op(w, op)) {
		return true;
	}
	if (!op->err && op->plan.kernel) {
		if (w->kread.broken) {
			op->err = OPENDS_DEVICE_DRIVER_ERROR;
		} else if (w->kread.op) {
			/* the buffer is in use: stay pending */
			return true;
		}
	}
	__atomic_store_n(&op->state, FILE_OP_IN_FLIGHT, __ATOMIC_RELEASE);
	if (op->err) {
		return false;
	}
	if (op->plan.kernel) {
		opends_kernel_read_start(w, op, op->plan.dst_base,
		                         op->plan.req_end - op->plan.req_start,
		                         op->plan.req_start);
	} else {
		opends_aisio_submit_op(w, op, gpu_zero_fill);
	}
	return false;
}

static void
gpu_reap(struct io_worker *w, struct file_op *op)
{
	if (write_is_staged(op)) {
		opends_write_poll(w, op);
		return;
	}
	if (w->kread.op == op) {
		opends_kernel_read_poll(w);
	}
	if (op->chunks_remaining || op->bounces_outstanding) {
		return;
	}
	/* the fill needs no extents or drive, and may wait for a stream */
	opends_aisio_retire_op(op);
	if (fill_landed(w, op)) {
		gpu_complete_read(op);
	}
}

/* Service a PENDING stream op: dispatch it once its stream has reached it,
 * otherwise leave it for a later pass. Returns true while it is still gated
 * or has to stay pending. A read, and a write that stages nothing, publish
 * 2*seq on the gate on arrival; a staged write has reached the stream when
 * its first round has landed. The gate is a free-running counter (an arrival
 * publish and this thread's release each tick it), so compare with
 * serial/cyclic arithmetic to match the device-side GEQ wait, keeping the
 * sequence wrap-safe. */
static bool
poll_stream_pending(struct io_worker *w, struct file_op *op)
{
	uint32_t gate;

	if (write_is_staged(op) && op->wr.rounds) {
		if (!op->err &&
		    __atomic_load_n(op->wr.landed, __ATOMIC_ACQUIRE) < 1)
			return true;
	} else {
		gate = __atomic_load_n(op->u.stream.opends_stream->gate,
		                       __ATOMIC_ACQUIRE);
		if ((int32_t)(gate - 2 * op->u.stream.seq) < 0)
			return true;
	}
	return gpu_dispatch(w, op);
}

/* A PENDING op of a GPU worker: a stream op waits for its stream. */
static bool
gpu_pending(struct io_worker *w, struct file_op *op)
{
	if (op->mode == FILE_OP_STREAM) {
		return poll_stream_pending(w, op);
	}
	return gpu_dispatch(w, op);
}

/* The loop of a worker's thread, until the driver stops. dispatch starts a
 * PENDING op and says whether it has to stay pending. reap polls one in
 * flight. */
void
opends_aisio_worker_loop(struct io_worker *w, worker_dispatch_fn dispatch,
                         worker_reap_fn reap)
{
	struct driver *d = w->drv;
	uint64_t idle_spin_ns = (uint64_t)d->cfg.idle_spin_us * 1000;
	uint64_t spin_until_ns = 0;
	bool busy_spin = d->cfg.busy_spin;
	bool stay_hot = true;

	for (;;) {
		bool busy = false;

		uint32_t head =
		        __atomic_load_n(&w->queue_head, __ATOMIC_ACQUIRE);
		for (uint32_t i = w->queue_tail; i != head; i++) {
			struct file_op *op =
			        &w->file_op_queue[i & FILE_OP_QUEUE_MASK];
			switch (__atomic_load_n(&op->state, __ATOMIC_ACQUIRE)) {
			case FILE_OP_PENDING:
				if (dispatch(w, op)) {
					busy = true;
				}
				break;
			case FILE_OP_IN_FLIGHT: reap(w, op); break;
			default: break;
			}
		}

		while (w->queue_tail != head) {
			struct file_op *op =
			        &w->file_op_queue[w->queue_tail &
			                          FILE_OP_QUEUE_MASK];
			if (__atomic_load_n(&op->state, __ATOMIC_ACQUIRE) !=
			    FILE_OP_FREE)
				break;
			__atomic_store_n(&w->queue_tail, w->queue_tail + 1,
			                 __ATOMIC_RELEASE);
		}

		if (w->queue_tail != head)
			busy = true;

		if (__atomic_load_n(&d->stop, __ATOMIC_ACQUIRE) && !busy)
			break;

		if (busy) {
			stay_hot = true;
			xnvme_queue_poke(w->queue, 0);
		}

		if (busy_spin) {
			cpu_relax();
		} else if (busy) {
			sched_yield();
		} else {
			if (stay_hot) {
				spin_until_ns = monotonic_ns() + idle_spin_ns;
				stay_hot = false;
			}
			if (monotonic_ns() < spin_until_ns) {
				sched_yield();
			} else {
				struct timespec ts = {0, 100000};
				nanosleep(&ts, NULL);
			}
		}
	}
}

static void *
gpu_thread_main(void *arg)
{
	struct io_worker *w = arg;

	opends_accel->ctx_set(w->drv->accel_ctx);
	opends_aisio_worker_loop(w, gpu_pending, gpu_reap);
	return NULL;
}

static int
mask_nth_cpu(uint64_t mask, int n)
{
	for (int cpu = 0; cpu < 64; cpu++)
		if (((mask >> cpu) & 1) && n-- == 0)
			return cpu;
	return -1;
}

/* What a GPU worker holds besides its queue: the words and descriptors its
 * writes are staged with, its marker word and the buffer of its kernel
 * reads. idx is its place among the workers. Returns 0, or -1 with what it
 * got left for gpu_worker_teardown. */
static int
gpu_worker_setup(struct io_worker *w, int idx)
{
	struct driver *d = w->drv;
	size_t word = MAX_STREAMS + (size_t)idx;
	int err;

	err = opends_write_words_setup(d, w, idx);
	if (err < 0) {
		return -1;
	}
	err = posix_memalign(&w->edge_buf, OPENDS_DIRECT_ALIGN,
	                     OPENDS_DIRECT_ALIGN);
	if (err != 0) {
		w->edge_buf = NULL;
		return -1;
	}
	w->kread.word = (uint32_t *)d->stream_words_host + word;
	w->kread.word_dptr = d->stream_words_dptr + word * sizeof(uint32_t);
	if (!d->cfg.assume_aligned_only) {
		err = opends_kernel_read_setup(w);
		if (err < 0) {
			return -1;
		}
	}
	return 0;
}

static void
gpu_worker_teardown(struct io_worker *w)
{
	opends_kernel_read_teardown(w);
	free(w->edge_buf);
	w->edge_buf = NULL;
	if (w->descs) {
		opends_accel->host_free(w->descs);
		w->descs = NULL;
	}
}

static void
workers_stop(struct driver *d)
{
	__atomic_store_n(&d->stop, true, __ATOMIC_RELEASE);
	for (int di = 0; di < d->n_devices; di++) {
		struct nvme_device *dev = &d->devices[di];

		for (int hi = 0; hi < MAX_HANDLES; hi++) {
			struct handle *h = &dev->handles[hi];

			for (int i = 0; i < h->n_workers; i++) {
				pthread_join(h->workers[i].thread, NULL);
			}
		}
	}
}

/* Free the nw worker slots of h, started or not: one that failed in setup
 * holds what it got. */
static void
handle_free(struct driver *d, struct handle *h, int nw)
{
	if (!h->workers) {
		return;
	}
	for (int i = 0; i < nw; i++) {
		struct io_worker *w = &h->workers[i];

		for (uint32_t s = 0; s < FILE_OP_QUEUE_SIZE; s++) {
			struct file_op *op = &w->file_op_queue[s];

			if (op->bounce_buf) {
				buf_free_locked(d, h->kind, op->bounce_buf);
				op->bounce_buf = NULL;
			}
		}
		if (w->queue) {
			xnvme_queue_term(w->queue);
			w->queue = NULL;
		}
		if (h->kind == OPENDS_MEM_GPU) {
			gpu_worker_teardown(w);
		}
	}
	free(h->workers);
	h->workers = NULL;
	h->n_workers = 0;
}

static void
workers_free(struct driver *d)
{
	for (int di = 0; di < d->n_devices; di++) {
		struct nvme_device *dev = &d->devices[di];

		for (int hi = 0; hi < MAX_HANDLES; hi++) {
			handle_free(d, &dev->handles[hi],
			            d->cfg.workers_per_drive[hi]);
		}
	}
}

static void
fs_read_cb(struct xnvme_cmd_ctx *ctx, void *opaque)
{
	struct nvme_device *dev = opaque;

	dev->fs_read_rc = xnvme_cmd_ctx_cpl_status(ctx) ? -EIO : 0;
	xnvme_queue_put_cmd_ctx(ctx->async.queue, ctx);
}

/* Note which file system the namespace holds, for mount_on_device(). Reads
 * the first block on the queue of a worker whose thread has not started. */
static int
device_fs_read(struct driver *d, struct io_worker *w)
{
	enum opends_mem_kind kind = w->hdl->kind;
	struct nvme_device *dev = w->dev;
	struct xnvme_cmd_ctx *ctx;
	uint8_t *block;
	uint8_t *host;
	int err;

	block = buf_alloc_locked(d, kind, dev->lba_size);
	host = malloc(dev->lba_size);
	if (!block || !host) {
		err = -ENOMEM;
		goto out;
	}
	ctx = xnvme_queue_get_cmd_ctx(w->queue);
	if (!ctx) {
		err = -EIO;
		goto out;
	}
	dev->fs_read_rc = 1;
	xnvme_cmd_ctx_set_cb(ctx, fs_read_cb, dev);
	err = xnvme_nvm_read(ctx, dev->nsid, 0, 0, block, NULL);
	if (err < 0) {
		xnvme_queue_put_cmd_ctx(w->queue, ctx);
		goto out;
	}
	while (dev->fs_read_rc > 0) {
		err = xnvme_queue_poke(w->queue, 0);
		if (err < 0) {
			/* the command may still land in the block: leave it */
			block = NULL;
			goto out;
		}
	}
	err = dev->fs_read_rc;
	if (err == 0 && kind == OPENDS_MEM_GPU) {
		/* the block is in device memory */
		err = opends_accel->copy(host, block, dev->lba_size);
	} else if (err == 0) {
		memcpy(host, block, dev->lba_size);
	}
	if (err != 0) {
		err = -EIO;
		goto out;
	}
	err = xal_sb_uuid_from_buf(host, dev->lba_size, dev->fs_uuid);
	dev->fs_found = err == 0;
	err = 0;

out:
	if (err < 0) {
		fprintf(stderr,
		        "aisio: reading the first block of %s failed; "
		        "err(%d)\n",
		        dev->dev_uri, err);
	}
	free(host);
	if (block) {
		buf_free_locked(d, kind, block);
	}
	return err;
}

/* Start nw workers on h. The memory of h decides what they are: a worker
 * gets its functions here. Returns 0, or -1 with what was started left for
 * workers_stop and workers_free. */
static int
handle_start(struct driver *d, struct nvme_device *dev, struct handle *h,
             int nw, int *started)
{
	bool gpu = h->kind == OPENDS_MEM_GPU;
	int mask_cpus = __builtin_popcountll(d->cfg.cpu_mask);
	int err;

	h->workers = calloc((size_t)nw, sizeof(*h->workers));
	if (!h->workers) {
		return -1;
	}
	for (int i = 0; i < nw; i++) {
		struct io_worker *w = &h->workers[i];
		pthread_attr_t attr;
		pthread_attr_t *attrp = NULL;

		w->drv = d;
		w->dev = dev;
		w->hdl = h;
		if (gpu) {
			err = gpu_worker_setup(w, *started);
			if (err < 0) {
				return -1;
			}
		}
		err = xnvme_queue_init(h->xdev, d->cfg.queue_depth, 0,
		                       &w->queue);
		if (err < 0) {
			w->queue = NULL;
			return -1;
		}
		/* once for the device, before any thread of it runs; a device
		 * with no mount has no file to check for */
		if (i == 0 && h->xdev == dev_xdev(dev) && dev->mount[0]) {
			err = device_fs_read(d, w);
			if (err < 0) {
				return -1;
			}
		}
		if (mask_cpus) {
			cpu_set_t set;
			CPU_ZERO(&set);
			CPU_SET(mask_nth_cpu(d->cfg.cpu_mask,
			                     *started % mask_cpus),
			        &set);
			pthread_attr_init(&attr);
			pthread_attr_setaffinity_np(&attr, sizeof(set), &set);
			attrp = &attr;
		}
		err = pthread_create(
		        &w->thread, attrp,
		        gpu ? gpu_thread_main : opends_cpu_thread_main, w);
		if (attrp) {
			pthread_attr_destroy(&attr);
		}
		if (err != 0) {
			return -1;
		}
		(*started)++;
		h->n_workers = i + 1;
	}
	return 0;
}

/* The accelerator's part of the driver: the context its workers run in, its
 * kernels, and the words that streams and workers signal through. Returns
 * 0, or on failure the dev_err to report (vendor code or -1). */
static int
gpu_setup(struct driver *d)
{
	int rc = opends_accel->ctx_get(&d->accel_ctx);
	if (rc != 0)
		return rc;
	rc = opends_accel->ctx_device(d->accel_ctx, &d->gpu_ordinal);
	if (rc != 0)
		return rc;
	if (opends_aisio_config_gpu(&d->cfg, d->gpu_ordinal) < 0)
		return -1;
	rc = opends_accel->load();
	if (rc != 0)
		return rc;
	rc = opends_accel->alloc_granularity(&d->chunk_nbytes);
	if (rc != 0)
		return rc;
	if (!d->chunk_nbytes || (d->chunk_nbytes & (d->chunk_nbytes - 1)))
		return -1;

	/* Mapped so the device-side gate can address the word; the host
	 * callback path uses the host view only. */
	void *host = NULL;
	opends_accel_devptr_t dptr = 0;
	/* one more word for the kernel reads of each worker, then for each
	 * op slot a write's turn and the landed word of every stage block */
	size_t words_bytes = STREAM_WORDS_BYTES +
	                     (size_t)d->cfg.n_workers * sizeof(uint32_t) +
	                     (size_t)d->cfg.n_workers * FILE_OP_QUEUE_SIZE *
	                             (1 + OPENDS_STAGE_BLOCKS) *
	                             sizeof(uint32_t);
	rc = opends_accel->host_alloc_mapped(words_bytes, &host, &dptr);
	if (rc != 0)
		return rc;
	memset(host, 0, words_bytes);
	d->stream_words_host = host;
	d->stream_words_dptr = dptr;
	return 0;
}

static void
gpu_teardown(struct driver *d)
{
	opends_write_buf_teardown(d);
	opends_accel->host_free(d->stream_words_host);
	d->stream_words_host = NULL;
}

/* Returns 0 on success; on failure, the dev_err to report (vendor code or
 * -1). */
static int
workers_setup(struct driver *d)
{
	int started = 0;
	int rc;

	if (mem_dev(d, OPENDS_MEM_GPU)) {
		rc = gpu_setup(d);
		if (rc != 0) {
			return rc;
		}
	}

	d->stop = false;
	for (int di = 0; di < d->n_devices; di++) {
		struct nvme_device *dev = &d->devices[di];

		for (int hi = 0; hi < MAX_HANDLES; hi++) {
			int nw = d->cfg.workers_per_drive[hi];

			if (!nw) {
				continue;
			}
			if (handle_start(d, dev, &dev->handles[hi], nw,
			                 &started) < 0) {
				goto fail;
			}
		}
	}

	d->workers_ready = true;
	return 0;

fail:
	workers_stop(d);
	workers_free(d);
	if (mem_dev(d, OPENDS_MEM_GPU)) {
		gpu_teardown(d);
	}
	return -1;
}

static void
workers_teardown(struct driver *d)
{
	if (!d->workers_ready)
		return;

	workers_stop(d);

	for (int i = 0; i < d->n_streams; i++) {
		stream_bounce_free(&d->streams[i], d);
	}

	workers_free(d);
	if (mem_dev(d, OPENDS_MEM_GPU)) {
		gpu_teardown(d);
	}

	d->workers_ready = false;
}

static struct opends_stream *
opends_stream_get(struct driver *d, opends_accel_stream_t stream)
{
	int idx = opends_stream_map_get(d->stream_map, STREAM_MAP_MASK, stream);
	if (idx < 0)
		return NULL;
	return &d->streams[idx];
}

static struct io_worker *
route_op(struct handle *h)
{
	return &h->workers[h->rr_next++ % (uint32_t)h->n_workers];
}

static struct file_op *
claim_slot_locked(struct driver *d, struct handle *h, struct io_worker **wp,
                  uint32_t *headp)
{
	for (;;) {
		struct io_worker *w = route_op(h);
		uint32_t head = w->queue_head;
		struct file_op *op;
		uint32_t tail;

		tail = __atomic_load_n(&w->queue_tail, __ATOMIC_ACQUIRE);
		if (head - tail < FILE_OP_QUEUE_SIZE) {
			op = &w->file_op_queue[head & FILE_OP_QUEUE_MASK];
			op->ticket = d->next_ticket++;
			op->planned = false;
			op->admitted = false;
			*wp = w;
			*headp = head;
			return op;
		}

		pthread_mutex_unlock(&d->submit_lock);
		sched_yield();
		pthread_mutex_lock(&d->submit_lock);
	}
}

/* ------------------------------------------------------------------ */
/*  Driver lifecycle                                                  */
/* ------------------------------------------------------------------ */

#define ATTACH_RETRIES 1200
#define ATTACH_BACKOFF_US 50000

/* The driver serves every controller of the HOMI server's group, in the
 * runtime's order. -ENOENT, -EAGAIN and a group with no controller yet mean
 * the server is still starting, so retry on them. */
static int
discover_devices(struct driver *d)
{
	struct xnvme_cplane_info info;
	int err = -ENOENT;

	for (int i = 0; i < ATTACH_RETRIES; i++) {
		err = xnvme_cplane_get_info(d->cfg.homi_id, &info);
		if (err == 0 && info.nctrlrs > 0) {
			break;
		}
		if (err < 0 && err != -ENOENT && err != -EAGAIN) {
			break;
		}
		usleep(ATTACH_BACKOFF_US);
	}
	if (err < 0) {
		fprintf(stderr,
		        "aisio: xnvme_cplane_get_info(homi_id=%u) failed; "
		        "err(%d)\n",
		        d->cfg.homi_id, err);
		return err;
	}
	if (info.nctrlrs == 0) {
		fprintf(stderr,
		        "aisio: the homi group (homi_id=%u) serves no device\n",
		        d->cfg.homi_id);
		return -ENODEV;
	}
	if (info.nctrlrs_held > MAX_DEVICES) {
		fprintf(stderr,
		        "aisio: the homi group (homi_id=%u) serves %u devices; "
		        "the driver takes at most %d\n",
		        d->cfg.homi_id, info.nctrlrs_held, MAX_DEVICES);
		return -EINVAL;
	}

	for (uint32_t i = 0; i < info.nctrlrs; i++) {
		snprintf(d->devices[i].dev_uri, sizeof(d->devices[i].dev_uri),
		         "%s", info.ctrlrs[i]);
	}
	d->n_devices = (int)info.nctrlrs;

	return 0;
}

static int
fabrics_devices(struct driver *d)
{
	struct nvme_device *dev = &d->devices[0];
	struct aisio_fabrics_target target;
	int n_targets;
	int err;

	/* One target: rdma registers a buffer for one device, and mem_dev()
	 * allocates through the first alone. */
	err = opends_aisio_config_fabrics(&d->cfg, &target, 1, &n_targets);
	if (err < 0) {
		return err;
	}
	if (n_targets) {
		snprintf(dev->dev_uri, sizeof(dev->dev_uri), "%s",
		         target.traddr);
		snprintf(dev->subnqn, sizeof(dev->subnqn), "%s", target.subnqn);
	}
	d->n_devices = n_targets;
	d->fabrics = n_targets > 0;
	return 0;
}

static void
xal_close_leases(struct driver *d)
{
	for (int i = 0; i < d->n_devices; i++) {
		if (d->devices[i].xal) {
			xal_close(d->devices[i].xal);
			d->devices[i].xal = NULL;
		}
	}
}

static int
mounts_read(struct driver *d)
{
	int err;

	for (int di = 0; di < d->n_devices; di++) {
		struct nvme_device *dev = &d->devices[di];

		err = opends_aisio_config_mount(&d->cfg, di, d->n_devices,
		                                dev->mount, sizeof(dev->mount));
		if (err < 0) {
			return err;
		}
	}

	return 0;
}

/* Open xal on the device's mount in the read-lease mode: the driver maps a
 * registered file itself, under a lease on its descriptor, and reads no
 * index. */
static int
xal_open_lease(struct nvme_device *dev)
{
	struct xal_opts opts = {0};
	struct xal *xal = NULL;
	int err;

	opts.watch_mode = XAL_WATCHMODE_READ_LEASE;
	opts.mountpoint = dev->mount;
	err = xal_open_from_uri(dev->mount, &xal, &opts);
	if (err < 0) {
		fprintf(stderr,
		        "aisio: xal_open_from_uri(%s) failed; err(%d)\n",
		        dev->mount, err);
		return err;
	}
	__atomic_store_n(&dev->xal, xal, __ATOMIC_RELEASE);
	return 0;
}

/* Whether the file system at the device's mount is the one its namespace
 * holds: xal reads the same unique id from both. The driver uses a file's
 * extents as offsets in the namespace, so with a mount on another drive, or
 * on a partition, it would read and write foreign blocks. */
static int
mount_on_device(const struct nvme_device *dev)
{
	const struct xal_sb *sb = xal_get_sb(dev->xal);

	if (!dev->fs_found ||
	    memcmp(sb->uuid, dev->fs_uuid, sizeof(dev->fs_uuid)) != 0) {
		fprintf(stderr,
		        "aisio: the file system at %s is not the one on %s\n",
		        dev->mount, dev->dev_uri);
		return -EXDEV;
	}
	return 0;
}

/* Open xal on every device that has a mount, once, and check the mount. That
 * is when the devices are up: at driver open, or in raw block mode at the
 * first registration of a regular file, since a raw handle needs no extents.
 * Two registrations may get here together, hence the lock. A failure is
 * final until the driver is reopened. */
static int
xal_attach(struct driver *d)
{
	bool mounted = false;
	int err = 0;

	pthread_mutex_lock(&d->attach_lock);
	for (int i = 0; i < d->n_devices && err == 0; i++) {
		struct nvme_device *dev = &d->devices[i];

		/* raw block mode: a device with no file system */
		if (!dev->mount[0]) {
			continue;
		}
		mounted = true;
		if (!dev->xal && !dev->attach_rc) {
			dev->attach_rc = xal_open_lease(dev);
			if (!dev->attach_rc) {
				dev->attach_rc = mount_on_device(dev);
			}
		}
		err = dev->attach_rc;
	}
	pthread_mutex_unlock(&d->attach_lock);
	if (err == 0 && !mounted) {
		fprintf(stderr, "aisio: a file needs OPENDS_HOMI_MNT\n");
		err = -EINVAL;
	}
	return err;
}

static void
driver_free(struct driver *d)
{
	close_devices(d);
	xal_close_leases(d);
	pthread_mutex_destroy(&d->attach_lock);
	pthread_mutex_destroy(&d->write_buf_lock);
	pthread_mutex_destroy(&d->alloc_lock);
	pthread_mutex_destroy(&d->submit_lock);
	pthread_mutex_destroy(&d->reg_lock);
	free(d);
	drv = NULL;
}

opends_error_t
opends_driver_open(void)
{
	int err;

	if (drv)
		return opends_err(OPENDS_DRIVER_ALREADY_OPEN);

	struct driver *d = calloc(1, sizeof(*d));
	if (!d)
		return opends_err(OPENDS_INTERNAL_ERROR);

	if (opends_aisio_config_read(&d->cfg) < 0 || fabrics_devices(d) < 0) {
		free(d);
		return opends_err(OPENDS_FS_SETUP_ERROR);
	}
	if (!d->fabrics && discover_devices(d) < 0) {
		free(d);
		return opends_err(OPENDS_DEVICE_NOT_FOUND);
	}
	opends_aisio_config_devices(&d->cfg, d->n_devices);
	err = mounts_read(d);
	if (err < 0) {
		free(d);
		return opends_err(OPENDS_FS_SETUP_ERROR);
	}
	pthread_mutex_init(&d->submit_lock, NULL);
	pthread_mutex_init(&d->reg_lock, NULL);
	pthread_mutex_init(&d->alloc_lock, NULL);
	pthread_mutex_init(&d->write_buf_lock, NULL);
	pthread_mutex_init(&d->attach_lock, NULL);

	drv = d;

	int orc = open_devices(d);
	if (orc < 0) {
		driver_free(d);
		return opends_err(OPENDS_DEVICE_NOT_FOUND);
	}
	int arc = workers_setup(d);
	if (arc != 0) {
		fprintf(stderr, "aisio: workers_setup failed\n");
		driver_free(d);
		return opends_err_dev(OPENDS_DEVICE_DRIVER_ERROR, arc);
	}
	if (!d->cfg.raw_block_enabled) {
		int rc = xal_attach(d);

		if (rc < 0) {
			opends_driver_close();
			return opends_err(OPENDS_FS_SETUP_ERROR);
		}
	}

	return opends_ok();
}

opends_error_t
opends_driver_close(void)
{
	if (!drv)
		return opends_err(OPENDS_DRIVER_NOT_INITIALIZED);

	workers_teardown(drv);

	for (int i = 0; i < drv->buf_count; i++) {
		struct buf_entry *e = &drv->bufs[i];
		if (e->owned)
			buf_free_locked(drv, e->kind, (void *)e->base);
		else if (e->kind == OPENDS_MEM_CPU)
			devices_buf_unregister(drv, e->kind, (void *)e->base);
	}
	drv->buf_count = 0;
	drv->n_cpu_bufs = 0;
	runs_clear(drv);

	while (drv->handles) {
		opends_handle_deregister(drv->handles);
	}
	driver_free(drv);
	return opends_ok();
}

long
opends_use_count(void)
{
	return __atomic_load_n(&use_count, __ATOMIC_RELAXED);
}

opends_error_t
opends_driver_get_properties(opends_drv_props_t *props)
{
	if (!drv)
		return opends_err(OPENDS_DRIVER_NOT_INITIALIZED);
	if (!props)
		return opends_err(OPENDS_INVALID_VALUE);

	memset(props, 0, sizeof(*props));
	props->major_version = OPENDS_VERSION_MAJOR;
	props->minor_version = OPENDS_VERSION_MINOR;
	props->max_direct_io_size = drv->min_mdts_nbytes;
	return opends_ok();
}

opends_error_t
opends_driver_set_max_direct_io_size(size_t max_direct_io_size)
{
	(void)max_direct_io_size;
	return drv ? opends_ok() : opends_err(OPENDS_DRIVER_NOT_INITIALIZED);
}

opends_error_t
opends_get_version(unsigned *major, unsigned *minor, unsigned *patch)
{
	if (major)
		*major = OPENDS_VERSION_MAJOR;
	if (minor)
		*minor = OPENDS_VERSION_MINOR;
	if (patch)
		*patch = OPENDS_VERSION_PATCH;
	return opends_ok();
}

/* ------------------------------------------------------------------ */
/*  Handle registration                                               */
/* ------------------------------------------------------------------ */

/* The device a character device is for. homi's /dev/xnvme/<bdf> is told by
 * its device number. Another one is told by the serial number its NVMe
 * identify returns, when one device of the group has it: drives of one model
 * can report the same. NULL when it is for none of them. */
static struct nvme_device *
chardev_device(struct driver *d, int fd, dev_t rdev)
{
	const struct xnvme_spec_idfy_ctrlr *ours;
	struct xnvme_spec_idfy_ctrlr theirs;
	struct nvme_admin_cmd cmd = {
	        .opcode = XNVME_SPEC_ADM_OPC_IDFY,
	        .addr = (uintptr_t)&theirs,
	        .data_len = sizeof(theirs),
	        .cdw10 = XNVME_SPEC_IDFY_CTRLR,
	};
	struct nvme_device *dev = NULL;
	char node[sizeof(d->devices[0].dev_uri) + 16];
	struct stat st;
	int err;

	for (int i = 0; i < d->n_devices; i++) {
		snprintf(node, sizeof(node), "/dev/xnvme/%s",
		         d->devices[i].dev_uri);
		err = stat(node, &st);
		if (err == 0 && S_ISCHR(st.st_mode) && st.st_rdev == rdev) {
			return &d->devices[i];
		}
	}

	err = ioctl(fd, NVME_IOCTL_ADMIN_CMD, &cmd);
	if (err != 0) {
		return NULL;
	}
	for (int i = 0; i < d->n_devices; i++) {
		ours = xnvme_dev_get_ctrlr(dev_xdev(&d->devices[i]));
		if (!ours ||
		    memcmp(theirs.sn, ours->sn, sizeof(ours->sn)) != 0) {
			continue;
		}
		if (dev) {
			fprintf(stderr,
			        "aisio: fd %d has a serial number that several "
			        "devices of the homi group report\n",
			        fd);
			return NULL;
		}
		dev = &d->devices[i];
	}
	return dev;
}

opends_error_t
opends_handle_register(opends_handle_t *fh, int fd)
{
	struct nvme_device *dev = NULL;
	int rc;

	if (!drv)
		return opends_err(OPENDS_DRIVER_NOT_INITIALIZED);
	if (!fh)
		return opends_err(OPENDS_INVALID_VALUE);

	int oflags = fcntl(fd, F_GETFL);
	struct stat st;
	if (oflags < 0 || fstat(fd, &st) < 0)
		return opends_err(OPENDS_INVALID_VALUE);

	bool raw = drv->cfg.raw_block_enabled && S_ISCHR(st.st_mode);
	if (raw) {
		dev = chardev_device(drv, fd, st.st_rdev);
		if (!dev) {
			fprintf(stderr,
			        "aisio: fd %d is a character device that "
			        "does not answer for a device of the homi "
			        "group\n",
			        fd);
			return opends_err(OPENDS_INVALID_VALUE);
		}
	} else {
		/* a character device has no page cache to bypass */
		if (!(oflags & O_DIRECT))
			return opends_err(OPENDS_DIO_NOT_SET);
		rc = xal_attach(drv);
		if (rc < 0) {
			return opends_err(OPENDS_FS_SETUP_ERROR);
		}
	}

	struct registered_file *h = calloc(1, sizeof(*h));
	if (!h)
		return opends_err(OPENDS_INTERNAL_ERROR);
	h->fd = fd;
	h->oflags = oflags;
	h->readable = (oflags & O_ACCMODE) != O_WRONLY;
	h->writable = (oflags & O_ACCMODE) != O_RDONLY;
	h->raw = raw;
	h->size = st.st_size;
	h->ctime = st.st_ctim;
	pthread_mutex_init(&h->lock, NULL);

	/* A read lease for a read-only descriptor, a write lease otherwise, on
	 * the device whose mount holds the file: xal says -EXDEV for the
	 * others. -EAGAIN: the file is open elsewhere. -EBUSY: its open file is
	 * registered already. */
	rc = raw ? 0 : -EXDEV;
	for (int i = 0; i < drv->n_devices && rc == -EXDEV; i++) {
		/* raw block mode: a device with no file system has no xal */
		if (!drv->devices[i].xal) {
			continue;
		}
		dev = &drv->devices[i];
		rc = xal_extents_attach_fd(dev->xal, NULL, fd, &h->lease);
	}
	if (rc < 0) {
		fprintf(stderr,
		        "aisio: xal_extents_attach_fd(fd=%d) failed; "
		        "err(%d)%s\n",
		        fd, rc,
		        rc == -EAGAIN ? " (the file is open elsewhere)" : "");
		pthread_mutex_destroy(&h->lock);
		free(h);
		switch (rc) {
		case -EXDEV: return opends_err(OPENDS_DEVICE_NOT_FOUND);
		case -EBUSY:
			return opends_err(OPENDS_HANDLE_ALREADY_REGISTERED);
		case -EACCES: return opends_err(OPENDS_PERMISSION_DENIED);
		default: return opends_err(OPENDS_FS_SETUP_ERROR);
		}
	}
	h->dev = dev;

	pthread_mutex_lock(&drv->reg_lock);
	h->next = drv->handles;
	h->prevp = &drv->handles;
	if (h->next) {
		h->next->prevp = &h->next;
	}
	drv->handles = h;
	pthread_mutex_unlock(&drv->reg_lock);

	*fh = h;
	__atomic_fetch_add(&use_count, 1, __ATOMIC_RELAXED);
	return opends_ok();
}

void
opends_handle_deregister(opends_handle_t fh)
{
	struct registered_file *h = fh;

	if (!h || !drv) {
		return;
	}
	pthread_mutex_lock(&drv->reg_lock);
	*h->prevp = h->next;
	if (h->next) {
		h->next->prevp = h->prevp;
	}
	pthread_mutex_unlock(&drv->reg_lock);
	if (h->lease) {
		xal_extents_detach_fd(h->dev->xal, h->lease);
	}
	pthread_mutex_destroy(&h->lock);
	free(h);
	__atomic_fetch_sub(&use_count, 1, __ATOMIC_RELAXED);
}

/* ------------------------------------------------------------------ */
/*  Buffer allocation                                                 */
/* ------------------------------------------------------------------ */

static void *
mem_alloc(struct driver *d, enum opends_mem_kind kind, size_t size)
{
	if (!mem_dev(d, kind)) {
		return NULL;
	}

	pthread_mutex_lock(&d->reg_lock);
	if (d->buf_count >= MAX_BUF_ENTRIES) {
		pthread_mutex_unlock(&d->reg_lock);
		return NULL;
	}

	void *buf = buf_alloc_locked(d, kind, size);
	if (!buf) {
		pthread_mutex_unlock(&d->reg_lock);
		return NULL;
	}
	buf_insert(d, buf, size, true, kind);
	pthread_mutex_unlock(&d->reg_lock);
	return buf;
}

opends_error_t
opends_mem_alloc(size_t size, enum opends_mem_kind mem_kind, int ordinal,
                 void **out)
{
	void *buf;

	if (!drv) {
		return opends_err(OPENDS_DRIVER_NOT_INITIALIZED);
	}
	if (!out || !size || !opends_mem_valid(mem_kind, ordinal)) {
		return opends_err(OPENDS_INVALID_VALUE);
	}
	if (!mem_dev(drv, mem_kind)) {
		return opends_err(OPENDS_MEMORY_TYPE_INVALID);
	}
	if (ordinal != (mem_kind == OPENDS_MEM_GPU ? drv->gpu_ordinal : 0)) {
		return opends_err(OPENDS_DEVICE_NOT_FOUND);
	}

	buf = mem_alloc(drv, mem_kind, size);
	if (!buf) {
		return opends_err(OPENDS_INTERNAL_ERROR);
	}
	*out = buf;
	return opends_ok();
}

void
opends_free(void *buf)
{
	if (!drv || !buf)
		return;

	pthread_mutex_lock(&drv->reg_lock);
	struct buf_entry *e = buf_find(drv, buf);
	if (e && e->owned) {
		buf_free_locked(drv, e->kind, buf);
		buf_remove(drv, e);
	}
	pthread_mutex_unlock(&drv->reg_lock);
}

opends_error_t
opends_buf_register(const void *buf_base, size_t size, int flags)
{
	enum opends_mem_kind kind = OPENDS_MEM_GPU;

	(void)flags;

	if (!drv)
		return opends_err(OPENDS_DRIVER_NOT_INITIALIZED);
	if (!dev_xdev(&drv->devices[0])) {
		return opends_err(OPENDS_DEVICE_NOT_FOUND);
	}
	if (!buf_base || !size)
		return opends_err(OPENDS_INVALID_VALUE);
	/* The accelerator is asked only when both memories are served: with
	 * one, every buffer is that memory. */
	if (!mem_dev(drv, OPENDS_MEM_GPU)) {
		kind = OPENDS_MEM_CPU;
	} else if (mem_dev(drv, OPENDS_MEM_CPU) &&
	           !opends_accel->ptr_is_dev(buf_base)) {
		kind = OPENDS_MEM_CPU;
	}
	if (size > UINTPTR_MAX - (uintptr_t)buf_base - drv->chunk_nbytes)
		return opends_err(OPENDS_INVALID_VALUE);

	int err;
	uintptr_t lo, hi;

	pthread_mutex_lock(&drv->reg_lock);
	if (buf_find(drv, buf_base)) {
		pthread_mutex_unlock(&drv->reg_lock);
		return opends_err(OPENDS_MEMORY_ALREADY_REGISTERED);
	}
	if (drv->buf_count >= MAX_BUF_ENTRIES) {
		pthread_mutex_unlock(&drv->reg_lock);
		return opends_err(OPENDS_INTERNAL_ERROR);
	}

	/* CPU memory is registered as it is: no chunk holds its neighbours */
	if (kind == OPENDS_MEM_CPU) {
		err = devices_buf_register(drv, kind, (void *)buf_base, size);
	} else {
		buf_chunks(drv, buf_base, size, &lo, &hi);
		err = runs_acquire(drv, lo, hi);
	}
	if (err < 0) {
		pthread_mutex_unlock(&drv->reg_lock);
		return opends_err(OPENDS_DEVICE_DRIVER_ERROR);
	}
	buf_insert(drv, buf_base, size, false, kind);
	pthread_mutex_unlock(&drv->reg_lock);
	return opends_ok();
}

opends_error_t
opends_buf_deregister(const void *buf_base)
{
	if (!drv)
		return opends_err(OPENDS_DRIVER_NOT_INITIALIZED);
	if (!dev_xdev(&drv->devices[0])) {
		return opends_err(OPENDS_DEVICE_NOT_FOUND);
	}
	if (!buf_base)
		return opends_err(OPENDS_INVALID_VALUE);

	uintptr_t lo, hi;

	pthread_mutex_lock(&drv->reg_lock);
	struct buf_entry *e = buf_find(drv, buf_base);
	if (!e) {
		pthread_mutex_unlock(&drv->reg_lock);
		return opends_err(OPENDS_MEMORY_NOT_REGISTERED);
	}
	if (e->owned) {
		pthread_mutex_unlock(&drv->reg_lock);
		return opends_err(OPENDS_INVALID_VALUE);
	}
	if (e->kind == OPENDS_MEM_CPU) {
		devices_buf_unregister(drv, e->kind, (void *)e->base);
		buf_remove(drv, e);
	} else {
		buf_chunks(drv, e->base, e->length, &lo, &hi);
		buf_remove(drv, e);
		runs_release(drv, lo, hi);
	}
	pthread_mutex_unlock(&drv->reg_lock);
	return opends_ok();
}

/* ------------------------------------------------------------------ */
/*  Async I/O                                                         */
/* ------------------------------------------------------------------ */

static opends_error_t
submit_async_op(struct driver *d, bool is_write, opends_handle_t fh,
                void *buf_base, size_t size, off_t file_offset,
                off_t buf_offset, opends_async_future_t *future)
{
	if (!d)
		return opends_err(OPENDS_DRIVER_NOT_INITIALIZED);
	if (!fh || !buf_base || !future)
		return opends_err(OPENDS_INVALID_VALUE);
	if (!d->workers_ready)
		return opends_err(OPENDS_DEVICE_DRIVER_ERROR);

	future->done = 0;
	future->result = 0;

	/* A write inside the file's extents goes by DMA from its source and
	 * takes no buffer. The others take one while the pool can give one;
	 * the I/O thread takes one later otherwise. Pinning is an accelerator
	 * call, so it is this thread's. A source in CPU memory is not staged,
	 * and its write to a file goes through the file system. */
	enum opends_mem_kind kind = buf_kind(d, buf_base);
	bool to_file = kind == OPENDS_MEM_GPU && write_to_file(is_write, fh);
	struct write_buf *buf = NULL;
	bool dma = false;
	if (to_file && size) {
		dma = write_by_dma(d, fh,
		                   (const uint8_t *)buf_base + buf_offset, size,
		                   file_offset);
		if (!dma) {
			int buf_rc = opends_write_buf_take_or_grow(d, &buf);

			if (buf_rc != 0) {
				return opends_err_dev(OPENDS_INTERNAL_ERROR,
				                      buf_rc);
			}
		}
	}

	struct registered_file *h = fh;
	struct io_worker *w;
	uint32_t head;

	pthread_mutex_lock(&d->submit_lock);
	struct file_op *op =
	        claim_slot_locked(d, &h->dev->handles[kind], &w, &head);
	op->mode = FILE_OP_ASYNC;
	op->is_write = is_write;
	op->h = h;
	op->buf_base = buf_base;
	op->err = 0;
	if (to_file) {
		opends_write_init(&op->wr,
		                  (const uint8_t *)buf_base + buf_offset, size,
		                  file_offset, buf_offset);
		op->wr.buf = buf;
		op->wr.dma = dma;
	}
	op->u.async = (struct file_op_async){
	        .size = size,
	        .file_offset = file_offset,
	        .buf_offset = buf_offset,
	        .future = future,
	};
	__atomic_store_n(&op->state, FILE_OP_PENDING, __ATOMIC_RELEASE);
	__atomic_store_n(&w->queue_head, head + 1, __ATOMIC_RELEASE);
	pthread_mutex_unlock(&d->submit_lock);

	return opends_ok();
}

opends_error_t
opends_async_read(opends_handle_t fh, void *buf_base, size_t size,
                  off_t file_offset, off_t buf_offset,
                  opends_async_future_t *future)
{
	return submit_async_op(drv, false, fh, buf_base, size, file_offset,
	                       buf_offset, future);
}

opends_error_t
opends_async_write(opends_handle_t fh, const void *buf_base, size_t size,
                   off_t file_offset, off_t buf_offset,
                   opends_async_future_t *future)
{
	return submit_async_op(drv, true, fh, (void *)buf_base, size,
	                       file_offset, buf_offset, future);
}

ssize_t
opends_async_await(opends_async_future_t *future)
{
	if (!future)
		return -(ssize_t)OPENDS_INVALID_VALUE;

	while (!__atomic_load_n(&future->done, __ATOMIC_ACQUIRE))
		sched_yield();

	return future->result;
}

/* ------------------------------------------------------------------ */
/*  Stream-ordered I/O                                                */
/* ------------------------------------------------------------------ */

static opends_error_t
classify_accel_failure(struct driver *d, int accel_rc)
{
	opends_accel_ctx_t cur;

	if (opends_accel->ctx_get(&cur) != 0 || cur != d->accel_ctx)
		return opends_err_dev(OPENDS_CONTEXT_MISMATCH, accel_rc);
	return opends_err_dev(OPENDS_INTERNAL_ERROR, accel_rc);
}

/* The gate of a read, and of a write that stages nothing: the submitter
 * publishes 2*seq on arrival and parks the stream until the I/O thread's
 * release. */
static int
gate_enqueue(struct driver *d, struct file_op *op, opends_accel_stream_t cus)
{
	struct opends_stream *s = op->u.stream.opends_stream;
	uint32_t seq = op->u.stream.seq;
	int rc;

	if (d->cfg.assume_aligned_only) {
		return opends_accel->launch_host_func(cus, park_gate_cb, op);
	}
	rc = opends_accel->stream_write_value32(cus, s->gate_dptr, 2 * seq);
	if (rc != 0) {
		return rc;
	}
	return opends_accel->stream_wait_value32_geq(cus, s->gate_dptr,
	                                             2 * seq + 1);
}

static opends_error_t
submit_stream_op(struct driver *d, bool is_write, opends_handle_t fh,
                 void *buf_base, size_t *size_p, off_t *file_offset_p,
                 off_t *buf_offset_p, ssize_t *bytes_p, opends_stream_t stream)
{
	if (!d)
		return opends_err(OPENDS_DRIVER_NOT_INITIALIZED);
	if (!fh || !buf_base || !size_p || !file_offset_p || !buf_offset_p ||
	    !bytes_p)
		return opends_err(OPENDS_INVALID_VALUE);
	if (!d->workers_ready)
		return opends_err(OPENDS_DEVICE_DRIVER_ERROR);
	/* a stream orders I/O with the accelerator's work on a GPU buffer */
	if (buf_kind(d, buf_base) == OPENDS_MEM_CPU) {
		return opends_err(OPENDS_MEMORY_TYPE_INVALID);
	}

	opends_accel_stream_t cus = (opends_accel_stream_t)stream;
	struct opends_stream *opends_stream = opends_stream_get(d, cus);
	if (!opends_stream)
		return opends_err(OPENDS_INTERNAL_ERROR);

	/* A write is staged by copies queued below, ahead of the gate, so it
	 * takes the parameters of the call and its buffer now; a full pool
	 * waits for the I/O threads. On those values a write inside the
	 * file's extents goes by DMA from its source instead, with no buffer
	 * and a gate like a read's. A source the thread would refuse stages
	 * nothing and fails at the gate. */
	size_t wsize = 0;
	off_t wfoff = 0;
	off_t wboff = 0;
	struct write_buf *buf = NULL;
	bool dma = false;
	opends_op_error_t werr = OPENDS_SUCCESS;
	bool to_file = write_to_file(is_write, fh);
	bool deferred = to_file && !opends_stream->fixed;
	struct opends_direct_geom geom;
	int buf_rc = 0;
	if (to_file && !deferred) {
		wsize = *size_p;
		wfoff = *file_offset_p;
		wboff = *buf_offset_p;
		if (wsize && !opends_aisio_range_registered(
		                     d, (uint8_t *)buf_base + wboff, wsize,
		                     OPENDS_MEM_GPU)) {
			werr = OPENDS_MEMORY_NOT_REGISTERED;
		} else if (wsize) {
			dma = write_by_dma(d, fh,
			                   (const uint8_t *)buf_base + wboff,
			                   wsize, wfoff);
		}
		if (wsize && !werr && !dma) {
			/* a write of more rounds than a call can queue goes
			 * through the resident kernel, which reads the same
			 * values later */
			opends_direct_span(wfoff, wsize, &geom);
			deferred = geom.span > OPENDS_FIXED_ROUNDS_MAX *
			                               d->cfg.write_buf_nbytes;
			if (deferred) {
				wsize = 0;
				wfoff = 0;
				wboff = 0;
			}
		}
	}
	if (deferred || (to_file && wsize && !werr && !dma)) {
		buf_rc = opends_write_buf_take_or_grow(d, &buf);
		while (buf_rc == 0 && !buf) {
			sched_yield();
			buf = opends_write_buf_take(d);
		}
	}
	if (buf_rc != 0)
		return opends_err_dev(OPENDS_INTERNAL_ERROR, buf_rc);

	struct registered_file *h = fh;
	struct io_worker *w;
	uint32_t head;

	pthread_mutex_lock(&d->submit_lock);
	struct file_op *op = claim_slot_locked(
	        d, &h->dev->handles[OPENDS_MEM_GPU], &w, &head);
	op->mode = FILE_OP_STREAM;
	op->is_write = is_write;
	op->h = h;
	op->buf_base = buf_base;
	op->err = werr;
	op->u.stream = (struct file_op_stream){
	        .size_p = size_p,
	        .file_offset_p = file_offset_p,
	        .buf_offset_p = buf_offset_p,
	        .bytes_read_p = bytes_p,
	        .opends_stream = opends_stream,
	        .seq = ++opends_stream->next_seq,
	};
	if (to_file) {
		opends_write_init(&op->wr, (const uint8_t *)buf_base + wboff,
		                  wsize, wfoff, wboff);
		op->wr.deferred = deferred;
		op->wr.buf = buf;
		op->wr.dma = dma;
		if (buf && !deferred) {
			opends_write_geometry(d, &op->wr);
		}
	}

	/* Order the I/O thread against the user's stream through a per-stream
	 * gate word (strictly monotonic, two phases per op): the submitter
	 * publishes 2*seq on arrival and parks, and the I/O thread's store of
	 * 2*seq+1 releases it once the I/O is done (a read's DMA landed, or a
	 * write's source was staged or, on a raw handle or by DMA, written). A
	 * staged write publishes nothing: its first landed round says the
	 * stream has arrived, and it parks at the release. Do not roll back
	 * seq on failure: a reused seq would let the I/O thread's gate check
	 * pass before the stream is ready.
	 *
	 * launch_host_func is faster when no copy kernel is enqueued per op.
	 * Otherwise stream_write/stream_wait is. The gate ops are commands the
	 * GPU runs, so they wait for this context to be scheduled, and another
	 * process using the GPU delays them by orders of magnitude. The
	 * callback runs on the CPU and never waits. A copy kernel waits for
	 * the GPU regardless, so once one is enqueued the callback wins
	 * nothing. Hence the coupling to assume_aligned_only.
	 *
	 * The gate enqueues run under submit_lock so gate values reach the
	 * stream in seq order; an enqueue that blocks (a full stream queue)
	 * stalls all submission. */
	int accel_rc;
	if (deferred) {
		accel_rc = opends_stream_write_enqueue_deferred(d, op, cus);
		if (accel_rc != 0 && !op->wr.copies) {
			/* no kernel runs: nothing to drain */
			opends_write_buf_put(d, buf);
			pthread_mutex_unlock(&d->submit_lock);
			return classify_accel_failure(d, accel_rc);
		}
		if (accel_rc != 0) {
			op->err = OPENDS_INTERNAL_ERROR;
		}
	} else if (to_file && !dma && op->wr.rounds) {
		accel_rc = opends_stream_write_enqueue(d, op, cus);
		if (accel_rc != 0) {
			/* the rounds already queued run: the I/O thread drains
			 * them and returns the buffer */
			op->err = OPENDS_INTERNAL_ERROR;
		}
	} else {
		accel_rc = gate_enqueue(d, op, cus);
		if (accel_rc != 0) {
			pthread_mutex_unlock(&d->submit_lock);
			return classify_accel_failure(d, accel_rc);
		}
	}

	__atomic_store_n(&op->state, FILE_OP_PENDING, __ATOMIC_RELEASE);
	__atomic_store_n(&w->queue_head, head + 1, __ATOMIC_RELEASE);
	pthread_mutex_unlock(&d->submit_lock);
	if (accel_rc != 0)
		return classify_accel_failure(d, accel_rc);

	/* Reads enqueue the deferred tail copy (writes run none): offsets
	 * resolve behind the gate, so the copy size is unknown here, and
	 * copy_stream no-ops when it is zero. Enqueue after publishing so a
	 * failed enqueue is still drained by the I/O thread (which releases the
	 * gate); only this read is lost. */
	if (!d->cfg.assume_aligned_only && !is_write) {
		accel_rc = opends_accel->copy_stream(
		        opends_stream->bounce_desc_dev, cus);
		if (accel_rc != 0)
			return classify_accel_failure(d, accel_rc);
	}

	return opends_ok();
}

opends_error_t
opends_stream_read(opends_handle_t fh, void *buf_base, size_t *size_p,
                   off_t *file_offset_p, off_t *buf_offset_p,
                   ssize_t *bytes_read_p, opends_stream_t stream)
{
	return submit_stream_op(drv, false, fh, buf_base, size_p, file_offset_p,
	                        buf_offset_p, bytes_read_p, stream);
}

opends_error_t
opends_stream_write(opends_handle_t fh, void *buf_base, size_t *size_p,
                    off_t *file_offset_p, off_t *buf_offset_p,
                    ssize_t *bytes_written_p, opends_stream_t stream)
{
	return submit_stream_op(drv, true, fh, buf_base, size_p, file_offset_p,
	                        buf_offset_p, bytes_written_p, stream);
}

opends_error_t
opends_stream_register(opends_stream_t stream, unsigned flags)
{
	const unsigned fixed = OPENDS_STREAM_FIXED_BUF_OFFSET |
	                       OPENDS_STREAM_FIXED_FILE_OFFSET |
	                       OPENDS_STREAM_FIXED_FILE_SIZE;

	if (!drv)
		return opends_err(OPENDS_DRIVER_NOT_INITIALIZED);

	if (!drv->workers_ready)
		return opends_err(OPENDS_DEVICE_DRIVER_ERROR);
	if (!mem_dev(drv, OPENDS_MEM_GPU)) {
		return opends_err(OPENDS_IO_NOT_SUPPORTED);
	}

	opends_accel_stream_t cus = (opends_accel_stream_t)stream;

	pthread_mutex_lock(&drv->reg_lock);
	int idx = opends_stream_map_get(drv->stream_map, STREAM_MAP_MASK, cus);
	if (idx >= 0) {
		/* The entry outlives a deregistration, and the runtime hands
		 * out a destroyed stream's handle again, so the flags of the
		 * new registration apply. */
		drv->streams[idx].fixed = (flags & fixed) == fixed;
		pthread_mutex_unlock(&drv->reg_lock);
		return opends_ok();
	}
	if (drv->n_streams >= MAX_STREAMS) {
		pthread_mutex_unlock(&drv->reg_lock);
		return opends_err(OPENDS_INTERNAL_ERROR);
	}

	int n = drv->n_streams;
	struct opends_stream *opends_stream = &drv->streams[n];
	uint32_t *words = (uint32_t *)drv->stream_words_host;
	opends_stream->gate = &words[n];
	opends_stream->gate_dptr =
	        drv->stream_words_dptr + (size_t)n * sizeof(uint32_t);
	*opends_stream->gate = 0;
	opends_stream->next_seq = 0;
	opends_stream->fixed = (flags & fixed) == fixed;

	int rc = stream_bounce_alloc(opends_stream, drv);
	if (rc != 0) {
		pthread_mutex_unlock(&drv->reg_lock);
		return opends_err_dev(OPENDS_INTERNAL_ERROR, rc);
	}

	if (opends_stream_map_put(drv->stream_map, STREAM_MAP_MASK, cus, n) <
	    0) {
		stream_bounce_free(opends_stream, drv);
		pthread_mutex_unlock(&drv->reg_lock);
		return opends_err(OPENDS_INTERNAL_ERROR);
	}

	drv->n_streams = n + 1;
	pthread_mutex_unlock(&drv->reg_lock);
	return opends_ok();
}

opends_error_t
opends_stream_deregister(opends_stream_t stream)
{
	(void)stream;
	return opends_ok();
}
