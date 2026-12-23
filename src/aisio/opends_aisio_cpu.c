/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * opends_aisio_cpu.c - what an aisio worker does for CPU memory. The plan,
 * the admission, the extent walk and the thread loop are the driver's
 * (opends_aisio.c). What the accelerator does for a GPU buffer is done here
 * on the host. An edge is copied with memcpy, a hole is filled with memset,
 * and a read or a write that cannot go by DMA goes through the file
 * descriptor on the worker's thread. A worker for CPU memory gets no stream
 * op.
 */

#define _GNU_SOURCE

#include "opends_aisio.h"

static int
host_copy(void *dst, const void *src, size_t bytes)
{
	memcpy(dst, src, bytes);
	return 0;
}

static int
cpu_zero_fill(struct io_worker *w, struct file_op *op, uint8_t *dst,
              size_t nbytes)
{
	(void)w;
	memset(dst, 0, nbytes);
	op->bytes_acc += nbytes;
	return 0;
}

/* A read whose whole LBAs cannot go by DMA goes through the fd, in chunks of
 * the size a command moves, so the bounce of a large read stays small. */
static void
cpu_kernel_read(struct io_worker *w, struct file_op *op)
{
	const struct io_plan *p = &op->plan;
	size_t remaining = p->req_end - p->req_start;
	uint8_t *dst = p->dst_base;
	off_t off = (off_t)p->req_start;
	ssize_t got;
	size_t n;

	while (remaining) {
		n = remaining < w->dev->mdts_nbytes ? remaining
		                                    : w->dev->mdts_nbytes;
		got = opends_direct_pread(op->h->fd, dst, n, off, host_copy);
		if (got < 0) {
			op->err = got == -(ssize_t)EINVAL
			                  ? OPENDS_INVALID_VALUE
			                  : OPENDS_DEVICE_DRIVER_ERROR;
			return;
		}
		op->bytes_acc += (size_t)got;
		if ((size_t)got < n) {
			return;
		}
		dst += n;
		off += (off_t)n;
		remaining -= n;
	}
}

/* A write to a file. Nothing is staged. The write goes through the fd on
 * this thread and completes here, in place when the source, the size and the
 * offset are aligned for O_DIRECT, and through a copy otherwise. */
static void
cpu_write(struct io_worker *w, struct file_op *op)
{
	const uint8_t *src =
	        (const uint8_t *)op->buf_base + op->u.async.buf_offset;
	size_t size = op->u.async.size;
	off_t off = op->u.async.file_offset;
	ssize_t n;

	if (size &&
	    !opends_aisio_range_registered(w->drv, src, size, w->hdl->kind)) {
		n = -(ssize_t)OPENDS_MEMORY_NOT_REGISTERED;
	} else {
		/* a read in flight tells by these that the file changed
		 * through OpenDS */
		__atomic_fetch_add(&op->h->wr_started, 1, __ATOMIC_ACQ_REL);
		if (opends_direct_aligned(src, size, off)) {
			n = opends_direct_pwrite_span(op->h->fd, src, size,
			                              off);
			if (n == 0) {
				n = (ssize_t)size;
			}
		} else {
			n = opends_direct_pwrite(op->h->fd, op->h->oflags, src,
			                         size, off, host_copy);
		}
		__atomic_fetch_add(&op->h->wr_done, 1, __ATOMIC_ACQ_REL);
		if (n < 0) {
			n = -(ssize_t)(n == -EINVAL
			                       ? OPENDS_INVALID_VALUE
			                       : OPENDS_DEVICE_DRIVER_ERROR);
		}
	}
	opends_aisio_future_complete(op->u.async.future, n);
	__atomic_store_n(&op->state, FILE_OP_FREE, __ATOMIC_RELEASE);
}

/* Start a PENDING op. Returns true when the op has to stay pending, which
 * is a read that waits for its map or to be admitted. A write to a raw
 * handle goes to the device as a read does. */
static bool
cpu_dispatch(struct io_worker *w, struct file_op *op)
{
	if (op->is_write && !op->h->raw) {
		cpu_write(w, op);
		return false;
	}
	if (opends_aisio_plan_op(w, op)) {
		return true;
	}
	__atomic_store_n(&op->state, FILE_OP_IN_FLIGHT, __ATOMIC_RELEASE);
	if (op->err) {
		return false;
	}
	if (op->plan.kernel) {
		cpu_kernel_read(w, op);
	} else {
		opends_aisio_submit_op(w, op, cpu_zero_fill);
	}
	return false;
}

static void
cpu_complete_read(struct file_op *op)
{
	ssize_t n = opends_aisio_retire_op(op);

	if (!op->err) {
		for (int i = 0; i < op->n_bounces; i++) {
			memcpy(op->bounces[i].dst, op->bounces[i].src,
			       op->bounces[i].nbytes);
		}
	}
	opends_aisio_future_complete(op->u.async.future, n);
	__atomic_store_n(&op->state, FILE_OP_FREE, __ATOMIC_RELEASE);
}

static void
cpu_reap(struct io_worker *w, struct file_op *op)
{
	(void)w;
	if (op->chunks_remaining == 0 && op->bounces_outstanding == 0) {
		cpu_complete_read(op);
	}
}

void *
opends_cpu_thread_main(void *arg)
{
	opends_aisio_worker_loop(arg, cpu_dispatch, cpu_reap);
	return NULL;
}
