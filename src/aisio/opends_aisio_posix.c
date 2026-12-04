/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * opends_aisio_posix.c - the aisio backend's path through the mounted file
 * system: writes, staged out of GPU memory into pinned host buffers and
 * pwritten through the fd, and the reads that cannot go by DMA, pread into
 * a pinned buffer and copied to the device. The copies are queued, on the
 * user's stream ahead of its gate for a stream write and on the default
 * stream for the rest, and an I/O thread only polls for them. An I/O thread
 * never makes an accelerator call that waits: a stream can be waiting for
 * it.
 */

#define _GNU_SOURCE

#include "opends_aisio.h"

struct write_buf *
opends_write_buf_take(struct driver *d)
{
	struct write_buf *s;

	pthread_mutex_lock(&d->write_buf_lock);
	s = d->write_bufs_free;
	if (s) {
		d->write_bufs_free = s->next;
	}
	pthread_mutex_unlock(&d->write_buf_lock);
	return s;
}

void
opends_write_buf_put(struct driver *d, struct write_buf *s)
{
	pthread_mutex_lock(&d->write_buf_lock);
	s->next = d->write_bufs_free;
	d->write_bufs_free = s;
	pthread_mutex_unlock(&d->write_buf_lock);
}

/* A free buffer in *out, or a new one while the pool is under its cap.
 * *out is NULL when the caller has to wait for a buffer to come back. Fails
 * when no buffer can be made and none will come back, since the wait would
 * not end. Pinning is an accelerator call, so only a submitting thread comes
 * here; it pins in the driver's context, whatever context the caller has. */
int
opends_write_buf_take_or_grow(struct driver *d, struct write_buf **out)
{
	size_t nbytes = d->cfg.write_buf_nbytes;
	struct write_buf *s = opends_write_buf_take(d);
	opends_accel_ctx_t cur = NULL;
	bool bound;
	int err;

	*out = s;
	if (s) {
		return 0;
	}
	pthread_mutex_lock(&d->write_buf_lock);
	if (d->write_buf_count >= d->cfg.write_bufs) {
		err = d->write_buf_live > 0 ? 0 : -ENOMEM;
		pthread_mutex_unlock(&d->write_buf_lock);
		return err;
	}
	d->write_buf_count++;
	d->write_buf_live++;
	pthread_mutex_unlock(&d->write_buf_lock);

	s = calloc(1, sizeof(*s));
	err = s ? 0 : -ENOMEM;
	if (err == 0) {
		err = posix_memalign(&s->host, OPENDS_DIRECT_ALIGN, nbytes);
		if (err != 0) {
			err = -err;
		}
	}
	if (err == 0) {
		err = opends_accel->ctx_get(&cur);
		bound = err == 0 && cur == d->accel_ctx;
		if (!bound) {
			opends_accel->ctx_set(d->accel_ctx);
		}
		err = opends_accel->host_pin(s->host, nbytes, &s->dptr);
		if (!bound) {
			opends_accel->ctx_set(cur);
		}
		if (err != 0) {
			free(s->host);
		}
	}
	pthread_mutex_lock(&d->write_buf_lock);
	if (err == 0) {
		s->all_next = d->write_bufs_all;
		d->write_bufs_all = s;
		*out = s;
	} else {
		free(s);
		d->write_buf_count--;
		d->write_buf_live--;
		if (d->write_buf_live > 0) {
			/* a buffer of the pool comes back: wait for it */
			err = 0;
		}
	}
	pthread_mutex_unlock(&d->write_buf_lock);
	return err;
}

void
opends_write_buf_teardown(struct driver *d)
{
	struct write_buf *s = d->write_bufs_all;
	struct write_buf *next;

	while (s) {
		next = s->all_next;
		opends_accel->host_unpin(s->host);
		free(s->host);
		free(s);
		s = next;
	}
	d->write_bufs_all = NULL;
	d->write_bufs_free = NULL;
	d->write_buf_count = 0;
	d->write_buf_live = 0;
}

void
opends_write_init(struct file_op_write *wr, const uint8_t *src, size_t size,
                  off_t file_offset, off_t buf_offset)
{
	wr->buf = NULL;
	wr->deferred = false;
	wr->src = src;
	wr->size = size;
	wr->file_offset = file_offset;
	wr->buf_offset = buf_offset;
	wr->start = 0;
	wr->span = 0;
	wr->head = 0;
	wr->tail = 0;
	wr->rounds = 0;
	wr->round = 0;
	wr->granted = 0;
	wr->copies = 0;
	wr->enqueued = 0;
}

/* Rounds that have landed: for the resident kernel, the least of its
 * blocks. */
static uint32_t
write_landed(const struct file_op_write *wr)
{
	uint32_t n = __atomic_load_n(&wr->landed[0], __ATOMIC_ACQUIRE);

	if (wr->deferred) {
		for (int b = 1; b < OPENDS_STAGE_BLOCKS; b++) {
			uint32_t v = __atomic_load_n(&wr->landed[b],
			                             __ATOMIC_ACQUIRE);

			if ((int32_t)(v - n) < 0) {
				n = v;
			}
		}
	}
	return n;
}

void
opends_write_geometry(struct driver *d, struct file_op_write *wr)
{
	size_t nbytes = d->cfg.write_buf_nbytes;
	struct opends_direct_geom g;

	opends_direct_span(wr->file_offset, wr->size, &g);
	wr->start = g.start;
	wr->span = g.span;
	wr->head = g.head;
	wr->tail = g.tail;
	wr->rounds = (uint32_t)((g.span + nbytes - 1) / nbytes);
}

/* Round k of a write: [rs, rs + rl) of the span goes through the buffer, and
 * its data is the n bytes of the span from ds. */
static void
write_round(const struct file_op_write *wr, size_t nbytes, uint32_t k,
            size_t *rs, size_t *rl, size_t *ds, size_t *n)
{
	size_t re = (size_t)k * nbytes + nbytes;
	size_t de = wr->head + wr->size;

	*rs = (size_t)k * nbytes;
	if (re > wr->span) {
		re = wr->span;
	}
	*rl = re - *rs;
	*ds = *rs > wr->head ? *rs : wr->head;
	*n = (re < de ? re : de) - *ds;
}

/* Aligned-only mode: a round of a stream write has landed. Hold the stream
 * for the thread's turn before the next round, or at the gate after the
 * last one. */
static void
stage_round_cb(void *arg)
{
	struct file_op *op = arg;
	struct file_op_write *wr = &op->wr;
	struct opends_stream *s = op->u.stream.opends_stream;
	uint32_t seq = op->u.stream.seq;
	uint32_t k = __atomic_add_fetch(wr->landed, 1, __ATOMIC_ACQ_REL);

	if (k < wr->rounds) {
		while ((int32_t)(__atomic_load_n(wr->turn, __ATOMIC_ACQUIRE) -
		                 k) < 0)
			;
		return;
	}
	while ((int32_t)(__atomic_load_n(s->gate, __ATOMIC_ACQUIRE) -
	                 (2 * seq + 1)) < 0)
		;
}

/* Aligned-only mode: a round of an async write has landed. */
static void
stage_mark_cb(void *arg)
{
	struct file_op *op = arg;

	__atomic_add_fetch(op->wr.landed, 1, __ATOMIC_ACQ_REL);
}

/* Aligned-only mode, deferred stream write: publish the arrival and hold
 * the stream until the thread has filled the first round. */
static void
claim_turn_cb(void *arg)
{
	struct file_op *op = arg;
	struct opends_stream *s = op->u.stream.opends_stream;

	__atomic_store_n(s->gate, 2 * op->u.stream.seq, __ATOMIC_RELEASE);
	while ((int32_t)(__atomic_load_n(op->wr.turn, __ATOMIC_ACQUIRE) - 1) <
	       0)
		;
}

/* Aligned-only mode, deferred stream write: hold the stream at the gate
 * after the kernel. */
static void
park_release_cb(void *arg)
{
	struct file_op *op = arg;
	struct opends_stream *s = op->u.stream.opends_stream;
	uint32_t seq = op->u.stream.seq;

	while ((int32_t)(__atomic_load_n(s->gate, __ATOMIC_ACQUIRE) -
	                 (2 * seq + 1)) < 0)
		;
}

/* Let a stream op copy round k. The resident kernel reads the round from
 * the descriptor once turn reaches k + 1; the copies of a fixed stream
 * wait for turn to reach k, the first one for nothing. */
static void
write_grant(struct driver *d, struct file_op *op, uint32_t k)
{
	struct file_op_write *wr = &op->wr;
	struct opends_stage_copy *desc = wr->desc;
	size_t rs, rl, ds, n;

	if (!wr->deferred) {
		__atomic_store_n(wr->turn, k, __ATOMIC_RELEASE);
		return;
	}
	write_round(wr, d->cfg.write_buf_nbytes, k, &rs, &rl, &ds, &n);
	desc->src = (uint64_t)(uintptr_t)(wr->src + (ds - wr->head));
	desc->dst = wr->buf->dptr + (ds - rs);
	desc->n_bytes = n;
	desc->round = k + 1;
	desc->last = k + 1 == wr->rounds;
	wr->granted = k + 1;
	__atomic_store_n(wr->turn, k + 1, __ATOMIC_RELEASE);
}

/* The commands of a deferred stream write: the arrival on the gate, a hold
 * until the thread has read the parameters and filled the first round, the
 * resident kernel, and the gate. */
int
opends_stream_write_enqueue_deferred(struct driver *d, struct file_op *op,
                                     opends_accel_stream_t cus)
{
	struct file_op_write *wr = &op->wr;
	struct opends_stream *s = op->u.stream.opends_stream;
	uint32_t seq = op->u.stream.seq;
	int rc;

	if (d->cfg.assume_aligned_only) {
		rc = opends_accel->launch_host_func(cus, claim_turn_cb, op);
	} else {
		rc = opends_accel->stream_write_value32(cus, s->gate_dptr,
		                                        2 * seq);
		if (rc == 0) {
			rc = opends_accel->stream_wait_value32_geq(
			        cus, wr->turn_dptr, 1);
		}
	}
	if (rc != 0) {
		return rc;
	}
	rc = opends_accel->stage_stream(wr->desc_dptr, wr->turn_dptr,
	                                wr->landed_dptr, cus);
	if (rc != 0) {
		return rc;
	}
	/* the kernel is live: it lands every round it is granted */
	wr->copies = 1;
	wr->enqueued = 1;
	if (d->cfg.assume_aligned_only) {
		return opends_accel->launch_host_func(cus, park_release_cb, op);
	}
	return opends_accel->stream_wait_value32_geq(cus, s->gate_dptr,
	                                             2 * seq + 1);
}

/* Queue round k of a stream write on the user's stream: the thread's turn
 * (not before the first round), the copy, and the landed signal. */
static int
stream_write_enqueue_round(struct driver *d, struct file_op *op,
                           opends_accel_stream_t cus, uint32_t k)
{
	struct file_op_write *wr = &op->wr;
	size_t rs, rl, ds, n;
	int rc;

	write_round(wr, d->cfg.write_buf_nbytes, k, &rs, &rl, &ds, &n);
	if (k > 0 && !d->cfg.assume_aligned_only) {
		rc = opends_accel->stream_wait_value32_geq(cus, wr->turn_dptr,
		                                           k);
		if (rc != 0) {
			return rc;
		}
	}
	rc = opends_accel->copy_from_dev_async(
	        (uint8_t *)wr->buf->host + (ds - rs), wr->src + (ds - wr->head),
	        n, cus);
	if (rc != 0) {
		return rc;
	}
	wr->copies = k + 1;
	if (d->cfg.assume_aligned_only) {
		rc = opends_accel->launch_host_func(cus, stage_round_cb, op);
	} else {
		rc = opends_accel->stream_write_value32(cus, wr->landed_dptr,
		                                        k + 1);
	}
	if (rc != 0) {
		return rc;
	}
	wr->enqueued = k + 1;
	return 0;
}

/* Every round of a stream write, then the gate. The copies run in stream
 * order ahead of the gate, so the stream has reached the write when the
 * first round lands, and the parameters are the values of the call. */
int
opends_stream_write_enqueue(struct driver *d, struct file_op *op,
                            opends_accel_stream_t cus)
{
	struct file_op_write *wr = &op->wr;
	struct opends_stream *s = op->u.stream.opends_stream;
	int rc;

	for (uint32_t k = 0; k < wr->rounds; k++) {
		rc = stream_write_enqueue_round(d, op, cus, k);
		if (rc != 0) {
			return rc;
		}
	}
	if (d->cfg.assume_aligned_only) {
		/* the last round's callback holds the stream at the gate */
		return 0;
	}
	return opends_accel->stream_wait_value32_geq(cus, s->gate_dptr,
	                                             2 * op->u.stream.seq + 1);
}

/* Queue round k of an async write on the default stream. The copy can wait
 * there for streams parked at other gates; this thread does not. */
static void
async_write_enqueue_round(struct io_worker *w, struct file_op *op, uint32_t k)
{
	struct driver *d = w->drv;
	struct file_op_write *wr = &op->wr;
	size_t rs, rl, ds, n;
	int rc;

	write_round(wr, d->cfg.write_buf_nbytes, k, &rs, &rl, &ds, &n);
	rc = opends_accel->copy_from_dev_async(
	        (uint8_t *)wr->buf->host + (ds - rs), wr->src + (ds - wr->head),
	        n, NULL);
	if (rc != 0) {
		op->err = OPENDS_DEVICE_DRIVER_ERROR;
		return;
	}
	wr->copies = k + 1;
	if (d->cfg.assume_aligned_only) {
		rc = opends_accel->launch_host_func(NULL, stage_mark_cb, op);
	} else {
		rc = opends_accel->stream_write_value32(NULL, wr->landed_dptr,
		                                        k + 1);
	}
	if (rc != 0) {
		op->err = OPENDS_DEVICE_DRIVER_ERROR;
		return;
	}
	wr->enqueued = k + 1;
}

static void
write_pwrite_round(struct io_worker *w, struct file_op *op)
{
	struct file_op_write *wr = &op->wr;
	size_t head = wr->round == 0 ? wr->head : 0;
	size_t tail = wr->round + 1 == wr->rounds ? wr->tail : 0;
	int fd = op->h->fd;
	off_t trunc_to = -1;
	size_t rs, rl, ds, n;
	int err = 0;

	write_round(wr, w->drv->cfg.write_buf_nbytes, wr->round, &rs, &rl, &ds,
	            &n);
	if (rl == 0) {
		return;
	}
	if (tail) {
		/* the size of the file now: writes served between the rounds
		 * can have grown it */
		err = opends_direct_trunc_to(fd, wr->start, wr->span,
		                             wr->file_offset + (off_t)wr->size,
		                             &trunc_to);
	}
	if (err == 0) {
		err = opends_direct_fill_edges(fd, op->h->oflags, wr->buf->host,
		                               wr->start + (off_t)rs, rl, head,
		                               tail, w->edge_buf);
	}
	if (err == 0) {
		err = opends_direct_pwrite_span(fd, wr->buf->host, rl,
		                                wr->start + (off_t)rs);
	}
	if (err == 0 && trunc_to >= 0) {
		err = ftruncate(fd, trunc_to);
		if (err < 0) {
			err = -errno;
		}
	}
	if (err != 0) {
		op->err = err == -EINVAL ? OPENDS_INVALID_VALUE
		                         : OPENDS_DEVICE_DRIVER_ERROR;
	}
}

/* No more rounds are written. The queued rounds of a fixed stream write
 * still run into the buffer, so the stream reaches its gate, and it is
 * returned once every queued copy has landed. A live resident kernel gets
 * an empty last round, so it exits; one that has its last round has exited
 * or is about to, and takes no more. */
static void
write_abort(struct file_op *op)
{
	struct file_op_write *wr = &op->wr;
	bool has_last = wr->granted > 0 && wr->granted == wr->rounds;

	if (wr->deferred) {
		if (wr->copies && !has_last) {
			/* an empty last round: the kernel copies nothing and
			 * exits */
			struct opends_stage_copy *desc = wr->desc;

			wr->rounds = wr->granted + 1;
			wr->enqueued = wr->rounds;
			desc->src = 0;
			desc->dst = wr->buf->dptr;
			desc->n_bytes = 0;
			desc->round = wr->rounds;
			desc->last = 1;
			wr->granted = wr->rounds;
			__atomic_store_n(wr->turn, wr->rounds,
			                 __ATOMIC_RELEASE);
		}
		wr->round = wr->rounds;
		return;
	}
	wr->round = wr->rounds;
	if (op->mode == FILE_OP_STREAM) {
		__atomic_store_n(wr->turn, wr->rounds, __ATOMIC_RELEASE);
	}
}

static void
write_complete(struct driver *d, struct file_op *op)
{
	struct file_op_write *wr = &op->wr;
	ssize_t n = op->err ? -(ssize_t)op->err : (ssize_t)wr->size;

	__atomic_fetch_add(&op->h->wr_done, 1, __ATOMIC_ACQ_REL);
	if (wr->buf) {
		/* a copy with no signal behind it may still land: keep the
		 * buffer out of the pool */
		if (wr->deferred || wr->copies == wr->enqueued) {
			opends_write_buf_put(d, wr->buf);
		} else {
			pthread_mutex_lock(&d->write_buf_lock);
			d->write_buf_live--;
			pthread_mutex_unlock(&d->write_buf_lock);
		}
		wr->buf = NULL;
	}
	for (int b = 0; b < OPENDS_STAGE_BLOCKS; b++) {
		wr->landed[b] = 0;
	}
	*wr->turn = 0;
	if (op->mode == FILE_OP_STREAM) {
		*op->u.stream.bytes_read_p = n;
		release_gate(op->u.stream.opends_stream, op->u.stream.seq);
	} else {
		opends_aisio_future_complete(op->u.async.future, n);
	}
	__atomic_store_n(&op->state, FILE_OP_FREE, __ATOMIC_RELEASE);
}

/* Service a write in flight: pwrite each round that has landed, let the
 * next one in, and complete after the last. Never waits. */
void
opends_write_poll(struct io_worker *w, struct file_op *op)
{
	struct file_op_write *wr = &op->wr;
	uint32_t landed = write_landed(wr);

	/* the pwrite breaks a layout lease, and would wait for these reads,
	 * which may be this thread's own */
	if (w->drv->cfg.layout_lease && !op->err && wr->round < wr->rounds &&
	    __atomic_load_n(&op->h->holds, __ATOMIC_ACQUIRE)) {
		return;
	}

	while (!op->err && wr->round < wr->rounds && landed > wr->round) {
		write_pwrite_round(w, op);
		wr->round++;
		if (op->err) {
			write_abort(op);
		} else if (wr->round < wr->rounds) {
			if (op->mode == FILE_OP_STREAM) {
				write_grant(w->drv, op, wr->round);
			} else {
				async_write_enqueue_round(w, op, wr->round);
				if (op->err) {
					write_abort(op);
				}
			}
		}
		landed = write_landed(wr);
	}
	if (wr->round < wr->rounds || landed < wr->enqueued) {
		return;
	}
	write_complete(w->drv, op);
}

/* Start a PENDING write. Returns true when it has to stay pending: an async
 * write with no free buffer. */
bool
opends_dispatch_write(struct io_worker *w, struct file_op *op)
{
	struct driver *d = w->drv;
	struct file_op_write *wr = &op->wr;

	if (op->mode == FILE_OP_STREAM && wr->deferred) {
		/* the stream has arrived: the parameters are read now, and the
		 * resident kernel gets at least an empty round, so it exits */
		wr->size = *op->u.stream.size_p;
		wr->file_offset = *op->u.stream.file_offset_p;
		wr->buf_offset = *op->u.stream.buf_offset_p;
		wr->src = (const uint8_t *)op->buf_base + wr->buf_offset;
		if (!op->err && wr->size &&
		    !opends_aisio_range_registered(d, wr->src, wr->size)) {
			op->err = OPENDS_MEMORY_NOT_REGISTERED;
		}
		if (!op->err) {
			/* a write of nothing has no span */
			if (wr->size) {
				opends_write_geometry(d, wr);
			}
			if (wr->rounds == 0) {
				wr->rounds = 1;
			}
			if (wr->copies) {
				wr->enqueued = wr->rounds;
			}
		}
	} else if (op->mode == FILE_OP_STREAM) {
		/* the queued copies used the values of the call */
		if (!op->err &&
		    (*op->u.stream.size_p != wr->size ||
		     *op->u.stream.file_offset_p != wr->file_offset ||
		     *op->u.stream.buf_offset_p != wr->buf_offset)) {
			op->err = OPENDS_INVALID_VALUE;
		}
	} else if (wr->size) {
		if (!opends_aisio_range_registered(d, wr->src, wr->size)) {
			op->err = OPENDS_MEMORY_NOT_REGISTERED;
		} else if (!wr->buf) {
			wr->buf = opends_write_buf_take(d);
			if (!wr->buf) {
				return true;
			}
		}
		if (!op->err) {
			opends_write_geometry(d, wr);
		}
	}
	__atomic_store_n(&op->state, FILE_OP_IN_FLIGHT, __ATOMIC_RELEASE);
	__atomic_fetch_add(&op->h->wr_started, 1, __ATOMIC_ACQ_REL);
	if (op->err) {
		write_abort(op);
	} else if (op->mode == FILE_OP_STREAM && wr->deferred) {
		if (wr->copies) {
			write_grant(d, op, 0);
		}
	} else if (op->mode == FILE_OP_ASYNC && wr->size) {
		async_write_enqueue_round(w, op, 0);
		if (op->err) {
			write_abort(op);
		}
	}
	opends_write_poll(w, op);
	return false;
}

/* Returns 0 on success; on failure, the dev_err to report (vendor code or
 * -1). */
/* The turn and landed words of worker idx's op slots, behind the stream
 * gates and the kernel read words, and the stage descriptors. */
int
opends_write_words_setup(struct driver *d, struct io_worker *w, int idx)
{
	uint32_t *words = (uint32_t *)d->stream_words_host;
	size_t base =
	        MAX_STREAMS + (size_t)d->cfg.n_io_threads +
	        (size_t)idx * FILE_OP_QUEUE_SIZE * (1 + OPENDS_STAGE_BLOCKS);
	size_t descs_bytes =
	        FILE_OP_QUEUE_SIZE * sizeof(struct opends_stage_copy);
	void *host = NULL;
	int rc;

	rc = opends_accel->host_alloc_mapped(descs_bytes, &host,
	                                     &w->descs_dptr);
	if (rc != 0) {
		return -1;
	}
	memset(host, 0, descs_bytes);
	w->descs = host;

	for (uint32_t s = 0; s < FILE_OP_QUEUE_SIZE; s++) {
		struct file_op_write *wr = &w->file_op_queue[s].wr;
		size_t i = base + (size_t)s * (1 + OPENDS_STAGE_BLOCKS);

		wr->turn = &words[i];
		wr->landed = &words[i + 1];
		wr->turn_dptr = d->stream_words_dptr + i * sizeof(uint32_t);
		wr->landed_dptr =
		        d->stream_words_dptr + (i + 1) * sizeof(uint32_t);
		wr->desc = &w->descs[s];
		wr->desc_dptr = w->descs_dptr +
		                (size_t)s * sizeof(struct opends_stage_copy);
	}
	return 0;
}

/* Read the next chunk into the pinned buffer and queue its copy on the
 * default stream, with the write of the word behind it. An I/O thread must
 * not wait for the accelerator: a stream can wait for this thread. */
static void
kernel_read_chunk(struct io_worker *w)
{
	struct kernel_read *k = &w->kread;
	struct file_op *op = k->op;
	off_t start = (off_t)k->off & ~(off_t)(OPENDS_DIRECT_ALIGN - 1);
	size_t head = (size_t)((off_t)k->off - start);
	size_t n = k->buf_nbytes - head;
	size_t span;
	ssize_t got;
	int err;

	if (n > k->remaining) {
		n = k->remaining;
	}
	span = (head + n + OPENDS_DIRECT_ALIGN - 1) &
	       ~(size_t)(OPENDS_DIRECT_ALIGN - 1);
	got = opends_direct_pread_span(op->h->fd, k->buf, span, start);
	if (got < 0) {
		op->err = (got == -(ssize_t)EINVAL)
		                  ? OPENDS_INVALID_VALUE
		                  : OPENDS_DEVICE_DRIVER_ERROR;
		goto done;
	}
	if ((size_t)got <= head) {
		goto done;
	}
	if ((size_t)got - head < n) {
		n = (size_t)got - head;
		k->last = true;
	}

	err = opends_accel->copy_to_dev_async(k->dst, (uint8_t *)k->buf + head,
	                                      n);
	if (err != 0) {
		op->err = OPENDS_DEVICE_DRIVER_ERROR;
		goto done;
	}
	k->seq++;
	err = opends_accel->stream_write_value32(NULL, k->word_dptr, k->seq);
	if (err != 0) {
		/* nothing tells when the queued copy has run, so the buffer
		 * cannot be used again */
		k->broken = true;
		op->err = OPENDS_DEVICE_DRIVER_ERROR;
		goto done;
	}
	op->bytes_acc += n;
	k->dst += n;
	k->off += n;
	k->remaining -= n;
	return;
done:
	op->chunks_remaining = 0;
	k->op = NULL;
}

void
opends_kernel_read_poll(struct io_worker *w)
{
	struct kernel_read *k = &w->kread;

	if (__atomic_load_n(k->word, __ATOMIC_ACQUIRE) != k->seq) {
		return;
	}
	if (k->remaining == 0 || k->last) {
		k->op->chunks_remaining = 0;
		k->op = NULL;
		return;
	}
	kernel_read_chunk(w);
}

void
opends_kernel_read_start(struct io_worker *w, struct file_op *op, uint8_t *dst,
                         size_t size, uint64_t req_start)
{
	struct kernel_read *k = &w->kread;

	k->op = op;
	k->dst = dst;
	k->off = req_start;
	k->remaining = size;
	k->last = false;
	op->chunks_remaining = 1;
	kernel_read_chunk(w);
}

int
opends_kernel_read_setup(struct driver *d, struct io_worker *w)
{
	struct kernel_read *k = &w->kread;
	int err;

	/* the same chunk size as on the direct path */
	k->buf_nbytes = ((size_t)d->mdts_nbytes + OPENDS_DIRECT_ALIGN - 1) &
	                ~(size_t)(OPENDS_DIRECT_ALIGN - 1);
	err = posix_memalign(&k->buf, OPENDS_DIRECT_ALIGN, k->buf_nbytes);
	if (err != 0) {
		k->buf = NULL;
		return -1;
	}
	err = opends_accel->host_pin(k->buf, k->buf_nbytes, NULL);
	if (err != 0) {
		free(k->buf);
		k->buf = NULL;
		return -1;
	}
	return 0;
}

void
opends_kernel_read_teardown(struct io_worker *w)
{
	if (!w->kread.buf) {
		return;
	}
	opends_accel->host_unpin(w->kread.buf);
	free(w->kread.buf);
	w->kread.buf = NULL;
}
