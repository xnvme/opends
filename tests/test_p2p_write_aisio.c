/* SPDX-License-Identifier: BSD-3-Clause */
#define _GNU_SOURCE

/*
 * In-place write test for the aisio backend on a live HOMI/qublk stack.
 *
 * A write inside a file's written extents goes GPU to NVMe by DMA under the
 * lease on the registered descriptor; the kernel path carries the rest. A
 * write the kernel carried moves the file's mtime and a write by DMA does
 * not, which is how the parts tell the two apart.
 *
 * The file is laid out before it is registered: 2 MiB of data written through
 * the page cache, of which 64 KiB at 1 MiB are shared with a clone, and
 * 256 KiB of preallocated blocks behind them. The page cache keeps the data,
 * so a buffered read at the end shows a write by DMA that left old pages.
 */

#include "opends.h"
#include "test_aisio_homi.h"
#include "test_cuda_common.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <errno.h>
#include <fcntl.h>
#include <linux/fs.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define KIB ((size_t)1024)
#define MIB (1024 * KIB)
#define ALIGN 4096
#define PIECE (64 * KIB)
#define DATA_SIZE (2 * MIB)
#define SHARED_OFF (1 * MIB)
#define PREALLOC_SIZE (256 * KIB)
#define IMAGE_SIZE (4 * MIB)
#define FIXED                                                                  \
	(OPENDS_STREAM_FIXED_BUF_OFFSET | OPENDS_STREAM_FIXED_FILE_OFFSET |    \
	 OPENDS_STREAM_FIXED_FILE_SIZE)

/* The path a write has to take. One off the page grid may take either: the
 * LBA size of the drive decides. */
enum path { BY_KERNEL, BY_DMA, BY_EITHER };

struct env {
	struct aisio_homi a;
	const char *path;
	char clone[4096];
	void *gpu;            /* IMAGE_SIZE */
	unsigned char *host;  /* IMAGE_SIZE */
	unsigned char *image; /* what the file holds */
	off_t size;           /* of the file */
};

static void
fill(unsigned char *p, size_t n, unsigned seed)
{
	for (size_t i = 0; i < n; i++) {
		p[i] = (unsigned char)((i * 7 + seed) & 0xff);
	}
}

static int
kernel_write(int fd, const void *host, size_t n, off_t off)
{
	size_t done = 0;
	ssize_t w;

	while (done < n) {
		w = pwrite(fd, (const unsigned char *)host + done, n - done,
		           off + (off_t)done);
		if (w < 0 && errno == EINTR) {
			continue;
		}
		if (w <= 0) {
			return -1;
		}
		done += (size_t)w;
	}
	return 0;
}

/* Compare a range of the file, read through fd, with the image. */
static int
file_check(const char *what, struct env *e, int fd, size_t n, off_t off)
{
	size_t done = 0;
	ssize_t r;

	while (done < n) {
		r = pread(fd, e->host + done, n - done, off + (off_t)done);
		if (r < 0 && errno == EINTR) {
			continue;
		}
		if (r <= 0) {
			break;
		}
		done += (size_t)r;
	}
	if (done != n || memcmp(e->host, e->image + off, n)) {
		fprintf(stderr, "  %s: the file differs at %zu@%lld\n", what, n,
		        (long long)off);
		return -1;
	}
	return 0;
}

/* Write n bytes of a new pattern at off through OpenDS, from the start of the
 * GPU buffer, and check the path it took and the size it left. */
static int
write_check(const char *what, struct env *e, unsigned seed, size_t n, off_t off,
            off_t land, enum path want)
{
	struct stat before, after;
	bool moved;
	ssize_t w;
	int err;

	fill(e->image + land, n, seed);
	cuda_buf_from_host(e->gpu, e->image + land, n);
	if (land + (off_t)n > e->size) {
		e->size = land + (off_t)n;
	}
	/* mtime is coarse: a write lands in a later tick than the last */
	usleep(20000);
	err = fstat(e->a.fd, &before);
	if (err < 0) {
		return -1;
	}
	w = opends_sync_write(e->a.fh, e->gpu, n, off, 0);
	if (w != (ssize_t)n) {
		fprintf(stderr, "  %s: write %zu@%lld: %zd (%s)\n", what, n,
		        (long long)off, w,
		        w < 0 ? OPENDS_ERRSTR((int)w) : "short write");
		return -1;
	}
	err = fstat(e->a.fd, &after);
	if (err < 0) {
		return -1;
	}
	moved = before.st_mtim.tv_sec != after.st_mtim.tv_sec ||
	        before.st_mtim.tv_nsec != after.st_mtim.tv_nsec;
	if (want != BY_EITHER && moved != (want == BY_KERNEL)) {
		fprintf(stderr, "  %s: the write took the %s path\n", what,
		        moved ? "kernel" : "DMA");
		return -1;
	}
	if (after.st_size != e->size) {
		fprintf(stderr, "  %s: size %lld after the write, want %lld\n",
		        what, (long long)after.st_size, (long long)e->size);
		return -1;
	}
	return 0;
}

static int
part_written(struct env *e)
{
	const off_t off = 256 * KIB;
	const size_t len = 512 * KIB;
	ssize_t r;
	int err;

	err = write_check("written", e, 2, len, off, off, BY_DMA);
	if (err < 0) {
		return -1;
	}
	cuda_buf_zero(e->gpu, len);
	r = opends_sync_read(e->a.fh, e->gpu, len, off, 0);
	cuda_buf_to_host(e->host, e->gpu, len);
	if (r != (ssize_t)len || memcmp(e->host, e->image + off, len)) {
		fprintf(stderr, "  written: read back through OpenDS: %zd\n",
		        r);
		return -1;
	}
	err = file_check("written", e, e->a.fd, DATA_SIZE, 0);
	if (err < 0) {
		return -1;
	}
	fprintf(stderr, "[1] DMA overwrite of written extents ok\n");
	return 0;
}

/* A source that is not registered is refused on every path: the write
 * returns OPENDS_MEMORY_NOT_REGISTERED and the file is left alone. */
static int
part_unregistered_source(struct env *e)
{
	const off_t off = 768 * KIB;
	void *raw = NULL;
	cudaError_t cerr;
	int failed = -1;
	ssize_t w;
	int err;

	cerr = cudaMalloc(&raw, PIECE);
	if (cerr != cudaSuccess) {
		fprintf(stderr, "  unregistered: cudaMalloc failed\n");
		return -1;
	}
	w = opends_sync_write(e->a.fh, raw, PIECE, off, 0);
	if (w != -(ssize_t)OPENDS_MEMORY_NOT_REGISTERED) {
		fprintf(stderr,
		        "  unregistered: write returned %zd, want "
		        "-OPENDS_MEMORY_NOT_REGISTERED\n",
		        w);
		goto out;
	}
	err = file_check("unregistered", e, e->a.fd, PIECE, off);
	if (err < 0) {
		goto out;
	}
	fprintf(stderr, "[2] unregistered source refused ok\n");
	failed = 0;
out:
	cudaFree(raw);
	return failed;
}

/* Aligned writes from a registered buffer that the kernel has to carry:
 * blocks that hold no data yet, blocks a clone shares, the end of the file,
 * and the last block of a file that ends inside it. The clone keeps its
 * bytes. */
static int
part_kernel_path(struct env *e)
{
	unsigned char *was = NULL;
	int failed = -1;
	ssize_t r = -1;
	int cfd = -1;
	off_t end;
	int err;

	was = malloc(PIECE);
	if (!was) {
		return -1;
	}
	memcpy(was, e->image + SHARED_OFF, PIECE);

	err = write_check("preallocated", e, 5, PIECE, DATA_SIZE, DATA_SIZE,
	                  BY_KERNEL);
	if (err < 0) {
		goto out;
	}
	err = write_check("shared", e, 6, PIECE, SHARED_OFF, SHARED_OFF,
	                  BY_KERNEL);
	if (err < 0) {
		goto out;
	}
	end = e->size;
	err = write_check("the end", e, 7, PIECE, end, end, BY_KERNEL);
	if (err < 0) {
		goto out;
	}
	end = e->size;
	err = write_check("a short tail", e, 16, 100, end, end, BY_KERNEL);
	if (err < 0) {
		goto out;
	}
	err = write_check("over the tail", e, 17, ALIGN, end, end, BY_KERNEL);
	if (err < 0) {
		goto out;
	}
	err = file_check("kernel path", e, e->a.fd, (size_t)e->size, 0);
	if (err < 0) {
		goto out;
	}
	cfd = open(e->clone, O_RDONLY);
	if (cfd >= 0) {
		r = pread(cfd, e->host, PIECE, 0);
		close(cfd);
	}
	if (r != (ssize_t)PIECE || memcmp(e->host, was, PIECE)) {
		fprintf(stderr, "  shared: the clone changed\n");
		goto out;
	}
	fprintf(stderr, "[3] preallocated, shared and end of file by the "
	                "kernel ok\n");
	failed = 0;
out:
	free(was);
	return failed;
}

/* A write that ends inside pages the page cache holds. On 512-byte LBAs it
 * goes by DMA, and the buffered read at the end shows whether the pages at
 * its edges went. No write by the kernel may follow near it. */
static int
part_page_edges(struct env *e)
{
	const off_t off = 1536 * KIB + 512;
	int err;

	err = posix_fadvise(e->a.fd, off - 512, 2 * ALIGN, POSIX_FADV_WILLNEED);
	if (err != 0) {
		return -1;
	}
	/* the readahead lands */
	usleep(20000);
	return write_check("page edges", e, 3, ALIGN + 512, off, off,
	                   BY_EITHER);
}

static void
plug_cb(void *arg)
{
	struct timespec nap = {0, 1000000};
	int *pulled = arg;

	while (!__atomic_load_n(pulled, __ATOMIC_ACQUIRE)) {
		nanosleep(&nap, NULL);
	}
}

/* Put a new pattern at the start of the GPU buffer, the source of a stream
 * write. The buffer helpers wait for the device, so none of them may run
 * between plug() and pull(). */
static void
load_source(struct env *e, unsigned seed, size_t n)
{
	fill(e->host, n, seed);
	cuda_buf_from_host(e->gpu, e->host, n);
}

static int
plug(CUstream stream, int *pulled)
{
	CUresult cr;

	__atomic_store_n(pulled, 0, __ATOMIC_RELEASE);
	cr = cuLaunchHostFunc(stream, plug_cb, pulled);
	return cr == CUDA_SUCCESS ? 0 : -1;
}

/* Let the stream go on and wait for what is queued on it. */
static int
pull(CUstream stream, int *pulled)
{
	CUresult cr;

	__atomic_store_n(pulled, 1, __ATOMIC_RELEASE);
	cr = cuStreamSynchronize(stream);
	return cr == CUDA_SUCCESS ? 0 : -1;
}

/* Queue a write from the start of the GPU buffer on the stream. The values
 * stay where the stream can read them. */
static int
stream_write(struct env *e, CUstream stream, size_t *size, off_t *off,
             off_t *boff, ssize_t *written)
{
	opends_error_t err;

	*boff = 0;
	*written = 0;
	err = opends_stream_write(e->a.fh, e->gpu, size, off, boff, written,
	                          stream);
	return err.err == OPENDS_SUCCESS ? 0 : -1;
}

static bool
mtime_moved(const struct stat *a, const struct stat *b)
{
	return a->st_mtim.tv_sec != b->st_mtim.tv_sec ||
	       a->st_mtim.tv_nsec != b->st_mtim.tv_nsec;
}

/* A write by DMA on a stream with the FIXED flags. */
static int
stream_plain(struct env *e, CUstream stream)
{
	struct stat before, after;
	size_t size = PIECE;
	ssize_t written;
	off_t off = 0;
	CUresult cr;
	off_t boff;
	int err;

	err = fstat(e->a.fd, &before);
	if (err < 0) {
		return -1;
	}
	load_source(e, 8, PIECE);
	err = stream_write(e, stream, &size, &off, &boff, &written);
	cr = cuStreamSynchronize(stream);
	if (err < 0 || cr != CUDA_SUCCESS || written != (ssize_t)PIECE) {
		fprintf(stderr, "  stream: write: %zd\n", written);
		return -1;
	}
	fill(e->image + off, PIECE, 8);
	err = fstat(e->a.fd, &after);
	if (err < 0 || mtime_moved(&before, &after)) {
		fprintf(stderr, "  stream: the write took the kernel path\n");
		return -1;
	}
	return file_check("stream", e, e->a.fd, PIECE, off);
}

/* A value that changes after the call fails the write. */
static int
stream_late_value(struct env *e, CUstream stream, int *pulled)
{
	size_t size = PIECE;
	off_t off = PIECE;
	ssize_t written;
	off_t boff;
	int perr;
	int err;

	load_source(e, 9, PIECE);
	err = plug(stream, pulled);
	if (err < 0) {
		return -1;
	}
	err = stream_write(e, stream, &size, &off, &boff, &written);
	size = 2 * PIECE;
	perr = pull(stream, pulled);
	if (perr < 0 || err < 0 || written != -(ssize_t)OPENDS_INVALID_VALUE) {
		fprintf(stderr, "  late value: write: %zd, want %zd\n", written,
		        -(ssize_t)OPENDS_INVALID_VALUE);
		return -1;
	}
	return file_check("late value", e, e->a.fd, 2 * PIECE, off);
}

/* A write that waits for its stream holds no lease: a write the kernel
 * carries and a read behind it go on. */
static int
stream_queued(struct env *e, CUstream stream, int *pulled)
{
	const off_t koff = 300 * KIB + 7;
	const size_t klen = 100;
	off_t off = 2 * PIECE;
	size_t size = PIECE;
	ssize_t written;
	ssize_t w = -1;
	ssize_t r = -1;
	off_t boff;
	int perr;
	int err;

	load_source(e, 10, PIECE);
	fill(e->image + koff, klen, 11);
	cuda_buf_from_host((unsigned char *)e->gpu + MIB, e->image + koff,
	                   klen);
	err = plug(stream, pulled);
	if (err < 0) {
		return -1;
	}
	err = stream_write(e, stream, &size, &off, &boff, &written);
	if (err == 0) {
		w = opends_sync_write(e->a.fh, e->gpu, klen, koff, (off_t)MIB);
		r = opends_sync_read(e->a.fh, e->gpu, PIECE, 256 * KIB,
		                     (off_t)(2 * MIB));
	}
	perr = pull(stream, pulled);
	if (perr < 0 || err < 0) {
		return -1;
	}
	cuda_buf_to_host(e->host, (unsigned char *)e->gpu + 2 * MIB, PIECE);
	if (w != (ssize_t)klen || r != (ssize_t)PIECE ||
	    memcmp(e->host, e->image + 256 * KIB, PIECE)) {
		fprintf(stderr,
		        "  queued: write by the kernel: %zd, read behind it: "
		        "%zd\n",
		        w, r);
		return -1;
	}
	if (written != (ssize_t)PIECE) {
		fprintf(stderr, "  queued: stream write: %zd\n", written);
		return -1;
	}
	fill(e->image + off, PIECE, 10);
	return file_check("queued", e, e->a.fd, 512 * KIB, 0);
}

/* The blocks of the range change between the call and the arrival of the
 * stream: the write goes to the blocks the file holds then. */
static int
stream_moved_blocks(struct env *e, CUstream stream, int *pulled)
{
	unsigned char *other = NULL;
	off_t off = 512 * KIB;
	size_t size = PIECE;
	ssize_t written;
	int kerr = -1;
	off_t boff;
	int perr;
	int err;

	err = posix_memalign((void **)&other, ALIGN, PIECE);
	if (err != 0) {
		return -1;
	}
	fill(other, PIECE, 13);
	load_source(e, 12, PIECE);
	err = plug(stream, pulled);
	if (err < 0) {
		free(other);
		return -1;
	}
	err = stream_write(e, stream, &size, &off, &boff, &written);
	if (err == 0) {
		/* ctime is coarse: the change lands in a later tick */
		usleep(20000);
		kerr = fallocate(e->a.fd,
		                 FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
		                 off, PIECE);
	}
	if (kerr == 0) {
		kerr = kernel_write(e->a.fd, other, PIECE, off);
	}
	perr = pull(stream, pulled);
	free(other);
	if (perr < 0 || err < 0 || kerr < 0) {
		fprintf(stderr, "  moved blocks: no punch and rewrite\n");
		return -1;
	}
	if (written != (ssize_t)PIECE) {
		fprintf(stderr, "  moved blocks: stream write: %zd (%s)\n",
		        written,
		        written < 0 ? OPENDS_ERRSTR((int)written) : "short");
		return -1;
	}
	fill(e->image + off, PIECE, 12);
	return file_check("moved blocks", e, e->a.fd, PIECE, off);
}

/* The blocks of the range are gone when the stream arrives: the write
 * fails. */
static int
stream_gone_blocks(struct env *e, CUstream stream, int *pulled)
{
	off_t off = 576 * KIB;
	size_t size = PIECE;
	ssize_t written;
	int kerr = -1;
	off_t boff;
	int perr;
	int err;

	load_source(e, 18, PIECE);
	err = plug(stream, pulled);
	if (err < 0) {
		return -1;
	}
	err = stream_write(e, stream, &size, &off, &boff, &written);
	if (err == 0) {
		/* ctime is coarse: the change lands in a later tick */
		usleep(20000);
		kerr = fallocate(e->a.fd,
		                 FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
		                 off, PIECE);
	}
	perr = pull(stream, pulled);
	if (perr < 0 || err < 0 || kerr < 0) {
		fprintf(stderr, "  gone blocks: no punch\n");
		return -1;
	}
	if (written != -(ssize_t)OPENDS_FS_SETUP_ERROR) {
		fprintf(stderr, "  gone blocks: stream write: %zd, want %zd\n",
		        written, -(ssize_t)OPENDS_FS_SETUP_ERROR);
		return -1;
	}
	memset(e->image + off, 0, PIECE);
	return file_check("gone blocks", e, e->a.fd, PIECE, off);
}

struct holder {
	const char *path;
	int open;
};

static void *
holder_thread(void *arg)
{
	struct holder *h = arg;
	int fd;

	fd = open(h->path, O_RDONLY);
	__atomic_store_n(&h->open, 1, __ATOMIC_RELEASE);
	sleep(1);
	if (fd >= 0) {
		close(fd);
	}
	return NULL;
}

/* The file is open elsewhere when the stream arrives: the write waits for
 * the lease and goes by DMA once the file is closed. */
static int
stream_waits(struct env *e, CUstream stream, int *pulled)
{
	struct holder h = {.path = e->path};
	struct timespec nap = {0, 1000000};
	struct stat before, after;
	off_t off = 640 * KIB;
	size_t size = PIECE;
	ssize_t written;
	pthread_t thread;
	int terr = -1;
	off_t boff;
	int perr;
	int err;

	err = fstat(e->a.fd, &before);
	if (err < 0) {
		return -1;
	}
	load_source(e, 19, PIECE);
	err = plug(stream, pulled);
	if (err < 0) {
		return -1;
	}
	err = stream_write(e, stream, &size, &off, &boff, &written);
	if (err == 0) {
		terr = pthread_create(&thread, NULL, holder_thread, &h);
	}
	while (terr == 0 && !__atomic_load_n(&h.open, __ATOMIC_ACQUIRE)) {
		nanosleep(&nap, NULL);
	}
	perr = pull(stream, pulled);
	if (terr == 0) {
		pthread_join(thread, NULL);
	}
	if (perr < 0 || err < 0 || terr != 0) {
		return -1;
	}
	if (written != (ssize_t)PIECE) {
		fprintf(stderr, "  waits: stream write: %zd (%s)\n", written,
		        written < 0 ? OPENDS_ERRSTR((int)written) : "short");
		return -1;
	}
	fill(e->image + off, PIECE, 19);
	err = fstat(e->a.fd, &after);
	if (err < 0 || mtime_moved(&before, &after)) {
		fprintf(stderr, "  waits: the write took the kernel path\n");
		return -1;
	}
	return file_check("waits", e, e->a.fd, PIECE, off);
}

static int
part_stream(struct env *e)
{
	CUstream stream = NULL;
	opends_error_t oerr;
	static int pulled;
	int failed = -1;
	CUresult cr;
	int err;

	cr = cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);
	if (cr != CUDA_SUCCESS) {
		fprintf(stderr, "  stream: no stream\n");
		return -1;
	}
	oerr = opends_stream_register(stream, FIXED);
	if (oerr.err != OPENDS_SUCCESS) {
		fprintf(stderr, "  stream: not registered\n");
		cuStreamDestroy(stream);
		return -1;
	}
	err = stream_plain(e, stream);
	if (err == 0) {
		err = stream_late_value(e, stream, &pulled);
	}
	if (err == 0) {
		err = stream_queued(e, stream, &pulled);
	}
	if (err == 0) {
		err = stream_moved_blocks(e, stream, &pulled);
	}
	if (err == 0) {
		err = stream_gone_blocks(e, stream, &pulled);
	}
	if (err == 0) {
		err = stream_waits(e, stream, &pulled);
	}
	if (err == 0) {
		fprintf(stderr, "[4] stream writes by DMA ok\n");
		failed = 0;
	}
	opends_stream_deregister(stream);
	cuStreamDestroy(stream);
	return failed;
}

/* A descriptor the kernel treats in its own way keeps the kernel path: one
 * that appends lands at the end whatever the offset, one that is synchronous
 * returns with the data stable, and one open for writing only has no lease
 * the kernel path can share. */
static int
part_descriptor(struct env *e, int flags, const char *what, unsigned seed,
                off_t land)
{
	int err;
	int fd;

	err = aisio_homi_setup_flags(e->path, flags, &e->a);
	if (err < 0) {
		return -1;
	}
	e->gpu = test_dev_alloc(PIECE);
	err = -1;
	if (e->gpu) {
		err = write_check(what, e, seed, PIECE, 0, land, BY_KERNEL);
		opends_free(e->gpu);
		e->gpu = NULL;
	}
	aisio_homi_teardown(&e->a);
	if (err < 0) {
		return -1;
	}
	fd = open(e->path, O_RDONLY | O_DIRECT);
	if (fd < 0) {
		return -1;
	}
	err = file_check(what, e, fd, (size_t)e->size, 0);
	close(fd);
	if (err == 0) {
		fprintf(stderr, "    %s ok\n", what);
	}
	return err;
}

/* Lay the file out and leave it closed. */
static int
prepare(struct env *e)
{
	struct file_clone_range range = {
	        .src_offset = SHARED_OFF,
	        .src_length = PIECE,
	};
	int cfd = -1;
	int err;
	int fd;

	fill(e->image, DATA_SIZE, 1);
	memset(e->image + DATA_SIZE, 0, IMAGE_SIZE - DATA_SIZE);
	e->size = (off_t)(DATA_SIZE + PREALLOC_SIZE);

	fd = open(e->path, O_RDWR | O_TRUNC);
	if (fd < 0) {
		return -1;
	}
	err = kernel_write(fd, e->image, DATA_SIZE, 0);
	if (err == 0) {
		err = fsync(fd);
	}
	if (err == 0) {
		err = fallocate(fd, 0, DATA_SIZE, PREALLOC_SIZE);
	}
	if (err == 0) {
		cfd = open(e->clone, O_WRONLY | O_CREAT | O_TRUNC, 0644);
		err = cfd < 0 ? -1 : 0;
	}
	if (err == 0) {
		range.src_fd = fd;
		err = ioctl(cfd, FICLONERANGE, &range);
	}
	if (cfd >= 0) {
		close(cfd);
	}
	close(fd);
	return err;
}

int
main(int argc, char **argv)
{
	struct env e = {0};
	int failed = 0;
	int err;
	int fd;

	if (argc != 2) {
		fprintf(stderr, "usage: %s <file-on-mount>\n", argv[0]);
		return 1;
	}
	e.path = argv[1];
	snprintf(e.clone, sizeof(e.clone), "%s.clone", e.path);
	e.image = malloc(IMAGE_SIZE);
	err = posix_memalign((void **)&e.host, ALIGN, IMAGE_SIZE);
	if (err == 0 && e.image) {
		err = prepare(&e);
	}
	if (err != 0 || !e.image) {
		fprintf(stderr, "preparing %s failed\n", e.path);
		unlink(e.clone);
		return 1;
	}

	fprintf(stderr, "in-place write tests (aisio backend, HOMI)\n");

	err = aisio_homi_setup_flags(e.path, O_RDWR | O_DIRECT, &e.a);
	if (err < 0) {
		unlink(e.clone);
		return 1;
	}
	e.gpu = test_dev_alloc(IMAGE_SIZE);
	if (!e.gpu) {
		fprintf(stderr, "allocation failed\n");
		aisio_homi_teardown(&e.a);
		unlink(e.clone);
		return 1;
	}
	failed += part_written(&e) != 0;
	failed += part_unregistered_source(&e) != 0;
	failed += part_kernel_path(&e) != 0;
	failed += part_stream(&e) != 0;
	failed += part_page_edges(&e) != 0;
	opends_free(e.gpu);
	e.gpu = NULL;
	aisio_homi_teardown(&e.a);

	/* The page cache held the file from before the writes by DMA. */
	err = -1;
	fd = open(e.path, O_RDONLY);
	if (fd >= 0) {
		err = file_check("cached pages", &e, fd, (size_t)e.size, 0);
		close(fd);
	}
	if (err == 0) {
		fprintf(stderr, "[5] no stale cached pages ok\n");
	}
	failed += err != 0;

	err = part_descriptor(&e, O_RDWR | O_DIRECT | O_APPEND, "append", 14,
	                      e.size);
	if (err == 0) {
		err = part_descriptor(&e, O_RDWR | O_DIRECT | O_DSYNC,
		                      "synchronous", 20, 0);
	}
	if (err == 0) {
		err = part_descriptor(&e, O_WRONLY | O_DIRECT, "write-only", 15,
		                      0);
	}
	if (err == 0) {
		fprintf(stderr, "[6] descriptors the kernel treats in its own "
		                "way ok\n");
	}
	failed += err != 0;

	unlink(e.clone);
	free(e.image);
	free(e.host);
	if (failed) {
		fprintf(stderr, "%d test(s) failed\n", failed);
	} else {
		fprintf(stderr, "all ok\n");
	}
	return failed ? 1 : 0;
}
