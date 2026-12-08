/* SPDX-License-Identifier: BSD-3-Clause */
#define _GNU_SOURCE

/*
 * Files on several drives of one HOMI group, for the aisio backend.
 *
 * Run with the stack up on two or more drives, a file system mounted from
 * each, and the mount of each drive in the drive's variable (OPENDS_HOMI_MNT,
 * OPENDS_HOMI_MNT_1 and so on). The first argument is the mounts as a
 * comma-separated list in the order of the drives, since the test makes its
 * file in <mount>/opends_tests of each. With the drives as a second argument,
 * and in raw block mode, the blocks of each file are also read through homi's
 * character device of its drive.
 *
 * Every file has a pattern of its own, with the number of its drive in each
 * word. The driver binds a file to the drive whose mount holds the file, so
 * a read that went to another drive returns other words, and a write that
 * went to another drive leaves the file as it was. File systems made the
 * same way put their first files at the same blocks, so such a write lands
 * in the file on the other drive. All files are read again after every
 * write.
 */

#include "opends.h"
#include "test_cuda_common.h"

#include <cuda.h>

#include <errno.h>
#include <fcntl.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

#define KIB ((size_t)1024)
#define MIB (1024 * KIB)
#define ALIGN 4096
#define FILE_SIZE (8 * MIB)
#define WORDS (FILE_SIZE / sizeof(uint32_t))
#define PIECE (256 * KIB)
#define PIECES (FILE_SIZE / PIECE)
#define MAX_DRIVES 16

struct drive {
	unsigned id;
	char path[4096];
	uint32_t *image; /* what the file holds */
	int fd;
	opends_handle_t fh;
	off_t boff; /* of this drive's part of the GPU buffer */
	pthread_t thread;
	int failed;
	/* for a stream read, whose values stay where the stream reads them */
	size_t ssize;
	off_t soff;
	off_t sboff;
	ssize_t sread;
};

struct env {
	struct drive drives[MAX_DRIVES];
	unsigned n;
	CUcontext cuctx;
	void *gpu;      /* n parts of FILE_SIZE */
	uint32_t *host; /* FILE_SIZE */
};

/* The drive, a generation and the place in the file, in every word. */
static void
fill(uint32_t *image, size_t first, size_t n, unsigned id, unsigned gen)
{
	for (size_t w = first; w < first + n; w++) {
		image[w] = ((uint32_t)gen << 28) | ((uint32_t)id << 24) |
		           (uint32_t)w;
	}
}

/* Compare words of a file, as they were read into got, with its image. */
static int
check(const char *what, const struct drive *d, const uint32_t *got,
      size_t first, size_t n)
{
	for (size_t w = first; w < first + n; w++) {
		if (got[w - first] == d->image[w]) {
			continue;
		}
		fprintf(stderr,
		        "  %s: word %zu of the file on drive %u is 0x%08x, "
		        "want 0x%08x (in the pattern, drive %u word %u)\n",
		        what, w, d->id, got[w - first], d->image[w],
		        (got[w - first] >> 24) & 0xf,
		        got[w - first] & 0xffffff);
		return -1;
	}
	return 0;
}

static int
kernel_write(int fd, const void *buf, size_t n)
{
	size_t done = 0;
	ssize_t w;

	while (done < n) {
		w = pwrite(fd, (const char *)buf + done, n - done, (off_t)done);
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

/* The whole file through the kernel, on the registered descriptor. */
static int
kernel_check(const char *what, struct env *e, const struct drive *d)
{
	size_t done = 0;
	ssize_t r;

	while (done < FILE_SIZE) {
		r = pread(d->fd, (char *)e->host + done, FILE_SIZE - done,
		          (off_t)done);
		if (r < 0 && errno == EINTR) {
			continue;
		}
		if (r <= 0) {
			fprintf(stderr, "  %s: pread of %s failed\n", what,
			        d->path);
			return -1;
		}
		done += (size_t)r;
	}
	return check(what, d, e->host, 0, WORDS);
}

/* Compare a drive's part of the GPU buffer with its file. */
static int
gpu_check(const char *what, struct env *e, const struct drive *d)
{
	cuda_buf_to_host(e->host, (char *)e->gpu + d->boff, FILE_SIZE);
	return check(what, d, e->host, 0, WORDS);
}

static int
part_read_each(struct env *e)
{
	struct drive *d;
	ssize_t r;
	int err;

	cuda_buf_zero(e->gpu, e->n * FILE_SIZE);
	for (unsigned i = 0; i < e->n; i++) {
		d = &e->drives[i];
		r = opends_sync_read(d->fh, e->gpu, FILE_SIZE, 0, d->boff);
		if (r != (ssize_t)FILE_SIZE) {
			fprintf(stderr, "  each: read on drive %u: %zd (%s)\n",
			        d->id, r,
			        r < 0 ? OPENDS_ERRSTR((int)r) : "short read");
			return -1;
		}
		err = gpu_check("each", e, d);
		if (err < 0) {
			return -1;
		}
	}
	fprintf(stderr, "[1] a file read from each of %u drives ok\n", e->n);
	return 0;
}

struct reader {
	struct env *e;
	struct drive *d;
};

/* Every piece of the file twice, in an order that jumps. */
static void *
reader_thread(void *arg)
{
	struct reader *rd = arg;
	struct drive *d = rd->d;
	size_t piece;
	ssize_t r;

	cuCtxSetCurrent(rd->e->cuctx);
	for (size_t i = 0; i < 2 * PIECES; i++) {
		piece = (i * 7 + d->id) % PIECES;
		r = opends_sync_read(d->fh, rd->e->gpu, PIECE,
		                     (off_t)(piece * PIECE),
		                     d->boff + (off_t)(piece * PIECE));
		if (r != (ssize_t)PIECE) {
			fprintf(stderr, "  at once: read on drive %u: %zd\n",
			        d->id, r);
			d->failed = 1;
			break;
		}
	}
	return NULL;
}

static int
part_read_at_once(struct env *e)
{
	struct reader readers[MAX_DRIVES];
	unsigned started = 0;
	int failed = 0;
	int err;

	cuda_buf_zero(e->gpu, e->n * FILE_SIZE);
	for (unsigned i = 0; i < e->n; i++) {
		readers[i].e = e;
		readers[i].d = &e->drives[i];
		e->drives[i].failed = 0;
		err = pthread_create(&e->drives[i].thread, NULL, reader_thread,
		                     &readers[i]);
		if (err != 0) {
			failed = 1;
			break;
		}
		started++;
	}
	for (unsigned i = 0; i < started; i++) {
		pthread_join(e->drives[i].thread, NULL);
		failed |= e->drives[i].failed;
	}
	for (unsigned i = 0; i < e->n && !failed; i++) {
		err = gpu_check("at once", e, &e->drives[i]);
		failed |= err < 0;
	}
	if (failed) {
		return -1;
	}
	fprintf(stderr, "[2] reads on %u drives at once ok\n", e->n);
	return 0;
}

/* A read on a stream for each drive, all queued before the stream runs. */
static int
part_stream_read(struct env *e)
{
	const size_t first = 2 * MIB / sizeof(uint32_t);
	CUstream stream = NULL;
	opends_error_t oerr;
	struct drive *d;
	int failed = -1;
	CUresult cr;
	int err;

	cr = cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);
	if (cr != CUDA_SUCCESS) {
		fprintf(stderr, "  stream: no stream\n");
		return -1;
	}
	oerr = opends_stream_register(stream, 0);
	if (oerr.err != OPENDS_SUCCESS) {
		fprintf(stderr, "  stream: not registered\n");
		cuStreamDestroy(stream);
		return -1;
	}
	cuda_buf_zero(e->gpu, e->n * FILE_SIZE);
	for (unsigned i = 0; i < e->n; i++) {
		d = &e->drives[i];
		d->ssize = MIB;
		d->soff = (off_t)(2 * MIB);
		d->sboff = d->boff;
		d->sread = 0;
		oerr = opends_stream_read(d->fh, e->gpu, &d->ssize, &d->soff,
		                          &d->sboff, &d->sread, stream);
		if (oerr.err != OPENDS_SUCCESS) {
			fprintf(stderr, "  stream: read on drive %u: %s\n",
			        d->id, opends_op_status_error(oerr.err));
			goto out;
		}
	}
	cr = cuStreamSynchronize(stream);
	if (cr != CUDA_SUCCESS) {
		fprintf(stderr, "  stream: synchronize failed\n");
		goto out;
	}
	for (unsigned i = 0; i < e->n; i++) {
		d = &e->drives[i];
		if (d->sread != (ssize_t)MIB) {
			fprintf(stderr, "  stream: read on drive %u: %zd\n",
			        d->id, d->sread);
			goto out;
		}
		cuda_buf_to_host(e->host, (char *)e->gpu + d->boff, MIB);
		err = check("stream", d, e->host, first,
		            MIB / sizeof(uint32_t));
		if (err < 0) {
			goto out;
		}
	}
	fprintf(stderr, "[3] a stream read from each of %u drives ok\n", e->n);
	failed = 0;
out:
	opends_stream_deregister(stream);
	cuStreamDestroy(stream);
	return failed;
}

/* Reads that begin and end inside a block of the drive, one on the grid of
 * four bytes and one off it. */
static int
part_read_off_the_grid(struct env *e)
{
	const struct {
		off_t off;
		size_t len;
	} reads[] = {
	        {(off_t)(3 * MIB + 100), 64 * KIB + 36},
	        {(off_t)(5 * MIB + 101), 4099},
	};
	struct drive *d;
	ssize_t r;

	for (unsigned i = 0; i < e->n; i++) {
		d = &e->drives[i];
		for (size_t k = 0; k < sizeof(reads) / sizeof(reads[0]); k++) {
			cuda_buf_zero((char *)e->gpu + d->boff, MIB);
			r = opends_sync_read(d->fh, e->gpu, reads[k].len,
			                     reads[k].off, d->boff);
			cuda_buf_to_host(e->host, (char *)e->gpu + d->boff,
			                 reads[k].len);
			if (r != (ssize_t)reads[k].len ||
			    memcmp(e->host,
			           (const char *)d->image + reads[k].off,
			           reads[k].len)) {
				fprintf(stderr,
				        "  off the grid: %zu@%lld on drive %u: "
				        "%zd\n",
				        reads[k].len, (long long)reads[k].off,
				        d->id, r);
				return -1;
			}
		}
	}
	fprintf(stderr, "[4] reads off the block grid on %u drives ok\n", e->n);
	return 0;
}

/* Where the first megabyte of a file is on its drive. The file system is on
 * the whole namespace, so the offset is the one a raw handle takes. */
static int
first_megabyte(int fd, off_t *phys)
{
	struct fiemap *fm;
	int err;

	fm = calloc(1, sizeof(*fm) + sizeof(struct fiemap_extent));
	if (!fm) {
		return -1;
	}
	fm->fm_length = MIB;
	fm->fm_flags = FIEMAP_FLAG_SYNC;
	fm->fm_extent_count = 1;
	err = ioctl(fd, FS_IOC_FIEMAP, fm);
	if (err == 0 &&
	    (fm->fm_mapped_extents != 1 || fm->fm_extents[0].fe_logical != 0 ||
	     fm->fm_extents[0].fe_length < MIB)) {
		err = -1;
	}
	if (err == 0) {
		*phys = (off_t)fm->fm_extents[0].fe_physical;
	}
	free(fm);
	return err;
}

/* The first megabyte of each file, read from the namespace through homi's
 * character device of its drive. A raw handle bound to another drive
 * returns the blocks of that one. */
static int
part_raw_read(struct env *e, char *bdfs)
{
	opends_handle_t fh = NULL;
	opends_error_t oerr;
	char node[4096];
	unsigned n = 0;
	struct drive *d;
	char *bdf;
	off_t phys = 0;
	ssize_t r;
	int err;
	int fd;

	for (bdf = strtok(bdfs, ","); bdf && n < e->n;
	     bdf = strtok(NULL, ",")) {
		d = &e->drives[n++];
		err = first_megabyte(d->fd, &phys);
		if (err < 0) {
			fprintf(stderr, "  raw: no first extent of %s\n",
			        d->path);
			return -1;
		}
		snprintf(node, sizeof(node), "/dev/xnvme/%s", bdf);
		fd = open(node, O_RDONLY);
		if (fd < 0) {
			fprintf(stderr, "  raw: open(%s) failed\n", node);
			return -1;
		}
		oerr = opends_handle_register(&fh, fd);
		if (oerr.err != OPENDS_SUCCESS) {
			fprintf(stderr, "  raw: handle_register(%s): %s\n",
			        node, opends_op_status_error(oerr.err));
			close(fd);
			return -1;
		}
		cuda_buf_zero((char *)e->gpu + d->boff, MIB);
		r = opends_sync_read(fh, e->gpu, MIB, phys, d->boff);
		opends_handle_deregister(fh);
		close(fd);
		if (r != (ssize_t)MIB) {
			fprintf(stderr, "  raw: read through %s: %zd\n", node,
			        r);
			return -1;
		}
		cuda_buf_to_host(e->host, (char *)e->gpu + d->boff, MIB);
		err = check("raw", d, e->host, 0, MIB / sizeof(uint32_t));
		if (err < 0) {
			fprintf(stderr, "  raw: through %s\n", node);
			return -1;
		}
	}
	if (n != e->n || bdf) {
		fprintf(stderr, "  raw: not one drive for each mount\n");
		return -1;
	}
	fprintf(stderr, "[6] the blocks of each file through the raw handle "
	                "of its drive ok\n");
	return 0;
}

/* Overwrite a megabyte of each file by DMA. A write the kernel carried moves
 * the mtime and is no test of the drive the write went to. */
static int
part_write_each(struct env *e)
{
	const size_t first = MIB / sizeof(uint32_t);
	const size_t n = MIB / sizeof(uint32_t);
	struct stat before, after;
	struct drive *d;
	ssize_t w;
	int err;

	for (unsigned i = 0; i < e->n; i++) {
		d = &e->drives[i];
		fill(d->image, first, n, d->id, 1);
		cuda_buf_from_host((char *)e->gpu + d->boff + MIB,
		                   d->image + first, MIB);
		/* mtime is coarse, so the write must land in a later tick */
		usleep(20000);
		err = fstat(d->fd, &before);
		if (err < 0) {
			return -1;
		}
		w = opends_sync_write(d->fh, e->gpu, MIB, (off_t)MIB,
		                      d->boff + (off_t)MIB);
		if (w != (ssize_t)MIB) {
			fprintf(stderr, "  write: on drive %u: %zd (%s)\n",
			        d->id, w,
			        w < 0 ? OPENDS_ERRSTR((int)w) : "short write");
			return -1;
		}
		err = fstat(d->fd, &after);
		if (err < 0) {
			return -1;
		}
		if (before.st_mtim.tv_sec != after.st_mtim.tv_sec ||
		    before.st_mtim.tv_nsec != after.st_mtim.tv_nsec) {
			fprintf(stderr,
			        "  write: on drive %u took the kernel path\n",
			        d->id);
			return -1;
		}
		for (unsigned j = 0; j < e->n; j++) {
			err = kernel_check("write", e, &e->drives[j]);
			if (err < 0) {
				fprintf(stderr,
				        "  write: after the write on drive "
				        "%u\n",
				        d->id);
				return -1;
			}
		}
	}
	fprintf(stderr, "[5] a write by DMA to each of %u drives ok\n", e->n);
	return 0;
}

/* Make the file of a drive, with the data on the drive, and leave the file
 * closed. */
static int
prepare(struct drive *d, const char *mount)
{
	char dir[4096];
	int err;
	int fd;
	int n;

	snprintf(dir, sizeof(dir), "%s/opends_tests", mount);
	err = mkdir(dir, 0755);
	if (err < 0 && errno != EEXIST) {
		fprintf(stderr, "mkdir(%s) failed\n", dir);
		return -1;
	}
	n = snprintf(d->path, sizeof(d->path), "%s/multi_device_%u.bin", dir,
	             d->id);
	if (n < 0 || (size_t)n >= sizeof(d->path)) {
		fprintf(stderr, "the path under %s is too long\n", dir);
		return -1;
	}
	d->image = malloc(FILE_SIZE);
	if (!d->image) {
		return -1;
	}
	fill(d->image, 0, WORDS, d->id, 0);
	fd = open(d->path, O_RDWR | O_CREAT | O_TRUNC, 0644);
	if (fd < 0) {
		fprintf(stderr, "open(%s) failed\n", d->path);
		return -1;
	}
	err = kernel_write(fd, d->image, FILE_SIZE);
	if (err == 0) {
		err = fsync(fd);
	}
	close(fd);
	if (err < 0) {
		fprintf(stderr, "writing %s failed\n", d->path);
	}
	return err;
}

/* Two mounts of one file system would pass every part with one drive. */
static int
on_their_own_file_systems(const struct env *e)
{
	struct stat st[MAX_DRIVES];
	int err;

	for (unsigned i = 0; i < e->n; i++) {
		err = stat(e->drives[i].path, &st[i]);
		if (err < 0) {
			return -1;
		}
		for (unsigned j = 0; j < i; j++) {
			if (st[i].st_dev == st[j].st_dev) {
				fprintf(stderr,
				        "%s and %s are on one file system\n",
				        e->drives[j].path, e->drives[i].path);
				return -1;
			}
		}
	}
	return 0;
}

static int
attach(struct env *e)
{
	opends_error_t oerr;
	struct drive *d;

	for (unsigned i = 0; i < e->n; i++) {
		d = &e->drives[i];
		d->fd = open(d->path, O_RDWR | O_DIRECT);
		if (d->fd < 0) {
			fprintf(stderr, "open(%s) failed\n", d->path);
			return -1;
		}
		oerr = opends_handle_register(&d->fh, d->fd);
		if (oerr.err != OPENDS_SUCCESS) {
			fprintf(stderr, "handle_register(%s): %s\n", d->path,
			        opends_op_status_error(oerr.err));
			return -1;
		}
	}
	return 0;
}

int
main(int argc, char **argv)
{
	static struct env e;
	opends_error_t oerr;
	int failed = 1;
	char *mounts;
	char *mount;
	int err;

	mounts = argc == 2 || argc == 3 ? strdup(argv[1]) : NULL;
	for (mount = mounts ? strtok(mounts, ",") : NULL;
	     mount && e.n < MAX_DRIVES; mount = strtok(NULL, ",")) {
		e.drives[e.n].id = e.n;
		e.drives[e.n].fd = -1;
		e.drives[e.n].boff = (off_t)(e.n * FILE_SIZE);
		err = prepare(&e.drives[e.n], mount);
		e.n++;
		if (err < 0) {
			goto out_files;
		}
	}
	if (e.n < 2) {
		fprintf(stderr,
		        "usage: %s <mount>,<mount>[,<mount>...] "
		        "[<bdf>,<bdf>[,<bdf>...]]\n",
		        argv[0]);
		goto out_files;
	}
	err = on_their_own_file_systems(&e);
	if (err < 0) {
		goto out_files;
	}
	err = posix_memalign((void **)&e.host, ALIGN, FILE_SIZE);
	if (err != 0) {
		goto out_files;
	}

	fprintf(stderr, "files on %u drives (aisio backend, HOMI)\n", e.n);

	err = cuda_ctx_create(&e.cuctx);
	if (err < 0) {
		fprintf(stderr, "cuCtxCreate failed\n");
		goto out_files;
	}
	oerr = opends_driver_open();
	if (oerr.err != OPENDS_SUCCESS) {
		fprintf(stderr,
		        "driver_open: %s (is the homi stack running?)\n",
		        opends_op_status_error(oerr.err));
		goto out_ctx;
	}
	e.gpu = cuda_register_acquire(e.n * FILE_SIZE);
	if (!e.gpu) {
		goto out_driver;
	}
	err = attach(&e);
	if (err == 0) {
		err = part_read_each(&e);
	}
	if (err == 0) {
		err = part_read_at_once(&e);
	}
	if (err == 0) {
		err = part_stream_read(&e);
	}
	if (err == 0) {
		err = part_read_off_the_grid(&e);
	}
	/* no write before the reads say that each file is on its drive */
	if (err == 0) {
		err = part_write_each(&e);
	}
	if (err == 0 && argc == 3) {
		err = part_raw_read(&e, argv[2]);
	}
	failed = err != 0;

	for (unsigned i = 0; i < e.n; i++) {
		if (e.drives[i].fh) {
			opends_handle_deregister(e.drives[i].fh);
		}
		if (e.drives[i].fd >= 0) {
			close(e.drives[i].fd);
		}
	}
	cuda_register_release(e.gpu);
out_driver:
	opends_driver_close();
out_ctx:
	cuCtxDestroy(e.cuctx);
out_files:
	for (unsigned i = 0; i < e.n; i++) {
		if (e.drives[i].path[0]) {
			unlink(e.drives[i].path);
		}
		free(e.drives[i].image);
	}
	free(e.host);
	free(mounts);
	fprintf(stderr, failed ? "failed\n" : "all ok\n");
	return failed;
}
