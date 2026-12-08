/* SPDX-License-Identifier: BSD-3-Clause */
/* Copyright (c) Samsung Electronics Co., Ltd. All rights reserved. */

/*
 * Write test for the aisio backend under a layout lease, on a live HOMI/qublk
 * stack. Run it with OPENDS_AISIO_LAYOUT_LEASE=1.
 *
 * Under a layout lease a write of whole file system blocks goes GPU to NVMe by
 * DMA also where the file has no data blocks: the file system gives the
 * blocks, the driver writes them and commits them, and the lease stays. A
 * write that the kernel has to carry breaks the lease, and the next read takes
 * it again. The kernel lists the lease of the registered descriptor in
 * /proc/self/fdinfo, which is how the parts tell the two apart.
 *
 * The file is empty when it is registered, with 256 KiB of preallocated
 * blocks at 8 MiB.
 */

#define _GNU_SOURCE

#include "opends.h"
#include "test_aisio_homi.h"
#include "test_cuda_common.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define KIB ((size_t)1024)
#define MIB (1024 * KIB)
#define BLOCK 4096
#define PIECE (64 * KIB)
#define FIRST_SIZE (1 * MIB)
#define HOLE_OFF (2 * MIB)
#define GAP_OFF (4 * MIB)
#define PREALLOC_OFF (8 * MIB)
#define PREALLOC_SIZE (256 * KIB)
#define IMAGE_SIZE (16 * MIB)

struct env {
	struct aisio_homi a;
	void *gpu;            /* FIRST_SIZE */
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

/* Whether the kernel lists a lease on the open file of fd. */
static bool
lease_listed(int fd)
{
	char path[64], line[256];
	bool listed = false;
	FILE *f;

	snprintf(path, sizeof(path), "/proc/self/fdinfo/%d", fd);
	f = fopen(path, "re");
	if (!f) {
		return false;
	}
	while (!listed && fgets(line, sizeof(line), f)) {
		listed = !strncmp(line, "lock:", 5) && strstr(line, " LEASE ");
	}
	fclose(f);
	return listed;
}

/* Compare the whole file, read through the kernel, with the image. */
static int
file_check(const char *what, struct env *e)
{
	size_t n = (size_t)e->size;
	size_t want = (n + BLOCK - 1) & ~(size_t)(BLOCK - 1);
	size_t done = 0;
	ssize_t r;

	while (done < n) {
		r = pread(e->a.fd, e->host + done, want - done, (off_t)done);
		if (r < 0 && errno == EINTR) {
			continue;
		}
		if (r <= 0) {
			break;
		}
		done += (size_t)r;
	}
	if (done != n || memcmp(e->host, e->image, n)) {
		fprintf(stderr,
		        "  %s: the file differs from what was written\n", what);
		return -1;
	}
	return 0;
}

/* Read a range back through OpenDS and compare it with the image. The read
 * takes the lease again when a write through the kernel broke it. */
static int
read_check(const char *what, struct env *e, size_t n, off_t off)
{
	ssize_t r;

	cuda_buf_zero(e->gpu, n);
	r = opends_sync_read(e->a.fh, e->gpu, n, off, 0);
	cuda_buf_to_host(e->host, e->gpu, n);
	if (r != (ssize_t)n || memcmp(e->host, e->image + off, n)) {
		fprintf(stderr, "  %s: read back through OpenDS: %zd\n", what,
		        r);
		return -1;
	}
	if (!lease_listed(e->a.fd)) {
		fprintf(stderr, "  %s: no lease after a read\n", what);
		return -1;
	}
	return 0;
}

/* Write n bytes of a new pattern at off through OpenDS and check the path it
 * took, the size it left and the bytes of the file. */
static int
write_check(const char *what, struct env *e, unsigned seed, size_t n, off_t off,
            bool keeps_lease)
{
	struct stat st;
	bool listed;
	ssize_t w;
	int err;

	fill(e->image + off, n, seed);
	cuda_buf_from_host(e->gpu, e->image + off, n);
	if (off + (off_t)n > e->size) {
		e->size = off + (off_t)n;
	}
	if (!lease_listed(e->a.fd)) {
		fprintf(stderr, "  %s: no lease before the write\n", what);
		return -1;
	}
	w = opends_sync_write(e->a.fh, e->gpu, n, off, 0);
	listed = lease_listed(e->a.fd);
	if (w != (ssize_t)n) {
		fprintf(stderr, "  %s: write %zu@%lld: %zd (%s)\n", what, n,
		        (long long)off, w,
		        w < 0 ? OPENDS_ERRSTR((int)w) : "short write");
		return -1;
	}
	if (listed != keeps_lease) {
		fprintf(stderr, "  %s: the write %s the lease\n", what,
		        listed ? "kept" : "broke");
		return -1;
	}
	err = fstat(e->a.fd, &st);
	if (err < 0 || st.st_size != e->size) {
		fprintf(stderr, "  %s: size %lld after the write, want %lld\n",
		        what, err < 0 ? -1LL : (long long)st.st_size,
		        (long long)e->size);
		return -1;
	}
	return file_check(what, e);
}

/* Whole blocks where the file has none: at its end, past a gap, in a hole and
 * in preallocated blocks. The lease stays through all of them, and the reads
 * that follow find the blocks as data. */
static int
part_new_blocks(struct env *e)
{
	int err;

	err = write_check("append", e, 1, FIRST_SIZE, 0, true);
	if (err == 0) {
		err = read_check("append", e, FIRST_SIZE, 0);
	}
	if (err == 0) {
		err = write_check("past a gap", e, 2, PIECE, GAP_OFF, true);
	}
	if (err == 0) {
		err = write_check("hole", e, 3, PIECE, HOLE_OFF, true);
	}
	if (err == 0) {
		/* the hole on both sides reads as zeros */
		err = read_check("hole", e, 3 * PIECE, HOLE_OFF - PIECE);
	}
	if (err == 0) {
		err = write_check("preallocated", e, 4, PIECE, PREALLOC_OFF,
		                  true);
	}
	if (err == 0) {
		err = read_check("preallocated", e, PIECE, PREALLOC_OFF);
	}
	if (err == 0) {
		fprintf(stderr, "[1] writes to new blocks keep the lease ok\n");
	}
	return err;
}

/* Blocks that hold data need no call to the file system. */
static int
part_in_place(struct env *e)
{
	int err;

	err = write_check("in place", e, 5, PIECE, 4 * PIECE, true);
	if (err == 0) {
		err = read_check("in place", e, 3 * PIECE, 3 * PIECE);
	}
	if (err == 0) {
		fprintf(stderr, "[2] a write in place keeps the lease ok\n");
	}
	return err;
}

/* What the kernel still has to carry: new blocks that the write does not fill
 * to their end, and whole blocks behind a file that ends inside a block. Each
 * breaks the lease, and the next read takes it again. */
static int
part_kernel(struct env *e)
{
	off_t end = e->size;
	int err;

	err = write_check("part of a block", e, 6, PIECE + 512, end, false);
	if (err == 0) {
		err = read_check("part of a block", e, PIECE + 512, end);
	}
	if (err == 0) {
		err = write_check("behind an end inside a block", e, 7, PIECE,
		                  end + 4 * (off_t)PIECE, false);
	}
	if (err == 0) {
		err = read_check("behind an end inside a block", e, PIECE,
		                 end + 4 * (off_t)PIECE);
	}
	if (err == 0) {
		fprintf(stderr, "[3] writes the kernel carries break the lease "
		                "ok\n");
	}
	return err;
}

/* Leave the file empty, with preallocated blocks past its end, and closed. */
static int
prepare(const char *path)
{
	int fd, err;

	fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
	if (fd < 0) {
		return -1;
	}
	err = fallocate(fd, FALLOC_FL_KEEP_SIZE, PREALLOC_OFF, PREALLOC_SIZE);
	if (err == 0) {
		err = fsync(fd);
	}
	close(fd);
	return err;
}

int
main(int argc, char **argv)
{
	const char *layout = getenv("OPENDS_AISIO_LAYOUT_LEASE");
	struct env e = {0};
	int failed = 0;
	int err;

	if (argc != 2) {
		fprintf(stderr, "usage: %s <file-on-mount>\n", argv[0]);
		return 1;
	}
	if (!layout || !layout[0] || layout[0] == '0') {
		fprintf(stderr, "set OPENDS_AISIO_LAYOUT_LEASE=1\n");
		return 1;
	}
	e.image = calloc(1, IMAGE_SIZE);
	err = posix_memalign((void **)&e.host, BLOCK, IMAGE_SIZE);
	if (err == 0 && e.image) {
		err = prepare(argv[1]);
	}
	if (err != 0 || !e.image) {
		fprintf(stderr, "preparing %s failed\n", argv[1]);
		return 1;
	}

	fprintf(stderr, "layout write tests (aisio backend, HOMI)\n");

	err = aisio_homi_setup_flags(argv[1], O_RDWR | O_DIRECT, &e.a);
	if (err < 0) {
		return 1;
	}
	e.gpu = opends_alloc(FIRST_SIZE);
	if (!e.gpu) {
		fprintf(stderr, "allocation failed\n");
		aisio_homi_teardown(&e.a);
		return 1;
	}
	failed += part_new_blocks(&e) != 0;
	failed += part_in_place(&e) != 0;
	failed += part_kernel(&e) != 0;
	opends_free(e.gpu);
	aisio_homi_teardown(&e.a);

	free(e.image);
	free(e.host);
	if (failed) {
		fprintf(stderr, "%d test(s) failed\n", failed);
	} else {
		fprintf(stderr, "all ok\n");
	}
	return failed ? 1 : 0;
}
