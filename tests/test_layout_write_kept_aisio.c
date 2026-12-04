/* SPDX-License-Identifier: BSD-3-Clause */
/* Copyright (c) Samsung Electronics Co., Ltd. All rights reserved. */

/*
 * Write test for the aisio backend under a layout lease with kept commits, on
 * a live HOMI/qublk stack. Run it with OPENDS_AISIO_LAYOUT_LEASE=1,
 * OPENDS_AISIO_LAYOUT_COMMIT_EVERY=0 and OPENDS_AISIO_LAYOUT_AHEAD_MB=4.
 *
 * A write of whole blocks to blocks the file does not have is written by DMA
 * and its commit is kept. Until the commit the file is as before for the
 * kernel: it has not grown. The commit is made before a read through the
 * driver, before the lease is given up for a write through the kernel, and
 * at the deregistration. The blocks come 4 MiB at a time, so the writes cross
 * from one piece into the next.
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
#define WRITE_SIZE (1 * MIB)
#define APPENDS 10
#define IMAGE_SIZE (16 * MIB)

struct env {
	struct aisio_homi a;
	void *gpu;            /* WRITE_SIZE */
	unsigned char *host;  /* IMAGE_SIZE */
	unsigned char *image; /* what the file holds once all is committed */
	off_t written;        /* end of the writes through the driver */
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

static off_t
size_of(int fd)
{
	struct stat st;
	int err;

	err = fstat(fd, &st);
	return err < 0 ? -1 : st.st_size;
}

/* Compare the first n bytes of the file, read through the kernel, with the
 * image. */
static int
file_check(const char *what, int fd, struct env *e, size_t n)
{
	size_t done = 0;
	ssize_t r;

	while (done < n) {
		r = pread(fd, e->host + done, n - done, (off_t)done);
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
		        "  %s: the file differs from what was written "
		        "(%zu of %zu bytes read)\n",
		        what, done, n);
		return -1;
	}
	return 0;
}

/* Write WRITE_SIZE bytes of a new pattern at off through OpenDS, by DMA: the
 * lease stays and the file does not grow. */
static int
write_kept(const char *what, struct env *e, unsigned seed, off_t off,
           off_t size_before)
{
	ssize_t w;

	fill(e->image + off, WRITE_SIZE, seed);
	cuda_buf_from_host(e->gpu, e->image + off, WRITE_SIZE);
	w = opends_sync_write(e->a.fh, e->gpu, WRITE_SIZE, off, 0);
	if (w != (ssize_t)WRITE_SIZE) {
		fprintf(stderr, "  %s: write at %lld: %zd (%s)\n", what,
		        (long long)off, w,
		        w < 0 ? OPENDS_ERRSTR((int)w) : "short write");
		return -1;
	}
	if (!lease_listed(e->a.fd)) {
		fprintf(stderr, "  %s: the write at %lld broke the lease\n",
		        what, (long long)off);
		return -1;
	}
	if (size_of(e->a.fd) != size_before) {
		fprintf(stderr,
		        "  %s: size %lld after the write at %lld, want %lld: "
		        "the commit was not kept\n",
		        what, (long long)size_of(e->a.fd), (long long)off,
		        (long long)size_before);
		return -1;
	}
	if (off + (off_t)WRITE_SIZE > e->written) {
		e->written = off + (off_t)WRITE_SIZE;
	}
	return 0;
}

/* Read WRITE_SIZE bytes at off back through OpenDS and compare. */
static int
read_check(const char *what, struct env *e, off_t off)
{
	ssize_t r;

	cuda_buf_zero(e->gpu, WRITE_SIZE);
	r = opends_sync_read(e->a.fh, e->gpu, WRITE_SIZE, off, 0);
	cuda_buf_to_host(e->host, e->gpu, WRITE_SIZE);
	if (r != (ssize_t)WRITE_SIZE ||
	    memcmp(e->host, e->image + off, WRITE_SIZE)) {
		fprintf(stderr, "  %s: read back at %lld through OpenDS: %zd\n",
		        what, (long long)off, r);
		return -1;
	}
	return 0;
}

/* Ten writes, one behind the other, cross two pieces of blocks asked for
 * ahead. The file stays empty for the kernel until the first read through
 * the driver, which finds every write. */
static int
part_kept_until_a_read(struct env *e)
{
	int err = 0;

	for (int i = 0; i < APPENDS && err == 0; i++) {
		err = write_kept("kept", e, 1 + (unsigned)i,
		                 (off_t)i * (off_t)WRITE_SIZE, 0);
	}
	for (int i = 0; i < APPENDS && err == 0; i++) {
		err = read_check("kept", e, (off_t)i * (off_t)WRITE_SIZE);
	}
	if (err == 0 && size_of(e->a.fd) != e->written) {
		fprintf(stderr,
		        "  kept: size %lld after the reads, want %lld\n",
		        (long long)size_of(e->a.fd), (long long)e->written);
		err = -1;
	}
	if (err == 0) {
		err = file_check("kept", e->a.fd, e, (size_t)e->written);
	}
	if (err == 0 && !lease_listed(e->a.fd)) {
		fprintf(stderr,
		        "  kept: the commit at the read cost the lease\n");
		err = -1;
	}
	if (err == 0) {
		fprintf(stderr, "[1] kept commits are made before a read ok\n");
	}
	return err;
}

/* A second write over blocks whose commit is still kept. */
static int
part_rewrite(struct env *e)
{
	off_t off = e->written;
	off_t size = size_of(e->a.fd);
	int err;

	err = write_kept("rewrite", e, 40, off, size);
	if (err == 0) {
		err = write_kept("rewrite", e, 41, off, size);
	}
	if (err == 0) {
		err = read_check("rewrite", e, off);
	}
	if (err == 0) {
		fprintf(stderr, "[2] a write over kept blocks is found ok\n");
	}
	return err;
}

/* A write through the kernel breaks the lease. The kept commit is made
 * before the lease is given up, so the write lands behind a file that holds
 * the kept write. */
static int
part_kernel_write(struct env *e)
{
	off_t kept_at = e->written;
	off_t size = size_of(e->a.fd);
	off_t off;
	ssize_t w;
	int err;

	err = write_kept("kernel write", e, 50, kept_at, size);
	if (err < 0) {
		return err;
	}
	off = e->written;
	fill(e->image + off, BLOCK, 51);
	memcpy(e->host, e->image + off, BLOCK);
	w = pwrite(e->a.fd, e->host, BLOCK, off);
	if (w != BLOCK) {
		fprintf(stderr, "  kernel write: pwrite: %zd\n", w);
		return -1;
	}
	e->written = off + BLOCK;
	if (lease_listed(e->a.fd)) {
		fprintf(stderr, "  kernel write: the lease was not broken\n");
		return -1;
	}
	if (size_of(e->a.fd) != e->written) {
		fprintf(stderr, "  kernel write: size %lld, want %lld\n",
		        (long long)size_of(e->a.fd), (long long)e->written);
		return -1;
	}
	err = file_check("kernel write", e->a.fd, e, (size_t)e->written);
	if (err == 0) {
		err = read_check("kernel write", e, kept_at);
	}
	if (err == 0 && !lease_listed(e->a.fd)) {
		fprintf(stderr, "  kernel write: no lease after a read\n");
		err = -1;
	}
	if (err == 0) {
		fprintf(stderr, "[3] kept commits are made before the lease is "
		                "given up ok\n");
	}
	return err;
}

/* A commit that is kept at the deregistration is made there. */
static int
part_deregister(struct env *e, const char *path)
{
	off_t off = e->written;
	off_t size = size_of(e->a.fd);
	struct stat st;
	int err, fd;

	err = write_kept("deregister", e, 60, off, size);
	opends_free(e->gpu);
	aisio_homi_teardown(&e->a);
	if (err < 0) {
		return err;
	}

	fd = open(path, O_RDONLY);
	if (fd < 0) {
		fprintf(stderr, "  deregister: open: %s\n", strerror(errno));
		return -1;
	}
	err = fstat(fd, &st);
	if (err < 0 || st.st_size != e->written) {
		fprintf(stderr, "  deregister: size %lld, want %lld\n",
		        err < 0 ? -1LL : (long long)st.st_size,
		        (long long)e->written);
		err = -1;
	}
	if (err == 0) {
		err = file_check("deregister", fd, e, (size_t)e->written);
	}
	if (err == 0) {
		fprintf(stderr,
		        "    %lld bytes of blocks behind the end stay with the "
		        "file\n",
		        (long long)st.st_blocks * 512 - (long long)st.st_size);
		fprintf(stderr, "[4] kept commits are made at the "
		                "deregistration ok\n");
	}
	close(fd);
	return err;
}

int
main(int argc, char **argv)
{
	const char *layout = getenv("OPENDS_AISIO_LAYOUT_LEASE");
	const char *every = getenv("OPENDS_AISIO_LAYOUT_COMMIT_EVERY");
	struct env e = {0};
	int failed = 0;
	int err, fd;

	if (argc != 2) {
		fprintf(stderr, "usage: %s <file-on-mount>\n", argv[0]);
		return 1;
	}
	if (!layout || layout[0] != '1' || !every || strcmp(every, "0")) {
		fprintf(stderr, "set OPENDS_AISIO_LAYOUT_LEASE=1 and "
		                "OPENDS_AISIO_LAYOUT_COMMIT_EVERY=0\n");
		return 1;
	}
	e.image = calloc(1, IMAGE_SIZE);
	err = posix_memalign((void **)&e.host, BLOCK, IMAGE_SIZE);
	fd = open(argv[1], O_RDWR | O_CREAT | O_TRUNC, 0644);
	if (err != 0 || !e.image || fd < 0 || fsync(fd) < 0) {
		fprintf(stderr, "preparing %s failed\n", argv[1]);
		return 1;
	}
	close(fd);

	fprintf(stderr, "layout write tests with kept commits (aisio backend, "
	                "HOMI)\n");

	err = aisio_homi_setup_flags(argv[1], O_RDWR | O_DIRECT, &e.a);
	if (err < 0) {
		return 1;
	}
	e.gpu = opends_alloc(WRITE_SIZE);
	if (!e.gpu) {
		fprintf(stderr, "allocation failed\n");
		aisio_homi_teardown(&e.a);
		return 1;
	}
	failed += part_kept_until_a_read(&e) != 0;
	failed += part_rewrite(&e) != 0;
	failed += part_kernel_write(&e) != 0;
	failed += part_deregister(&e, argv[1]) != 0;

	free(e.image);
	free(e.host);
	if (failed) {
		fprintf(stderr, "%d test(s) failed\n", failed);
	} else {
		fprintf(stderr, "all ok\n");
	}
	return failed ? 1 : 0;
}
