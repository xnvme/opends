/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * test_sync_write_host_aisio.c - the write tests on a driver with no GPU
 * workers: every buffer is CPU memory, and the process has no CUDA context.
 */
#define _GNU_SOURCE

#include "test_aisio_host.h"
#include "test_host_common.h"
#include "test_write_homi.h"

#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

static ssize_t
sync_submit_write(struct write_homi_env *e, void *buf, size_t size, off_t foff)
{
	return opends_sync_write(e->fh, buf, size, foff, 0);
}

int
main(int argc, char **argv)
{
	struct write_homi_env env = {
	        .stream = NULL,
	        .submit_write = sync_submit_write,
	        .mode_label = "sync/host",
	        .buf_acquire = host_alloc_acquire,
	        .buf_from_host = host_buf_from_host,
	        .buf_to_host = host_buf_to_host,
	        .buf_zero = host_buf_zero,
	};
	struct aisio_host a;
	const char *path;
	int failed = 0;
	int err;

	if (argc != 2) {
		fprintf(stderr, "usage: %s <scratch-file-on-mount>\n", argv[0]);
		return 1;
	}
	path = argv[1];

	err = aisio_host_setup(path, O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, &a);
	if (err < 0) {
		return 1;
	}

	fprintf(stderr,
	        "opends_sync_write tests (aisio backend, no GPU workers)\n");

	if (host_mem_available() <= 0) {
		fprintf(stderr, "this test needs CPU memory\n");
		failed++;
	} else {
		env.fh = a.fh;
		env.fd = a.fd;
		failed += run_write_homi_tests(&env);
	}

	aisio_host_teardown(&a);
	unlink(path);
	if (failed) {
		fprintf(stderr, "%d test(s) failed\n", failed);
	} else {
		fprintf(stderr, "all ok\n");
	}
	return failed ? 1 : 0;
}
