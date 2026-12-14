/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * test_sync_read_host_aisio.c - the sync read tests on a driver with no GPU
 * workers: every buffer is CPU memory, and the process has no CUDA context.
 */
#define _GNU_SOURCE

#include "test_aisio_host.h"
#include "test_host_common.h"
#include "test_sync_read.h"

#include <fcntl.h>
#include <stdio.h>

/* What such a driver refuses: GPU memory, and the stream calls. */
static int
test_gpu_refused(opends_handle_t fh)
{
	opends_error_t err;
	void *buf = NULL;
	int failed = 0;

	err = opends_mem_alloc(PAGE, OPENDS_MEM_GPU, 0, &buf);
	if (err.err != OPENDS_MEMORY_TYPE_INVALID) {
		fprintf(stderr, "FAIL: alloc of GPU memory: %s\n",
		        opends_op_status_error(err.err));
		failed++;
	}
	err = opends_stream_register(NULL, 0);
	if (err.err != OPENDS_IO_NOT_SUPPORTED) {
		fprintf(stderr, "FAIL: stream register: %s\n",
		        opends_op_status_error(err.err));
		failed++;
	}
	if (!failed) {
		fprintf(stderr,
		        "PASS: GPU memory and stream register refused\n");
	}
	return failed + host_stream_refused(fh, NULL);
}

int
main(int argc, char **argv)
{
	struct test_env env = {
	        .buf_to_host = host_buf_to_host,
	        .buf_zero = host_buf_zero,
	        .buf_acquire = host_alloc_acquire,
	        .buf_release = host_alloc_release,
	        .mode_label = "host",
	};
	struct aisio_host a;
	int failed = 0;
	int err;

	if (argc != 2) {
		fprintf(stderr, "usage: %s <pattern-file-on-mount>\n", argv[0]);
		return 1;
	}

	err = aisio_host_setup(argv[1], O_RDONLY | O_DIRECT, &a);
	if (err < 0) {
		return 1;
	}

	fprintf(stderr,
	        "opends_sync_read tests (aisio backend, no GPU workers)\n");

	if (host_mem_available() <= 0) {
		fprintf(stderr, "this test needs CPU memory\n");
		failed++;
	} else {
		env.fh = a.fh;
		failed += run_sync_read_tests(&env);
		failed += host_registered_read(a.fh);
		failed += test_gpu_refused(a.fh);
	}

	aisio_host_teardown(&a);
	if (failed) {
		fprintf(stderr, "%d test(s) failed\n", failed);
	} else {
		fprintf(stderr, "all ok\n");
	}
	return failed ? 1 : 0;
}
