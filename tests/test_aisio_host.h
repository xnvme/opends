/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * test_aisio_host.h - Setup for aisio tests of a driver with no GPU workers
 * (OPENDS_AISIO_WORKERS_PER_DRIVE='gpu0=0,cpu0=N') against a live HOMI stack.
 *
 * Such a driver needs no accelerator, so the process has no CUDA context and
 * nothing here includes a CUDA header. The harness is the one of
 * test_aisio_homi.h.
 */
#ifndef TEST_AISIO_HOST_H_
#define TEST_AISIO_HOST_H_

#include "opends.h"

#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

struct aisio_host {
	int fd;
	opends_handle_t fh;
};

/* Open the driver, open path with flags (O_DIRECT among them) and register
 * it. Returns 0, or -1 after a message, with nothing left to tear down. */
static inline int
aisio_host_setup(const char *path, int flags, struct aisio_host *out)
{
	opends_error_t err;

	out->fd = -1;
	out->fh = NULL;

	err = opends_driver_open();
	if (err.err != OPENDS_SUCCESS) {
		fprintf(stderr,
		        "driver_open: %s (is the homi stack running?)\n",
		        opends_op_status_error(err.err));
		return -1;
	}
	out->fd = open(path, flags, 0644);
	if (out->fd < 0) {
		fprintf(stderr, "open(%s) failed\n", path);
		opends_driver_close();
		return -1;
	}
	err = opends_handle_register(&out->fh, out->fd);
	if (err.err != OPENDS_SUCCESS) {
		fprintf(stderr, "handle_register: %s\n",
		        opends_op_status_error(err.err));
		close(out->fd);
		opends_driver_close();
		return -1;
	}
	return 0;
}

static inline void
aisio_host_teardown(struct aisio_host *a)
{
	opends_handle_deregister(a->fh);
	opends_driver_close();
	close(a->fd);
}

#endif /* TEST_AISIO_HOST_H_ */
