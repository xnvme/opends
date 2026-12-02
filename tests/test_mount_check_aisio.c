// SPDX-License-Identifier: BSD-3-Clause
/*
 * test_mount_check_aisio.c - The driver refuses a mount that is not on its
 * drive.
 *
 * Run with the homi stack up and OPENDS_HOMI_MNT at a file system on another
 * device than the group's (tasks/steps/foreign_mount.sh). The driver would
 * read and write the drive at the offsets of that file system, so the open
 * must fail.
 */
#include "opends.h"
#include "test_cuda_common.h"

#include <cuda.h>

#include <stdio.h>

int
main(void)
{
	CUcontext cuctx;
	opends_error_t err;
	int rc;

	rc = cuda_ctx_create(&cuctx);
	if (rc < 0) {
		fprintf(stderr, "cuCtxCreate failed\n");
		return 1;
	}

	err = opends_driver_open();
	if (err.err == OPENDS_SUCCESS) {
		fprintf(stderr, "FAIL: the driver opened on a foreign mount\n");
		opends_driver_close();
		rc = 1;
	} else if (err.err != OPENDS_FS_SETUP_ERROR) {
		fprintf(stderr, "FAIL: driver_open: %s, expected %s\n",
		        opends_op_status_error(err.err),
		        opends_op_status_error(OPENDS_FS_SETUP_ERROR));
		rc = 1;
	} else {
		printf("PASS: a foreign mount is refused\n");
	}

	cuCtxDestroy(cuctx);
	return rc;
}
