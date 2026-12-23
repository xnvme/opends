/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * test_host_common.h - test_env callbacks for a buffer in CPU memory
 * (opends_mem_alloc with OPENDS_MEM_CPU), and the checks the tests of CPU
 * memory share. Nothing here needs an accelerator.
 *
 * The aisio backend serves CPU memory only when
 * OPENDS_AISIO_WORKERS_PER_DRIVE gives cpu0 workers, so host_mem_available
 * lets a test skip the mode instead of failing.
 */
#ifndef OPENDS_TEST_HOST_COMMON_H
#define OPENDS_TEST_HOST_COMMON_H

#include "opends.h"
#include "read_pattern.h"

#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

static inline void *
host_buf_to_host(void *dst, const void *src, size_t n)
{
	return memcpy(dst, src, n);
}

static inline void
host_buf_from_host(void *dst, const void *src, size_t n)
{
	memcpy(dst, src, n);
}

static inline void
host_buf_zero(void *buf, size_t n)
{
	memset(buf, 0, n);
}

static inline void *
host_alloc_acquire(size_t size)
{
	void *buf = NULL;
	opends_error_t err = opends_mem_alloc(size, OPENDS_MEM_CPU, 0, &buf);

	if (err.err != OPENDS_SUCCESS) {
		fprintf(stderr, "  opends_mem_alloc(cpu, %zu): %s\n", size,
		        opends_op_status_error(err.err));
		return NULL;
	}
	return buf;
}

static inline void
host_alloc_release(void *buf)
{
	opends_free(buf);
}

/* 1 when the driver serves CPU memory, 0 when it does not (a message says
 * so), -1 when an allocation in CPU memory fails for another reason. */
static inline int
host_mem_available(void)
{
	void *buf = NULL;
	opends_error_t err = opends_mem_alloc(4096, OPENDS_MEM_CPU, 0, &buf);

	if (err.err == OPENDS_MEMORY_TYPE_INVALID) {
		fprintf(stderr, "CPU memory not configured "
		                "(OPENDS_AISIO_WORKERS_PER_DRIVE), "
		                "skipping host mode\n");
		return 0;
	}
	if (err.err != OPENDS_SUCCESS) {
		fprintf(stderr, "opends_mem_alloc(cpu): %s\n",
		        opends_op_status_error(err.err));
		return -1;
	}
	opends_free(buf);
	return 1;
}

/* Read the first page of the pattern file into a hugepage of the caller's
 * own, registered as CPU memory. A drive takes a hugepage both behind an
 * IOMMU and on uio_pci_generic. Returns the failure count. */
static inline int
host_registered_read(opends_handle_t fh)
{
	size_t len = 2u << 20;
	char expected[PAGE];
	opends_error_t err;
	int failed = 0;
	char *buf;
	ssize_t n;

	buf = mmap(NULL, len, PROT_READ | PROT_WRITE,
	           MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
	if (buf == MAP_FAILED) {
		fprintf(stderr,
		        "no free hugepage, skipping the registered host "
		        "buffer\n");
		return 0;
	}
	memset(buf, 0, len);
	err = opends_buf_register(buf, len, 0);
	if (err.err != OPENDS_SUCCESS) {
		fprintf(stderr, "FAIL: buf_register of a hugepage: %s\n",
		        opends_op_status_error(err.err));
		munmap(buf, len);
		return 1;
	}

	n = opends_sync_read(fh, buf, PAGE, 0, 0);
	pattern_expected(expected, 0, PAGE);
	if (n != PAGE || memcmp(buf, expected, PAGE) != 0) {
		fprintf(stderr,
		        "FAIL: read into a registered host buffer returned "
		        "%zd\n",
		        n);
		failed = 1;
	} else {
		fprintf(stderr, "PASS: read into a registered host buffer\n");
	}

	err = opends_buf_deregister(buf);
	if (err.err != OPENDS_SUCCESS) {
		fprintf(stderr, "FAIL: buf_deregister of a hugepage: %s\n",
		        opends_op_status_error(err.err));
		failed = 1;
	}
	munmap(buf, len);
	return failed;
}

/* Both stream calls have to refuse a buffer in CPU memory at the call. The
 * arguments are static, since a call that is not refused reads them later.
 * Returns the failure count. */
static inline int
host_stream_refused(opends_handle_t fh, opends_stream_t stream)
{
	static size_t size = PAGE;
	static off_t file_offset;
	static off_t buf_offset;
	static ssize_t bytes;
	opends_error_t err;
	int failed = 0;
	void *buf;

	buf = host_alloc_acquire(PAGE);
	if (!buf) {
		return 1;
	}
	err = opends_stream_read(fh, buf, &size, &file_offset, &buf_offset,
	                         &bytes, stream);
	if (err.err != OPENDS_MEMORY_TYPE_INVALID) {
		fprintf(stderr, "FAIL: stream read into a CPU buffer: %s\n",
		        opends_op_status_error(err.err));
		failed++;
	}
	err = opends_stream_write(fh, buf, &size, &file_offset, &buf_offset,
	                          &bytes, stream);
	if (err.err != OPENDS_MEMORY_TYPE_INVALID) {
		fprintf(stderr, "FAIL: stream write from a CPU buffer: %s\n",
		        opends_op_status_error(err.err));
		failed++;
	}
	if (failed) {
		/* a call that went through holds the buffer */
		return failed;
	}
	fprintf(stderr, "PASS: stream read and write refuse a CPU buffer\n");
	host_alloc_release(buf);
	return 0;
}

#endif /* OPENDS_TEST_HOST_COMMON_H */
