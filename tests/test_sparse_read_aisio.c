/* SPDX-License-Identifier: BSD-3-Clause */
#define _GNU_SOURCE

#include "test_aisio_homi.h"
#include "test_cuda_common.h"

#include <cuda.h>

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MIB ((size_t)1024 * 1024)
#define STUCK_MS 20000

/* The file tasks/test.yaml prepares: 1 MiB of data, a hole of 1 MiB, 1 MiB of
 * data, and a hole of 2 MiB up to the end. */
static const struct {
	const char *label;
	off_t off;
	size_t size;
} cases[] = {
        {"data", 0, MIB},
        {"hole", MIB, MIB},
        {"data into hole", MIB / 2, MIB},
        {"hole into data", MIB + MIB / 2, MIB},
        {"inside a hole, off an LBA", MIB + 100, 5000},
        {"data into the hole at the end", 2 * MIB + MIB / 2, MIB},
        {"hole at the end", 4 * MIB, MIB},
        {"whole file", 0, 5 * MIB},
};

static int
stream_read(opends_handle_t fh, void *gpu, CUstream stream, off_t off,
            size_t size, ssize_t *bytes_read)
{
	off_t boff = 0;
	opends_error_t err;

	*bytes_read = 0;
	err = opends_stream_read(fh, gpu, &size, &off, &boff, bytes_read,
	                         stream);
	if (err.err != OPENDS_SUCCESS) {
		return -1;
	}
	return cuStreamSynchronize(stream) == CUDA_SUCCESS ? 0 : -1;
}

/* A stream read has no fill for a hole: it fails, also when extents come
 * before the hole, and the stream reads data afterwards. */
static int
stream_read_of_hole(struct aisio_homi *a, void *gpu, const unsigned char *want,
                    unsigned char *got)
{
	static const off_t holes[] = {MIB, MIB / 2};
	CUstream stream = NULL;
	ssize_t bytes_read;
	int failed = 1;
	int err;

	if (cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
	    opends_stream_register(stream, 0).err != OPENDS_SUCCESS) {
		fprintf(stderr, "[stream] no stream\n");
		return 1;
	}
	for (size_t i = 0; i < sizeof(holes) / sizeof(holes[0]); i++) {
		err = stream_read(a->fh, gpu, stream, holes[i], MIB,
		                  &bytes_read);
		if (err != 0 || bytes_read != -(ssize_t)OPENDS_INVALID_VALUE) {
			fprintf(stderr,
			        "[stream] read at %lld: %zd, expected %zd\n",
			        (long long)holes[i], bytes_read,
			        -(ssize_t)OPENDS_INVALID_VALUE);
			goto out;
		}
	}
	err = stream_read(a->fh, gpu, stream, 0, MIB, &bytes_read);
	cuda_buf_to_host(got, gpu, MIB);
	if (err != 0 || bytes_read != (ssize_t)MIB || memcmp(got, want, MIB)) {
		fprintf(stderr, "[stream] read of data after a hole: %zd\n",
		        bytes_read);
		goto out;
	}
	fprintf(stderr, "[stream] read of a hole refused ok\n");
	failed = 0;
out:
	opends_stream_deregister(stream);
	cuStreamDestroy(stream);
	return failed;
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

/* A read with a hole is on the drive when a stream read arrives. The fill of
 * the first waits for the stream, and the stream waits for the second, which
 * is two extents and so not one command: neither may wait for the other. */
static int
fill_behind_stream_read(struct aisio_homi *a, void *gpu,
                        const unsigned char *want, unsigned char *got)
{
	struct timespec nap = {0, 1000000};
	opends_async_future_t fut = {0};
	CUstream stream = NULL;
	size_t ssize = 3 * MIB;
	ssize_t sread = 0;
	off_t sboff = MIB;
	off_t soff = 0;
	static int pulled;
	opends_error_t err;
	int failed = 1;
	ssize_t n;

	if (cuStreamCreate(&stream, CU_STREAM_DEFAULT) != CUDA_SUCCESS ||
	    opends_stream_register(stream, 0).err != OPENDS_SUCCESS) {
		fprintf(stderr, "[fill behind a stream read] no stream\n");
		return 1;
	}
	__atomic_store_n(&pulled, 0, __ATOMIC_RELEASE);
	if (cuLaunchHostFunc(stream, plug_cb, &pulled) != CUDA_SUCCESS) {
		fprintf(stderr, "[fill behind a stream read] no plug\n");
		goto out;
	}
	err = opends_stream_read(a->fh, gpu, &ssize, &soff, &sboff, &sread,
	                         stream);
	if (err.err == OPENDS_SUCCESS) {
		err = opends_async_read(a->fh, gpu, MIB, MIB / 2, 0, &fut);
	}
	if (err.err != OPENDS_SUCCESS) {
		fprintf(stderr, "[fill behind a stream read] submit: %s\n",
		        opends_op_status_error(err.err));
		__atomic_store_n(&pulled, 1, __ATOMIC_RELEASE);
		cuStreamSynchronize(stream);
		goto out;
	}
	/* the read reaches the drive before the stream read arrives */
	for (int ms = 0; ms < 100; ms++) {
		nanosleep(&nap, NULL);
	}
	__atomic_store_n(&pulled, 1, __ATOMIC_RELEASE);
	for (int ms = 0; ms < STUCK_MS; ms++) {
		if (__atomic_load_n(&fut.done, __ATOMIC_ACQUIRE)) {
			break;
		}
		nanosleep(&nap, NULL);
	}
	if (!__atomic_load_n(&fut.done, __ATOMIC_ACQUIRE)) {
		fprintf(stderr, "[fill behind a stream read] the read and "
		                "the stream read wait for each other\n");
		/* nothing can be torn down with both in flight */
		_exit(1);
	}
	n = opends_async_await(&fut);
	cuStreamSynchronize(stream);
	cuda_buf_to_host(got, gpu, MIB);
	if (n != (ssize_t)MIB || memcmp(got, want + MIB / 2, MIB)) {
		fprintf(stderr, "[fill behind a stream read] read: %zd\n", n);
		goto out;
	}
	if (sread != -(ssize_t)OPENDS_INVALID_VALUE) {
		fprintf(stderr,
		        "[fill behind a stream read] stream read: %zd, "
		        "expected %zd\n",
		        sread, -(ssize_t)OPENDS_INVALID_VALUE);
		goto out;
	}
	fprintf(stderr, "[fill behind a stream read] ok\n");
	failed = 0;
out:
	opends_stream_deregister(stream);
	cuStreamDestroy(stream);
	return failed;
}

int
main(int argc, char **argv)
{
	size_t ncases = sizeof(cases) / sizeof(cases[0]);
	unsigned char *want = NULL;
	unsigned char *got = NULL;
	unsigned char *fill = NULL;
	struct aisio_homi a;
	struct stat st;
	void *gpu = NULL;
	int failed = 0;
	off_t hole;
	ssize_t r;
	int err;

	if (argc != 2) {
		fprintf(stderr, "usage: %s <sparse-file-on-mount>\n", argv[0]);
		return 1;
	}
	err = aisio_homi_setup(argv[1], &a);
	if (err < 0) {
		return 1;
	}
	err = fstat(a.fd, &st);
	hole = lseek(a.fd, 0, SEEK_HOLE);
	if (err != 0 || st.st_size != (off_t)(5 * MIB) || hole >= st.st_size) {
		fprintf(stderr, "%s is not the prepared sparse file\n",
		        argv[1]);
		aisio_homi_teardown(&a);
		return 1;
	}

	err = posix_memalign((void **)&want, 4096, 5 * MIB);
	got = malloc(5 * MIB);
	fill = malloc(5 * MIB);
	gpu = test_dev_alloc(5 * MIB);
	if (err != 0 || !got || !fill || !gpu) {
		fprintf(stderr, "allocation failed\n");
		aisio_homi_teardown(&a);
		return 1;
	}
	memset(fill, 0xA5, 5 * MIB);
	r = pread(a.fd, want, 5 * MIB, 0);
	if (r != (ssize_t)(5 * MIB)) {
		fprintf(stderr, "pread of the file: %zd\n", r);
		aisio_homi_teardown(&a);
		return 1;
	}

	for (size_t i = 0; i < ncases; i++) {
		cuda_buf_from_host(gpu, fill, cases[i].size);
		r = opends_sync_read(a.fh, gpu, cases[i].size, cases[i].off, 0);
		if (r != (ssize_t)cases[i].size) {
			fprintf(stderr, "[%s] read: %zd\n", cases[i].label, r);
			failed++;
			continue;
		}
		cuda_buf_to_host(got, gpu, cases[i].size);
		if (memcmp(got, want + cases[i].off, cases[i].size)) {
			fprintf(stderr, "[%s] differs from pread\n",
			        cases[i].label);
			failed++;
			continue;
		}
		fprintf(stderr, "[%s] ok\n", cases[i].label);
	}

	failed += stream_read_of_hole(&a, gpu, want, got);
	failed += fill_behind_stream_read(&a, gpu, want, got);

	opends_free(gpu);
	free(want);
	free(got);
	free(fill);
	aisio_homi_teardown(&a);
	if (failed) {
		fprintf(stderr, "%d test(s) failed\n", failed);
	} else {
		fprintf(stderr, "all ok\n");
	}
	return failed ? 1 : 0;
}
