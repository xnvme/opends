/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * Environment parsing for the aisio backend. Every variable is read here,
 * checked against its bounds, and handed over as a struct aisio_config.
 */
#include "opends_aisio_config.h"
#include "accel/opends_accel.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ENV_MOUNT "OPENDS_HOMI_MNT"
#define ENV_IO_THREADS "OPENDS_AISIO_IO_THREADS"
#define ENV_QUEUE_DEPTH "OPENDS_AISIO_QUEUE_DEPTH"
#define ENV_CPU_MASK "OPENDS_AISIO_CPU_MASK"
#define ENV_ASSUME_ALIGNED_ONLY "OPENDS_AISIO_ASSUME_ALIGNED_ONLY"
#define ENV_IDLE_SPIN "OPENDS_AISIO_IDLE_SPIN"
#define ENV_READ_ADMISSION "OPENDS_AISIO_READ_ADMISSION"
#define ENV_HOMI_ID "OPENDS_AISIO_HOMI_ID"
#define ENV_HOST_HEAP_MB "OPENDS_AISIO_HOST_HEAP_MB"
#define ENV_DEVICE_HEAP_MB "OPENDS_AISIO_DEVICE_HEAP_MB"
#define ENV_RAW_BLOCK "OPENDS_AISIO_RAW_BLOCK"
#define ENV_WRITE_BUF_MB "OPENDS_AISIO_WRITE_BUF_MB"
#define ENV_WRITE_BUFS "OPENDS_AISIO_WRITE_BUFS"
#define DEFAULT_HOMI_ID 1
#define DEFAULT_IO_THREADS 1
#define MAX_IO_THREADS 15
#define DEFAULT_QUEUE_DEPTH 256
#define MAX_QUEUE_DEPTH 1024

/* The host DMA heap holds this process's own SQ/CQ rings and PRP lists, one set
 * per I/O thread. 256 MiB covers the largest configuration the knobs allow
 * (MAX_IO_THREADS queues at MAX_QUEUE_DEPTH). xNVMe would otherwise default to
 * 1 GiB, which does not multiply across the processes sharing the hugepages. */
#define DEFAULT_HOST_HEAP_MB 256
#define MAX_HEAP_MB (64 * 1024)
#define DEFAULT_IDLE_SPIN_US 200
#define MAX_IDLE_SPIN_US 1000000
#define DEFAULT_WRITE_BUF_MB 16
#define MAX_WRITE_BUF_MB 1024
#define DEFAULT_WRITE_BUFS_PER_THREAD 4
#define MAX_WRITE_BUFS 1024

static int
env_int(const char *name, int def, int lo, int hi, int *out)
{
	const char *v = getenv(name);
	if (!v || !v[0]) {
		*out = def;
		return 0;
	}
	char *end;
	long n = strtol(v, &end, 10);
	if (end == v || *end) {
		fprintf(stderr, "aisio: %s=%s is not a number\n", name, v);
		return -EINVAL;
	}
	if (n < lo || n > hi) {
		fprintf(stderr, "aisio: %s=%s out of range [%d, %d]\n", name, v,
		        lo, hi);
		return -EINVAL;
	}
	*out = (int)n;
	return 0;
}

int
opends_aisio_config_read(struct aisio_config *cfg)
{
	const char *mount;
	int n;

	if (env_int(ENV_HOMI_ID, DEFAULT_HOMI_ID, 0, INT_MAX, &n) < 0) {
		return -EINVAL;
	}
	cfg->homi_id = (uint32_t)n;

	/* 0 means not set, and opends_aisio_config_devices() picks */
	if (env_int(ENV_IO_THREADS, 0, 1, MAX_IO_THREADS, &n) < 0) {
		return -EINVAL;
	}
	cfg->n_io_threads = n;

	if (env_int(ENV_QUEUE_DEPTH, DEFAULT_QUEUE_DEPTH, 1, MAX_QUEUE_DEPTH,
	            &n) < 0) {
		return -EINVAL;
	}
	cfg->queue_depth = (uint32_t)n;

	const char *spin = getenv(ENV_IDLE_SPIN);
	cfg->busy_spin = spin && !strcmp(spin, "busy");
	if (cfg->busy_spin) {
		cfg->idle_spin_us = DEFAULT_IDLE_SPIN_US;
	} else {
		if (env_int(ENV_IDLE_SPIN, DEFAULT_IDLE_SPIN_US, 0,
		            MAX_IDLE_SPIN_US, &n) < 0) {
			fprintf(stderr,
			        "aisio: %s takes microseconds, or \"busy\"\n",
			        ENV_IDLE_SPIN);
			return -EINVAL;
		}
		cfg->idle_spin_us = (uint32_t)n;
	}

	const char *mask = getenv(ENV_CPU_MASK);
	cfg->cpu_mask = mask && mask[0] ? strtoull(mask, NULL, 0) : 0;

	const char *aligned = getenv(ENV_ASSUME_ALIGNED_ONLY);
	cfg->assume_aligned_only = aligned && aligned[0] && aligned[0] != '0';

	const char *admission = getenv(ENV_READ_ADMISSION);
	cfg->read_admission = !admission || admission[0] != '0';

	const char *raw = getenv(ENV_RAW_BLOCK);
	cfg->raw_block_enabled = raw && raw[0] && raw[0] != '0';

	mount = getenv(ENV_MOUNT);
	if ((!mount || !mount[0]) && !cfg->raw_block_enabled) {
		fprintf(stderr, "aisio: %s is not set\n", ENV_MOUNT);
		return -EINVAL;
	}

	if (env_int(ENV_HOST_HEAP_MB, DEFAULT_HOST_HEAP_MB, 1, MAX_HEAP_MB,
	            &n) < 0) {
		return -EINVAL;
	}
	cfg->host_heap_nbytes = (size_t)n << 20;

	/* 0 leaves the device heap at the xNVMe default; GPU memory is not the
	 * scarce resource the host hugepages are. */
	if (env_int(ENV_DEVICE_HEAP_MB, 0, 0, MAX_HEAP_MB, &n) < 0) {
		return -EINVAL;
	}
	cfg->device_heap_nbytes = (size_t)n << 20;

	if (env_int(ENV_WRITE_BUF_MB, DEFAULT_WRITE_BUF_MB, 1, MAX_WRITE_BUF_MB,
	            &n) < 0) {
		return -EINVAL;
	}
	cfg->write_buf_nbytes = (size_t)n << 20;

	/* 0 means not set, and opends_aisio_config_devices() picks */
	if (env_int(ENV_WRITE_BUFS, 0, 1, MAX_WRITE_BUFS, &n) < 0) {
		return -EINVAL;
	}
	cfg->write_bufs = n;

	/* Every write stages through pinned buffers with async copies, and a
	 * stream write with late parameters through the resident kernel. */
	if (!opends_accel->load || !opends_accel->host_pin ||
	    !opends_accel->host_unpin || !opends_accel->copy_from_dev_async ||
	    !opends_accel->stage_stream) {
		fprintf(stderr, "aisio: the vendor ops table does not provide "
		                "the copy ops writes stage through\n");
		return -EINVAL;
	}

	/* The tail mode picks the async gate mechanism, and the vendor ops it
	 * drives are required only for that mode (see opends_accel.h). A
	 * partial port may leave the other mode's ops NULL; fail open instead
	 * of crashing on the first submission. */
	if (cfg->assume_aligned_only && !opends_accel->launch_host_func) {
		fprintf(stderr,
		        "aisio: %s=1 needs launch_host_func, which the vendor "
		        "ops table does not provide\n",
		        ENV_ASSUME_ALIGNED_ONLY);
		return -EINVAL;
	}
	if (!cfg->assume_aligned_only &&
	    (!opends_accel->stream_write_value32 ||
	     !opends_accel->stream_wait_value32_geq ||
	     !opends_accel->copy_to_dev_async)) {
		fprintf(stderr,
		        "aisio: the vendor ops table does not provide the "
		        "stream gate and pinned copy ops; set %s=1 to gate "
		        "via launch_host_func\n",
		        ENV_ASSUME_ALIGNED_ONLY);
		return -EINVAL;
	}

	return 0;
}

int
opends_aisio_config_devices(struct aisio_config *cfg, int n_devices)
{
	/* One worker per device at least, since a device with no worker cannot
	 * be read. The threads are the total, not a per-device count. */
	if (n_devices > MAX_IO_THREADS) {
		fprintf(stderr,
		        "aisio: %d devices need more I/O threads than the %d "
		        "the driver starts at most\n",
		        n_devices, MAX_IO_THREADS);
		return -EINVAL;
	}
	if (!cfg->n_io_threads) {
		cfg->n_io_threads = DEFAULT_IO_THREADS < n_devices
		                            ? n_devices
		                            : DEFAULT_IO_THREADS;
	}
	if (cfg->n_io_threads < n_devices) {
		fprintf(stderr,
		        "aisio: %s=%d leaves some of the %d devices without a "
		        "worker\n",
		        ENV_IO_THREADS, cfg->n_io_threads, n_devices);
		return -EINVAL;
	}
	if (!cfg->write_bufs) {
		cfg->write_bufs =
		        DEFAULT_WRITE_BUFS_PER_THREAD * cfg->n_io_threads;
	}

	return 0;
}

int
opends_aisio_config_device_threads(const struct aisio_config *cfg, int di,
                                   int n_devices)
{
	int base = cfg->n_io_threads / n_devices;

	return base + (di < cfg->n_io_threads % n_devices ? 1 : 0);
}

/* The mountpoint of a device is in a variable of its own: OPENDS_HOMI_MNT for
 * the first device and OPENDS_HOMI_MNT_<di> for the others, in the runtime's
 * device order. No default. Raw block mode runs without a filesystem on a
 * device whose variable is not set. A file on such a device fails at
 * registration. */
int
opends_aisio_config_mount(const struct aisio_config *cfg, int di, int n_devices,
                          char *out, size_t out_len)
{
	char name[sizeof(ENV_MOUNT) + 16];
	const char *mount;

	/* a mount for a device the group does not have is a wrong number */
	snprintf(name, sizeof(name), ENV_MOUNT "_%d", n_devices);
	mount = getenv(name);
	if (mount && mount[0]) {
		fprintf(stderr,
		        "aisio: %s is set, but the group has %d devices\n",
		        name, n_devices);
		return -EINVAL;
	}

	if (di == 0) {
		snprintf(name, sizeof(name), ENV_MOUNT);
	} else {
		snprintf(name, sizeof(name), ENV_MOUNT "_%d", di);
	}
	mount = getenv(name);
	if (!mount || !mount[0]) {
		if (!cfg->raw_block_enabled) {
			fprintf(stderr, "aisio: %s is not set\n", name);
			return -EINVAL;
		}
		mount = "";
	}
	if (strlen(mount) >= out_len) {
		fprintf(stderr, "aisio: %s is longer than %zu\n", name,
		        out_len - 1);
		return -EINVAL;
	}
	strcpy(out, mount);

	return 0;
}
