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
#define ENV_WORKERS_PER_DRIVE "OPENDS_AISIO_WORKERS_PER_DRIVE"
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
#define ENV_FABRICS "OPENDS_AISIO_FABRICS"
#define DEFAULT_HOMI_ID 1
#define DEFAULT_GPU_WORKERS 1
#define MAX_WORKERS_PER_MEM 16
#define DEFAULT_QUEUE_DEPTH 256
#define MAX_QUEUE_DEPTH 1024

/* The host DMA heap holds this process's own SQ/CQ rings and PRP lists, one set
 * per worker. The workers grow with the drive count, so a large configuration
 * has to raise it. xNVMe would otherwise default to 1 GiB, which does not
 * multiply across the processes sharing the hugepages. */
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

/* The memory a key of OPENDS_AISIO_WORKERS_PER_DRIVE names, with the ordinal
 * behind it in *ordinal, -1 when the key has none. */
static int
mem_from_key(const char *key, int *ordinal)
{
	char *tail;
	int mem;

	if (strncmp(key, "gpu", 3) == 0) {
		mem = OPENDS_MEM_GPU;
	} else if (strncmp(key, "cpu", 3) == 0) {
		mem = OPENDS_MEM_CPU;
	} else {
		mem = -EINVAL;
	}
	if (mem >= 0 && key[3]) {
		*ordinal = (int)strtol(key + 3, &tail, 10);
		if (*tail || *ordinal < 0) {
			mem = -EINVAL;
		}
	} else {
		*ordinal = -1;
	}
	if (mem < 0) {
		fprintf(stderr, "aisio: %s: unknown key \"%s\"\n",
		        ENV_WORKERS_PER_DRIVE, key);
	}
	return mem;
}

/* OPENDS_AISIO_WORKERS_PER_DRIVE, "key=count,...": the workers every drive
 * runs for each memory it names. A row has to name the GPU, with a count of
 * 0 for a driver without GPU workers, and has to give some memory a worker.
 * Unset, the current GPU gets DEFAULT_GPU_WORKERS and CPU memory none. */
static int
read_workers_per_drive(struct aisio_config *cfg)
{
	const char *spec = getenv(ENV_WORKERS_PER_DRIVE);
	const char *p = spec;
	bool gpu_named = false;

	memset(cfg->workers_per_drive, 0, sizeof(cfg->workers_per_drive));
	cfg->gpu_ordinal = -1;
	if (!spec || !spec[0]) {
		cfg->workers_per_drive[OPENDS_MEM_GPU] = DEFAULT_GPU_WORKERS;
		return 0;
	}
	while (*p) {
		const char *end = strchr(p, ',');
		const char *eq;
		char key[16];
		char *tail;
		size_t klen;
		int ordinal;
		long val;
		int mem;

		if (!end) {
			end = p + strlen(p);
		}
		eq = memchr(p, '=', (size_t)(end - p));
		klen = eq ? (size_t)(eq - p) : 0;
		if (!klen || klen >= sizeof(key)) {
			fprintf(stderr,
			        "aisio: %s: expected key=count at \"%.*s\"\n",
			        ENV_WORKERS_PER_DRIVE, (int)(end - p), p);
			return -EINVAL;
		}
		memcpy(key, p, klen);
		key[klen] = '\0';
		mem = mem_from_key(key, &ordinal);
		if (mem < 0) {
			return mem;
		}
		if (mem == OPENDS_MEM_CPU && ordinal > 0) {
			fprintf(stderr,
			        "aisio: %s: only cpu0 is served, not %s\n",
			        ENV_WORKERS_PER_DRIVE, key);
			return -EINVAL;
		}
		val = strtol(eq + 1, &tail, 10);
		if (tail == eq + 1 || tail != end || val < 0 ||
		    val > MAX_WORKERS_PER_MEM) {
			fprintf(stderr,
			        "aisio: %s: %s needs a count in [0, %d]\n",
			        ENV_WORKERS_PER_DRIVE, key,
			        MAX_WORKERS_PER_MEM);
			return -EINVAL;
		}
		cfg->workers_per_drive[mem] = (int)val;
		if (mem == OPENDS_MEM_GPU) {
			cfg->gpu_ordinal = ordinal;
			gpu_named = true;
		}
		p = *end ? end + 1 : end;
	}
	if (!gpu_named) {
		fprintf(stderr,
		        "aisio: %s has to name the GPU, with gpu0=0 for no GPU "
		        "workers\n",
		        ENV_WORKERS_PER_DRIVE);
		return -EINVAL;
	}
	if (!cfg->workers_per_drive[OPENDS_MEM_GPU] &&
	    !cfg->workers_per_drive[OPENDS_MEM_CPU]) {
		fprintf(stderr, "aisio: %s gives no memory a worker\n",
		        ENV_WORKERS_PER_DRIVE);
		return -EINVAL;
	}
	return 0;
}

/* OPENDS_AISIO_FABRICS, "addr:port/subnqn,...": one NVMe-oF target per
 * drive, in device order. */
int
opends_aisio_config_fabrics(const struct aisio_config *cfg,
                            struct aisio_fabrics_target *out, int max,
                            int *n_out)
{
	const char *spec = getenv(ENV_FABRICS);
	const char *p = spec;
	int n = 0;

	*n_out = 0;
	if (!spec || !spec[0]) {
		return 0;
	}
	while (*p) {
		const char *end = strchr(p, ',');
		const char *slash;
		size_t alen;
		size_t nlen;

		if (!end) {
			end = p + strlen(p);
		}
		slash = memchr(p, '/', (size_t)(end - p));
		alen = slash ? (size_t)(slash - p) : 0;
		nlen = slash ? (size_t)(end - slash - 1) : 0;
		if (!alen || !nlen) {
			fprintf(stderr,
			        "aisio: %s: expected addr:port/subnqn at "
			        "\"%.*s\"\n",
			        ENV_FABRICS, (int)(end - p), p);
			return -EINVAL;
		}
		if (n >= max) {
			fprintf(stderr,
			        "aisio: %s has more targets than the driver "
			        "takes (%d)\n",
			        ENV_FABRICS, max);
			return -EINVAL;
		}
		if (alen >= sizeof(out[n].traddr) ||
		    nlen >= sizeof(out[n].subnqn)) {
			fprintf(stderr, "aisio: %s: entry %d is too long\n",
			        ENV_FABRICS, n);
			return -EINVAL;
		}
		memcpy(out[n].traddr, p, alen);
		out[n].traddr[alen] = '\0';
		memcpy(out[n].subnqn, slash + 1, nlen);
		out[n].subnqn[nlen] = '\0';
		n++;
		p = *end ? end + 1 : end;
	}
	if (cfg->workers_per_drive[OPENDS_MEM_GPU]) {
		fprintf(stderr,
		        "aisio: %s serves CPU memory only, so %s has to be "
		        "gpu0=0,cpu0=<count>\n",
		        ENV_FABRICS, ENV_WORKERS_PER_DRIVE);
		return -EINVAL;
	}
	*n_out = n;
	return 0;
}

int
opends_aisio_config_gpu(const struct aisio_config *cfg, int gpu_ordinal)
{
	if (cfg->gpu_ordinal >= 0 && cfg->gpu_ordinal != gpu_ordinal) {
		fprintf(stderr,
		        "aisio: %s: gpu%d is not the accelerator of the "
		        "current context (gpu%d)\n",
		        ENV_WORKERS_PER_DRIVE, cfg->gpu_ordinal, gpu_ordinal);
		return -EINVAL;
	}
	return 0;
}

int
opends_aisio_config_read(struct aisio_config *cfg)
{
	const char *mount;
	int err;
	int n;

	if (env_int(ENV_HOMI_ID, DEFAULT_HOMI_ID, 0, INT_MAX, &n) < 0) {
		return -EINVAL;
	}
	cfg->homi_id = (uint32_t)n;

	err = read_workers_per_drive(cfg);
	if (err < 0) {
		return -EINVAL;
	}
	if (cfg->workers_per_drive[OPENDS_MEM_GPU] &&
	    cfg->workers_per_drive[OPENDS_MEM_CPU] &&
	    !opends_accel->ptr_is_dev) {
		fprintf(stderr,
		        "aisio: GPU and CPU workers together need ptr_is_dev, "
		        "which the vendor ops table does not provide\n");
		return -EINVAL;
	}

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

	/* 0: not set, opends_aisio_config_devices() picks */
	if (env_int(ENV_WRITE_BUFS, 0, 1, MAX_WRITE_BUFS, &n) < 0) {
		return -EINVAL;
	}
	cfg->write_bufs = n;

	/* the rest is about the accelerator, which only GPU workers call */
	if (!cfg->workers_per_drive[OPENDS_MEM_GPU]) {
		return 0;
	}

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

void
opends_aisio_config_devices(struct aisio_config *cfg, int n_devices)
{
	int gpu_workers = cfg->workers_per_drive[OPENDS_MEM_GPU] * n_devices;

	cfg->n_workers = gpu_workers +
	                 cfg->workers_per_drive[OPENDS_MEM_CPU] * n_devices;
	/* only a GPU source is staged */
	if (!cfg->write_bufs) {
		cfg->write_bufs = DEFAULT_WRITE_BUFS_PER_THREAD * gpu_workers;
	}
}

/* OPENDS_HOMI_MNT has the mountpoints as a comma-separated list, paired
 * with the runtime's device order. No default. Raw block mode runs without
 * a filesystem on a device whose entry is empty, or on all of them when the
 * variable is not set; a file on such a device fails at its registration. */
int
opends_aisio_config_mount(const struct aisio_config *cfg, int di, int n_devices,
                          char *out, size_t out_len)
{
	const char *spec = getenv(ENV_MOUNT);
	const char *p;
	const char *end;
	size_t len;
	int n;

	if (!spec || !spec[0]) {
		out[0] = '\0';
		return 0;
	}

	n = 1;
	for (p = spec; *p; p++) {
		if (*p == ',') {
			n++;
		}
	}
	if (n != n_devices) {
		fprintf(stderr, "aisio: %s has %d mounts for %d devices\n",
		        ENV_MOUNT, n, n_devices);
		return -EINVAL;
	}

	p = spec;
	for (int i = 0; i < di; i++) {
		p = strchr(p, ',') + 1;
	}
	end = strchr(p, ',');
	len = end ? (size_t)(end - p) : strlen(p);
	if (len >= out_len || (len == 0 && !cfg->raw_block_enabled)) {
		fprintf(stderr, "aisio: %s entry %d is empty or too long\n",
		        ENV_MOUNT, di);
		return -EINVAL;
	}
	memcpy(out, p, len);
	out[len] = '\0';

	return 0;
}
