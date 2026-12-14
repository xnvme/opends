/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * The aisio backend's configuration, read from the environment at driver
 * open. The driver consumes the values and never reads the environment
 * itself.
 */
#ifndef OPENDS_AISIO_CONFIG_H_
#define OPENDS_AISIO_CONFIG_H_

#include "opends.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* The per-memory tables are indexed by enum opends_mem_kind. */
#define AISIO_CONFIG_MEMS 2
#define AISIO_CONFIG_MOUNT_MAXLEN 256

/* One NVMe-oF target of OPENDS_AISIO_FABRICS: the addr:port the rdma backend
 * takes as the device URI, and the subsystem NQN to connect. */
#define AISIO_TRADDR_LEN 64
#define AISIO_NQN_LEN 256
struct aisio_fabrics_target {
	char traddr[AISIO_TRADDR_LEN];
	char subnqn[AISIO_NQN_LEN];
};

struct aisio_config {
	/* multi-process group the HOMI server is primary of */
	uint32_t homi_id;
	/* workers every drive runs for a memory, 0 where it serves none */
	int workers_per_drive[AISIO_CONFIG_MEMS];
	int gpu_ordinal; /* the GPU a gpu<k> key names, -1 if none */
	int n_workers;   /* every worker of the process, of both memories */
	uint32_t queue_depth;
	uint32_t idle_spin_us;
	bool busy_spin;
	uint64_t cpu_mask;
	bool assume_aligned_only;
	bool read_admission; /* a read that jumps waits, see admit_read() */
	bool raw_block_enabled;
	size_t host_heap_nbytes;
	size_t device_heap_nbytes;
	size_t write_buf_nbytes; /* pinned host buf a write is staged through */
	int write_bufs;          /* most buffers the driver pins */
};

/* What does not depend on the devices of the group. Returns 0, or -EINVAL
 * after a message on stderr. */
int opends_aisio_config_read(struct aisio_config *cfg);

/* What follows the number of devices: the worker total, and the write buffers
 * the environment did not set. */
void opends_aisio_config_devices(struct aisio_config *cfg, int n_devices);

/* Read the NVMe-oF targets from OPENDS_AISIO_FABRICS into out, up to max
 * entries. Unset leaves *n_out at 0, and the drives then come from the homi
 * group. A target serves CPU memory only, so cfg must have no GPU workers.
 * Returns 0, or -EINVAL after a message on stderr. */
int opends_aisio_config_fabrics(const struct aisio_config *cfg,
                                struct aisio_fabrics_target *out, int max,
                                int *n_out);

/* Refuse a gpu<k> key that names another GPU than the one of the current
 * context. Returns 0, or -EINVAL after a message on stderr. */
int opends_aisio_config_gpu(const struct aisio_config *cfg, int gpu_ordinal);

/* The mountpoint of device di, empty when it has none. Returns 0, or -EINVAL
 * after a message. */
int opends_aisio_config_mount(const struct aisio_config *cfg, int di,
                              int n_devices, char *out, size_t out_len);

#endif /* OPENDS_AISIO_CONFIG_H_ */
